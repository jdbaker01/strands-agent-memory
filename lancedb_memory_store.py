"""LanceDB-backed MemoryStore with per-tenant isolation and hybrid search.

Compatible with strands-agents>=1.40.0 and lancedb>=0.33.0,<0.35.0.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import lancedb
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
from lancedb.rerankers import LinearCombinationReranker

from strands.memory.types import MemoryEntry, Metadata, SearchOptions

# ---------------------------------------------------------------------------
# Embedding function — loaded once at import time so the model is not
# re-downloaded on every store instantiation.
# ---------------------------------------------------------------------------

_embed_func = (
    get_registry()
    .get("sentence-transformers")
    .create(name="BAAI/bge-small-en-v1.5")
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class MemoryRecord(LanceModel):
    """One row in the shared memories table.

    ``text`` is the embedding source field; the embedding function populates
    ``vector`` automatically when rows are written to the table or when a
    hybrid query is executed.
    """

    text: str = _embed_func.SourceField()
    vector: Vector(_embed_func.ndims()) = _embed_func.VectorField()
    tenant_id: str
    memory_id: str


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class LanceDBMemoryStore:
    """A MemoryStore backed by LanceDB.

    A single LanceDB table stores memories for all tenants.  Each row carries
    a ``tenant_id`` tag, and every search filters on it with
    ``prefilter=True`` before the hybrid ranking step — so one table is
    enough to give each user isolated recall.

    Hybrid search (vector + BM25) requires an FTS index on the ``text``
    column.  ``initialize()`` creates it if not already present, using an
    explicit ``list_indices()`` check because FTS index creation in LanceDB
    is *not* automatically a no-op.

    Warning:
        Do **not** add a scalar index on ``tenant_id`` when using FTS
        filtering — it conflicts with LanceDB's FTS column resolution
        (lancedb/lancedb#1656).  Leave ``tenant_id`` unindexed.

    Args:
        uri: Directory path for the LanceDB dataset, e.g.
            ``"./memory.lancedb"``.
        tenant_id: Opaque string identifying this tenant; used as a row tag
            and as the ``WHERE`` predicate on every query.
        table_name: Table to create or reuse.  Multiple stores with different
            ``tenant_id`` values can share the same table.
        name: Store name exposed to ``MemoryManager``.
        description: Description surfaced in tool listings.
        max_search_results: Default result cap; can be overridden per call
            via ``SearchOptions``.
    """

    name: str
    description: str | None
    max_search_results: int | None
    writable: bool
    extraction: Any  # ExtractionConfig | bool | None

    def __init__(
        self,
        uri: str,
        tenant_id: str,
        table_name: str = "memories",
        name: str = "lancedb",
        description: str | None = None,
        max_search_results: int | None = 10,
    ) -> None:
        self.uri = uri
        self.tenant_id = tenant_id
        self.table_name = table_name
        self.name = name
        self.description = description
        self.max_search_results = max_search_results
        self.writable = True
        self.extraction = None
        self._table: Any = None  # lancedb.table.LanceTable, set by initialize()

    # ------------------------------------------------------------------
    # MemoryStore protocol
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Idempotent first-run setup: table creation and FTS index.

        Called once by ``MemoryManager`` before the agent's first turn.
        The table is created with ``exist_ok=True`` (safe to call again).
        The FTS index creation is wrapped in a try/except because LanceDB
        does not silently skip a duplicate — and the ``index_name`` parameter
        is not available in 0.34.x.
        """

        def _setup() -> Any:
            db = lancedb.connect(self.uri)
            table = db.create_table(
                self.table_name,
                schema=MemoryRecord,
                exist_ok=True,
            )
            # create_fts_index is not idempotent and does not accept an
            # index_name kwarg in lancedb 0.34.x.  Wrap in try/except so a
            # second call to initialize() on an existing table doesn't fail.
            try:
                table.create_fts_index("text")
            except Exception as e:
                if "already" not in str(e).lower():
                    raise
            return table

        self._table = await asyncio.to_thread(_setup)

    async def search(
        self, query: str, options: SearchOptions | None = None
    ) -> list[MemoryEntry]:
        """Hybrid (vector + BM25) search, filtered to this store's tenant.

        ``compute_query_embeddings`` is CPU-bound; it runs in a thread pool
        via ``asyncio.to_thread`` so it does not block the event loop.  The
        full LanceDB query chain is also synchronous in 0.34.x and is wrapped
        the same way.
        """
        limit = (
            (options or {}).get("max_search_results")
            or self.max_search_results
            or 10
        )

        # Embedding is CPU-bound — run off the event loop.
        query_vec = await asyncio.to_thread(
            _embed_func.compute_query_embeddings, query
        )
        query_vec = query_vec[0]

        def _run() -> list[MemoryRecord]:
            return (
                self._table.search(query_type="hybrid")
                .vector(query_vec)
                .text(query)
                .rerank(reranker=LinearCombinationReranker(weight=0.7))
                .where(
                    f"tenant_id = '{self.tenant_id}'",
                    prefilter=True,
                )
                .limit(limit)
                .to_pydantic(MemoryRecord)
            )

        rows = await asyncio.to_thread(_run)
        return [MemoryEntry(content=r.text) for r in rows]

    async def add(self, content: str, metadata: Metadata | None = None) -> None:
        """Write a single memory row tagged with this store's tenant_id.

        The embedding function computes the vector automatically from the
        ``text`` field when the row is written to the table — only the
        content, tenant tag, and a fresh UUID need to be supplied.
        """

        def _write() -> None:
            self._table.add(
                [
                    {
                        "text": content,
                        "tenant_id": self.tenant_id,
                        "memory_id": str(uuid.uuid4()),
                    }
                ]
            )

        await asyncio.to_thread(_write)
