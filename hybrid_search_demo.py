"""
Demonstrates hybrid search: vector and BM25 components handling different query types.

Query 1 — paraphrase: words don't match the stored memory, but meaning does.
           Vector similarity pulls the right result up.

Query 2 — exact term: an opaque identifier that embeddings can't reason about.
           BM25 catches the exact token.

Hybrid handles both without having to choose.
"""

import asyncio
from dotenv import load_dotenv
load_dotenv()

from lancedb_memory_store import LanceDBMemoryStore

DB_URI     = "./hybrid_demo.lancedb"
TABLE_NAME = "memories"

MEMORIES = [
    "I prefer dark mode because bright screens cause eye strain during long sessions",
    "The project uses microservices deployed on AWS ECS",
    "My open support ticket reference is TKT-9X47-BRAVO",
    "I usually start coding at 6am before the rest of the team is online",
    "The staging database runs on postgres://staging-db:5432/app",
]

SEP = "─" * 60


async def main() -> None:
    store = LanceDBMemoryStore(
        uri=DB_URI,
        tenant_id="demo",
        table_name=TABLE_NAME,
        name="demo_memory",
    )
    await store.initialize()

    print("Storing memories …")
    for m in MEMORIES:
        await store.add(m)
        print(f"  + {m}")
    print()

    # ── Query 1: paraphrase ────────────────────────────────────────────────────
    # The query shares no words with the target memory.
    # "display comfort settings" ≠ "dark mode / bright screens / eye strain"
    # but their embeddings are close. Vector component wins.
    query_1 = "display comfort settings"
    print(SEP)
    print(f"Query 1 — paraphrase (vector):\n  '{query_1}'")
    print(SEP)
    results_1 = await store.search(query_1, options={"max_search_results": 3})
    for i, r in enumerate(results_1, 1):
        print(f"  {i}. {r.content}")

    print()

    # ── Query 2: exact term ────────────────────────────────────────────────────
    # An opaque alphanumeric token. Embeddings treat it as noise;
    # the nearest vector could be anything. BM25 matches it exactly.
    query_2 = "TKT-9X47-BRAVO"
    print(SEP)
    print(f"Query 2 — exact term (BM25):\n  '{query_2}'")
    print(SEP)
    results_2 = await store.search(query_2, options={"max_search_results": 3})
    for i, r in enumerate(results_2, 1):
        print(f"  {i}. {r.content}")


if __name__ == "__main__":
    asyncio.run(main())
