# strands-agent-memory

Working code for the Medium article  
**"How Do You Isolate Agent Memory Across Tenants with One Vector Database?"**

## What it is

A `LanceDBMemoryStore` that plugs into the Strands `MemoryManager` exactly like the vended
Bedrock Knowledge Bases store does — same interface, same injection behavior, same tools —
but backed by a folder on disk instead of a managed AWS service.

A single LanceDB table holds memories for every tenant. Isolation is enforced by tagging
each row with a `tenant_id` and filtering every search query with a `WHERE` predicate, so
no separate database per user is needed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the `BAAI/bge-small-en-v1.5` embedding model (~130 MB) from
Hugging Face. Subsequent runs load it from the sentence-transformers cache.

The demo uses Amazon Bedrock (`amazon.nova-pro-v1:0`). Make sure your AWS credentials are
configured — either via `~/.aws/credentials` or in a `.env` file in this directory:

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

## Running the demo

```bash
source .venv/bin/activate   # if not already active
python example_agent.py
```

The script creates two `LanceDBMemoryStore` instances — one for Alice, one for Bob — pointing
at the same `demo_memory.lancedb` directory and the same table. Alice's agent stores a UI
preference; Alice can recall it; Bob's agent returns nothing for the same question.

## Multi-tenancy approach

Each `LanceDBMemoryStore` is constructed with a `tenant_id` string. `search()` appends
`WHERE tenant_id = '<value>'` with `prefilter=True` before the vector/BM25 ranking step.
`add()` tags every row with the same value. One table, filtered views, no cross-tenant
leakage.

### FTS / scalar-index gotcha

Do **not** add a scalar index on the `tenant_id` column when the table also has an FTS index.
The combination conflicts with LanceDB's FTS column resolution
([lancedb/lancedb#1656](https://github.com/lancedb/lancedb/issues/1656)). The `initialize()`
method deliberately leaves `tenant_id` unindexed.

## File layout

```
strands-agent-memory/
├── article.md                      ← the full Medium article
├── README.md                       ← this file
├── requirements.txt
├── lancedb_memory_store.py         ← the LanceDBMemoryStore class
├── example_agent.py                ← two-tenant isolation demo
├── hybrid_search_demo.py           ← vector vs BM25 query demo
└── memory-store-tracer-bullet.jpg  ← flowchart used in the article
```

## Article

Published at: *(link to be added after publication)*
