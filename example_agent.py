"""Two-tenant isolation demo for LanceDBMemoryStore.

Shows that two LanceDBMemoryStore instances sharing one table and one
LanceDB directory give each tenant isolated recall: a preference stored by
Alice is not visible to Bob, even though both stores read and write the same
underlying file on disk.

Usage:
    python example_agent.py

Prerequisites:
    pip install -r requirements.txt
    AWS credentials configured (via .env or ~/.aws/credentials).
    Run from the same directory as lancedb_memory_store.py.
"""

import asyncio

from dotenv import load_dotenv

load_dotenv()

from strands import Agent
from strands.memory import MemoryManager
from strands.models.bedrock import BedrockModel

from lancedb_memory_store import LanceDBMemoryStore

# amazon.nova-pro-v1:0  — used for both agents in this demo.
# Swap for amazon.nova-lite-v1:0 if you want lower cost / faster responses.
MODEL = BedrockModel(model_id="us.amazon.nova-pro-v1:0")

# One LanceDB directory, one table, two tenants.
DB_URI = "./demo_memory.lancedb"
TABLE_NAME = "memories"


async def main() -> None:
    store_alice = LanceDBMemoryStore(
        uri=DB_URI,
        tenant_id="alice",
        table_name=TABLE_NAME,
        name="alice_memory",
        description="Alice's personal memory store",
    )
    store_bob = LanceDBMemoryStore(
        uri=DB_URI,
        tenant_id="bob",
        table_name=TABLE_NAME,
        name="bob_memory",
        description="Bob's personal memory store",
    )

    # add_tool_config=True exposes the add_memory tool to each agent so it
    # can explicitly store facts when asked.
    agent_alice = Agent(
        model=MODEL,
        memory_manager=MemoryManager(stores=[store_alice], add_tool_config=True),
    )
    agent_bob = Agent(
        model=MODEL,
        memory_manager=MemoryManager(stores=[store_bob], add_tool_config=True),
    )

    # --- Alice stores a preference -------------------------------------------
    print("── Alice's session ──────────────────────────────────────────────────")
    result = await agent_alice.invoke_async(
        "Please remember that I always prefer dark mode."
    )
    print(f"[store]  {result}\n")

    # --- Alice recalls it in the same session --------------------------------
    result = await agent_alice.invoke_async("What UI preferences have I told you?")
    print(f"[recall] {result}\n")

    # --- Bob asks the same question — his store returns nothing --------------
    print("── Bob's session ────────────────────────────────────────────────────")
    result = await agent_bob.invoke_async("What UI preferences have I told you?")
    print(f"[recall] {result}")
    print()
    print(
        "Bob's query runs WHERE tenant_id = 'bob' — Alice's row never appears."
    )


if __name__ == "__main__":
    asyncio.run(main())
