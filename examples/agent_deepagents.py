"""deepagents + MCP tools + your own functions, all behind two tools.

pip install ".[langchain]" deepagents langchain-mcp-adapters langchain-anthropic numpy
export ANTHROPIC_API_KEY=...
"""
import asyncio

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_mcp_adapters.client import MultiServerMCPClient

from tool_reducer import ToolReducer


def get_order_status(order_id: str) -> str:
    """Look up where a customer's order is."""
    return f"Order {order_id}: shipped"


async def main():
    client = MultiServerMCPClient({
        "files": {"transport": "stdio", "command": "npx",
                  "args": ["-y", "@modelcontextprotocol/server-filesystem", "./data"]},
    }, tool_name_prefix=True)

    async def load_tools():  # called again to pick up added, changed and removed tools
        return await client.get_tools() + [get_order_status]

    model = init_chat_model("anthropic:claude-sonnet-5-6")
    # Placeholder embeddings so this runs without an embedding key.
    # Use a real embedding model and your own vector DB in production.
    vector_db = InMemoryVectorStore(DeterministicFakeEmbedding(size=256))

    scout = ToolReducer(tools=load_tools, vector_db=vector_db, llm=model, refresh_interval=300)
    await scout.async_sync()  # index now, without blocking the event loop
    agent = create_deep_agent(model=model, tools=scout.client_tools())

    result = await agent.ainvoke({"messages": [{"role": "user", "content": "Where is order 42?"}]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
