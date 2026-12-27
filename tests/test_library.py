import asyncio
import json

import pytest

pytest.importorskip("langchain_core")
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from tool_reducer import ToolReducer


def get_order(order_id: str) -> str:
    """Look up the status of an order."""
    return f"order {order_id}"


async def refund(payment_id: str) -> str:
    """Refund a payment and return money to the customer."""
    return f"refunded {payment_id}"


@pytest.mark.parametrize("use_vectorstore", [False, True])
def test_two_tools_sync_and_execute(tmp_path, use_vectorstore):
    db = InMemoryVectorStore(DeterministicFakeEmbedding(size=32)) if use_vectorstore else None
    scout = ToolReducer([get_order, refund], vector_db=db, embeddings={"provider": "hash"},
                      cache_path=str(tmp_path / "c.json"))
    search, execute = scout.client_tools()
    assert [search.name, execute.name] == ["search_tools", "execute_tool"]
    assert json.loads(search.invoke({"query": "refund payment"}))[0]["name"] == "refund"
    assert execute.invoke({"name": "refund", "arguments": {"payment_id": "p"}}) == "refunded p"
    assert asyncio.run(execute.ainvoke({"name": "get_order", "arguments": {"order_id": "7"}})) == "order 7"
    assert execute.invoke({"name": "get_order", "arguments": {}}).startswith("ERROR")

    assert scout.sync([get_order])["removed"] == ["refund"]
    assert [h["name"] for h in scout.search("refund payment")] == ["get_order"]
    if db:
        assert {v["metadata"]["tool_reducer_id"] for v in db.store.values()} == {"get_order"}


def test_approve_and_deny(tmp_path):
    scout = ToolReducer([get_order, refund], embeddings={"provider": "hash"}, cache_path=None,
                      deny=["ref*"], approve=lambda name, args: False)
    assert [h["name"] for h in scout.search("refund")] == ["get_order"]
    assert "unknown tool" in scout.execute("refund", {"payment_id": "1"})
    assert "declined" in scout.execute("get_order", {"order_id": "1"})


def test_loader_is_reread_and_failures_keep_tools():
    current = [get_order]
    broken = False

    async def load():
        if broken:
            raise ConnectionError("server down")
        return list(current)

    scout = ToolReducer(load, embeddings={"provider": "hash"}, cache_path=None, refresh_interval=0)
    search, execute = scout.client_tools()

    async def names():
        return {h["name"] for h in json.loads(await search.ainvoke({"query": "order payment refund"}))}

    async def run():
        nonlocal broken
        assert await names() == {"get_order"}
        current.append(refund)
        assert await names() == {"get_order", "refund"}
        current.remove(get_order)
        assert await names() == {"refund"}
        broken = True
        assert await names() == {"refund"}

    asyncio.run(run())
