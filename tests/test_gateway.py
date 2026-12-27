import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from tool_reducer import Config, ConfigError, MCPGateway
from tool_reducer.describe import Describer

FAKE = str(Path(__file__).with_name("fake_server.py"))
TOOLS = {
    "create_refund": "Refund a payment and return money to the customer",
    "get_order": "Look up the status of an order",
    "send_email": "Send an email message",
}


def make_config(tmp_path, store="sqlite", **extra):
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps(TOOLS))
    store_cfg = {"type": store}
    if store != "qdrant":
        store_cfg["path"] = str(tmp_path / ("index.db" if store == "sqlite" else "chroma"))
    raw = {"mcpServers": {"shop": {"command": sys.executable, "args": [FAKE, str(tools)]}},
           "embeddings": {"provider": "hash"}, "store": store_cfg, "sync": {"interval": 0}, **extra}
    return Config.from_dict(raw), tools


@pytest.mark.parametrize("store", ["sqlite", "chroma", "qdrant"])
def test_add_update_delete_search_execute(tmp_path, store):
    if store != "sqlite":
        pytest.importorskip({"chroma": "chromadb", "qdrant": "qdrant_client"}[store])
    config, tools = make_config(tmp_path, store)

    async def run():
        async with MCPGateway(config) as ts:
            await ts.wait_ready()
            assert set(ts.records) == {f"shop.{n}" for n in TOOLS}
            assert (await ts.search("refund money"))[0]["name"] == "shop.create_refund"
            assert (await ts.search("refund money"))[0]["parameters"] == "id*"
            assert len(await ts.search("order")) == 2
            assert await ts.dispatch("execute_tool", {"name": "shop.get_order", "arguments": {"id": "7"}}) == "get_order:7"

            changed = {**TOOLS, "get_order": "Track a parcel delivery", "cancel_order": "Cancel an order"}
            del changed["send_email"]
            tools.write_text(json.dumps(changed))
            report = await ts.sync()
            assert report["added"] == ["shop.cancel_order"]
            assert report["updated"] == ["shop.get_order"]
            assert report["removed"] == ["shop.send_email"]
            assert set(ts.store.records()) == {f"shop.{n}" for n in changed}
            assert "shop.send_email" not in [h["name"] for h in await ts.search("send an email", 20)]

    asyncio.run(run())


def test_permissions_and_validation(tmp_path):
    config, _ = make_config(tmp_path, permissions={"deny": ["*.create_*"]})

    async def run():
        async with MCPGateway(config) as ts:
            assert "shop.create_refund" not in [h["name"] for h in await ts.search("refund money", 20)]
            assert (await ts.execute("shop.create_refund", {"id": "1"})).is_error
            bad = await ts.execute("shop.get_order", {"id": 5})
            assert bad.is_error and "Invalid id" in bad.content[0].text

    asyncio.run(run())


def test_unreachable_server_keeps_index(tmp_path):
    config, _ = make_config(tmp_path)

    async def run(cfg):
        async with MCPGateway(cfg) as ts:
            await ts.wait_ready()
            return set(ts.records), (await ts.execute("shop.get_order", {"id": "1"})).is_error

    before, failed = asyncio.run(run(config))
    assert not failed
    config.servers = {"shop": {"command": "definitely-not-a-command"}}
    after, failed = asyncio.run(run(config))
    assert after == before and failed


class FakeDescriber(Describer):
    signature = "fake"

    def __init__(self):
        self.calls, self.fail = 0, False

    def complete(self, prompt):
        self.calls += 1
        if self.fail:
            raise RuntimeError("LLM down")
        return '```json\n{"description": "d", "examples": ["zebra request"]}\n```'


def test_llm_descriptions_cached_and_retried(tmp_path):
    config, _ = make_config(tmp_path)
    llm = FakeDescriber()

    async def run():
        llm.fail = True
        async with MCPGateway(config, describer=llm) as ts:
            await ts.wait_ready()
            await ts.sync()
            assert len(ts.records) == 3  # still searchable without the LLM
            llm.fail = False
            await ts.sync()
            assert all("zebra request" in r.texts for r in ts.records.values())
            calls = llm.calls
            report = await ts.sync()
            assert llm.calls == calls and not report["updated"]

    asyncio.run(run())


def test_gateway_exposes_two_tools(tmp_path):
    config, tools = make_config(tmp_path)
    cfg_file = tmp_path / "tool-reducer.json"
    cfg_file.write_text(json.dumps({
        "mcpServers": config.servers, "embeddings": config.embeddings, "store": config.store}))
    params = StdioServerParameters(command=sys.executable, args=["-m", "tool_reducer", "serve", "-c", str(cfg_file)])

    async def run():
        async with Client(params, read_timeout_seconds=30) as client:
            assert [t.name for t in (await client.list_tools()).tools] == ["search_tools", "execute_tool"]
            found = await client.call_tool("search_tools", {"query": "refund money"})
            assert json.loads(found.content[0].text)[0]["name"] == "shop.create_refund"
            done = await client.call_tool("execute_tool", {"name": "shop.create_refund", "arguments": {"id": "p1"}})
            assert done.content[0].text == "create_refund:p1" and not done.is_error

    asyncio.run(run())


def test_config_errors(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    for raw in ({}, {"mcpServers": {"a.b": {"url": "x"}}}, {"mcpServers": {"a": {"url": "${NOPE}"}}}):
        with pytest.raises(ConfigError):
            Config.from_dict(raw)


def test_server_env_does_not_leak_secrets(monkeypatch):
    from tool_reducer.connections import server_env

    monkeypatch.setenv("MY_SECRET", "s")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:1")
    env = server_env({"env": {"A": 1}})
    assert "MY_SECRET" not in env and env["HTTPS_PROXY"] == "http://proxy:1" and env["A"] == "1"
    assert server_env({"inherit_env": True})["MY_SECRET"] == "s"
