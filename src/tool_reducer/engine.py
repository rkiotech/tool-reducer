"""The core: keeps the index in step with your MCP servers, searches and executes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import suppress
from fnmatch import fnmatchcase
from pathlib import Path

import jsonschema
import mcp_types as types

from .compact import compact_tool
from .config import Config
from .connections import ServerConnection
from .describe import Describer, make_describer
from .embed import Embedder, make_embedder, tokenize
from .models import ToolRecord
from .search import bm25, fuse
from .stores import Store, make_store

log = logging.getLogger("tool-reducer")

SEARCH_SPEC = {
    "name": "search_tools",
    "description": (
        "Find tools for a task. Describe what you want to do in plain words. Returns tool names "
        "with their parameters (* = required, no type means string); run one with execute_tool. "
        "If nothing fits, rephrase and search again."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What you want to do"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "required": ["query"],
    },
}
EXECUTE_SPEC = {
    "name": "execute_tool",
    "description": "Run a tool returned by search_tools. Arguments must match that tool's parameters.",
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Exact tool name from search_tools"},
            "arguments": {"type": "object", "description": "Arguments for the tool"},
        },
        "required": ["name"],
    },
}


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=message)], is_error=True)


class MCPGateway:
    def __init__(self, config: Config, *, store: Store | None = None,
                 embedder: Embedder | None = None, describer: Describer | None = None):
        self.config = config
        self.embedder = embedder or make_embedder(config.embeddings)
        self.describer = describer or make_describer(config.llm)
        self.store = store or make_store(config.store, self.embedder.signature)
        self.records: dict[str, ToolRecord] = {}
        self.connections: dict[str, ServerConnection] = {}
        self._changed = asyncio.Event()
        self._ready = asyncio.Event()
        self._lock = asyncio.Lock()
        self._loop_task: asyncio.Task | None = None

    @classmethod
    def from_config(cls, path: str | Path = "tool-reducer.yaml", **kwargs) -> "MCPGateway":
        return cls(Config.load(path), **kwargs)

    # ---- lifecycle ----
    async def start(self, background: bool = True) -> None:
        """Connect and begin syncing. With background=False, call sync() yourself."""
        self.records = await asyncio.to_thread(self.store.records)
        for name, spec in self.config.servers.items():
            conn = ServerConnection(name, spec, self._changed.set, self.config.call_timeout)
            conn.start()
            self.connections[name] = conn
        if background:
            self._loop_task = asyncio.create_task(self._sync_loop())

    async def close(self) -> None:
        if self._loop_task:
            self._loop_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._loop_task
        await asyncio.gather(*(c.stop() for c in self.connections.values()))
        self.store.close()

    async def __aenter__(self) -> "MCPGateway":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def wait_ready(self) -> None:
        """Wait until every reachable server's tools are searchable."""
        await self._ready.wait()

    async def _wait_connections(self) -> None:
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(*(c.attempted.wait() for c in self.connections.values())),
                self.config.call_timeout)

    async def _sync_loop(self) -> None:
        await self._wait_connections()
        while True:
            self._changed.clear()
            try:
                await self.sync()
            except Exception:
                log.exception("sync failed; will retry")
            finally:
                self._ready.set()  # never leave callers waiting forever
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._changed.wait(), self.config.sync_interval or None)

    # ---- sync ----
    def _fingerprint(self, record: ToolRecord, described: bool) -> str:
        parts = [record.name, record.description, record.input_schema, record.annotations,
                 self.embedder.signature, self.describer.signature if described else "raw"]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _to_record(self, server: str, tool: types.Tool) -> ToolRecord:
        schema = tool.input_schema or {"type": "object"}
        annotations = tool.annotations.model_dump(by_alias=True, exclude_none=True) if tool.annotations else {}
        record = ToolRecord(f"{server}.{tool.name}", server, tool.name, tool.description or "",
                            schema, annotations)
        params = " ".join(
            f"{k} {v.get('description', '') if isinstance(v, dict) else ''}"
            for k, v in (schema.get("properties") or {}).items())
        record.texts = [f"{server} {' '.join(tokenize(tool.name))}. {record.description} {params}".strip()[:2000]]
        return record

    async def _save(self, record: ToolRecord) -> None:
        vectors = await asyncio.to_thread(self.embedder.embed, record.texts)
        await asyncio.to_thread(self.store.upsert, record, vectors)
        self.records[record.id] = record

    async def sync(self) -> dict:
        """Add new tools, update changed ones, delete removed ones.

        A server that cannot be reached keeps its existing entries.
        """
        async with self._lock:
            report: dict = {"added": [], "updated": [], "removed": [], "unreachable": []}
            self.records = await asyncio.to_thread(self.store.records)
            to_describe: list[ToolRecord] = []

            for server, conn in self.connections.items():
                try:
                    tools = await conn.list_tools()
                except Exception as exc:
                    log.warning("cannot list tools of %s: %s", server, exc)
                    report["unreachable"].append(server)
                    if conn.client is not None:
                        conn.reconnect()
                    continue
                live = {r.id: r for r in (self._to_record(server, t) for t in tools)}
                for tool_id, record in live.items():
                    old = self.records.get(tool_id)
                    done = self._fingerprint(record, described=bool(self.describer))
                    raw = self._fingerprint(record, described=False)
                    if old and old.fingerprint == done:
                        continue
                    if self.describer:
                        to_describe.append(record)
                        if old and old.fingerprint == raw:
                            continue  # indexed, only the LLM text is missing
                    record.fingerprint = raw
                    await self._save(record)  # searchable right away
                    report["updated" if old else "added"].append(tool_id)
                for tool_id, old in list(self.records.items()):
                    if old.server == server and tool_id not in live:
                        await self._remove(tool_id, report)

            # servers that were taken out of the config
            for tool_id, old in list(self.records.items()):
                if old.server not in self.config.servers:
                    await self._remove(tool_id, report)

            self._ready.set()
            await self._describe(to_describe)
            if report["added"] or report["updated"] or report["removed"]:
                log.info("sync: +%d ~%d -%d (%d tools)", len(report["added"]), len(report["updated"]),
                         len(report["removed"]), len(self.records))
            return report

    async def _remove(self, tool_id: str, report: dict) -> None:
        await asyncio.to_thread(self.store.delete, tool_id)
        self.records.pop(tool_id, None)
        report["removed"].append(tool_id)

    async def _describe(self, records: list[ToolRecord]) -> None:
        limit = asyncio.Semaphore(4)

        async def one(record: ToolRecord) -> None:
            async with limit:
                try:
                    extra = await asyncio.to_thread(self.describer.describe, record)
                    record.texts = [record.texts[0], *extra]
                    record.fingerprint = self._fingerprint(record, described=True)
                    await self._save(record)
                except Exception as exc:  # stays searchable; retried on next sync
                    log.warning("LLM description failed for %s: %s", record.id, exc)

        await asyncio.gather(*(one(r) for r in records))

    # ---- the two tools ----
    def allowed(self, tool_id: str) -> bool:
        return (any(fnmatchcase(tool_id, p) for p in self.config.allow)
                and not any(fnmatchcase(tool_id, p) for p in self.config.deny))

    async def search(self, query: str, limit: int | None = None) -> list[dict]:
        await self.wait_ready()
        limit = max(1, min(int(limit or self.config.top_k), 20))
        pool = len(self.records) or 1  # rank everything, then filter by permission
        vector = (await asyncio.to_thread(self.embedder.embed, [query]))[0]
        by_vector = await asyncio.to_thread(self.store.search, vector, pool)
        records = [r for r in self.records.values() if self.allowed(r.id)]
        ranked = fuse([i for i in by_vector if self.allowed(i) and i in self.records],
                      bm25(query, records, pool))
        results = []
        for tool_id in ranked[:limit]:
            r = self.records[tool_id]
            if self.config.compact:
                item = compact_tool(r.id, r.description, r.input_schema)
            else:
                item = {"name": r.id, "description": r.description, "input_schema": r.input_schema}
            if r.annotations:
                item["annotations"] = r.annotations
            results.append(item)
        return results

    async def execute(self, name: str, arguments: dict | None = None) -> types.CallToolResult:
        await self.wait_ready()
        arguments = arguments or {}
        record = self.records.get(name)
        if record is None or not self.allowed(name):
            return _error(f"Unknown tool {name!r}. Use search_tools to get the exact name.")
        try:
            jsonschema.validate(arguments, record.input_schema)
        except jsonschema.ValidationError as exc:
            where = ".".join(str(p) for p in exc.absolute_path) or "arguments"
            return _error(f"Invalid {where}: {exc.message}. Schema: {json.dumps(record.input_schema)}")
        except jsonschema.SchemaError:
            log.debug("server schema for %s is invalid; skipping validation", name)
        conn = self.connections.get(record.server)
        if conn is None or conn.client is None:
            return _error(f"Server {record.server!r} is not connected right now. Try again shortly.")
        try:
            return await conn.call_tool(record.name, arguments)
        except Exception as exc:
            return _error(f"{name} failed: {exc}. The action may or may not have happened.")

    # ---- helpers for calling an LLM API directly ----
    async def dispatch(self, tool_name: str, args: dict) -> str:
        """Handle a search_tools / execute_tool call from any LLM. Returns text."""
        if tool_name == "search_tools":
            return json.dumps(await self.search(args["query"], args.get("limit")))
        if tool_name == "execute_tool":
            result = await self.execute(args["name"], args.get("arguments"))
            text = "\n".join(
                c.text if isinstance(c, types.TextContent) else c.model_dump_json() for c in result.content)
            if not text and result.structured_content is not None:
                text = json.dumps(result.structured_content)
            return f"ERROR: {text}" if result.is_error else text
        return f"ERROR: unknown function {tool_name}"

    @staticmethod
    def openai_tools() -> list[dict]:
        return [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                                  "parameters": s["input_schema"]}}
                for s in (SEARCH_SPEC, EXECUTE_SPEC)]

    @staticmethod
    def anthropic_tools() -> list[dict]:
        return [dict(SEARCH_SPEC), dict(EXECUTE_SPEC)]
