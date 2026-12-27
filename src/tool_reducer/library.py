"""Bring your own tools, vector DB and LLM; get back two tools.

    scout = ToolReducer(tools=tools, vector_db=vector_db, llm=model)
    agent = create_deep_agent(model=model, tools=scout.client_tools())
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable

import jsonschema

from .compact import compact_tool
from .describe import Describer
from .embed import make_embedder, tokenize
from .models import ToolRecord
from .search import bm25, fuse
from .stores import SQLiteStore, Store

log = logging.getLogger("tool-reducer")

_META = "tool_reducer_id"
_KEY = "tool_reducer_key"      # what was indexed: tool + describer + embedding model
_COUNT = "tool_reducer_count"  # how many documents the tool has
_BATCH = 100  # texts per bulk insert


class _ChatModelDescriber(Describer):
    """Use any LangChain chat model to write the search text."""

    def __init__(self, model):
        self.model = model
        name = getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__
        self.signature = f"langchain-{name}"

    def complete(self, prompt):
        content = self.model.invoke(prompt).content
        if isinstance(content, str):
            return content
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


class ToolReducer:
    """
    tools:      list of LangChain tools and/or plain functions (type hints + docstring),
                or a (sync or async) function returning such a list, re-read on sync().
    refresh_interval: with a function as `tools`, call it again when this many
                seconds have passed, checked on the next search or execute.
    vector_db:  any LangChain VectorStore, a tool-reducer Store, or None (in memory).
                Give tool-reducer its own collection.
    llm:        any LangChain chat model, a tool-reducer Describer, or None.
    embeddings: used only when vector_db is not a LangChain VectorStore.
    cache_path: remembers LLM descriptions and what was written to vector_db.
    top_k:      how many tools one search returns.
    compact:    True: search returns short parameter lines instead of full schemas.
    max_workers: how many LLM description calls run in parallel.
                Default: the number of CPU cores.
    approve:    optional function(name, arguments) -> bool, asked before each execution.
    """

    def __init__(self, tools, vector_db: Any = None, llm: Any = None, *, embeddings: dict | None = None,
                 top_k: int = 2, compact: bool = True, allow: list[str] | None = None, deny: list[str] | None = None,
                 approve: Callable[[str, dict], bool] | None = None,
                 cache_path: str | None = ".tool-reducer/cache.json",
                 refresh_interval: float | None = None, max_workers: int | None = None):
        if max_workers is not None and max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.max_workers = max_workers or os.cpu_count() or 1
        self.compact = compact
        self.source = tools
        self.refresh_interval, self._synced_at = refresh_interval, 0.0
        self.top_k, self.allow, self.deny, self.approve = top_k, allow or ["*"], deny or [], approve
        self.describer = llm if llm is None or isinstance(llm, Describer) else _ChatModelDescriber(llm)

        self.vectorstore = self.store = self.embedder = None
        if vector_db is not None and not isinstance(vector_db, Store):
            if not hasattr(vector_db, "add_documents"):
                raise TypeError("vector_db must be a LangChain VectorStore, a tool-reducer Store, or None")
            self.vectorstore = vector_db
        else:
            self.embedder = make_embedder(embeddings or {"provider": "auto"})
            self.store = vector_db or SQLiteStore("tool_reducer", ":memory:")

        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

        self.records: dict[str, ToolRecord] = {}
        self.tools: dict[str, Any] = {}
        self._synced: dict[str, str] = {}  # written to the vector DB by this process
        self._ready = False
        self._lock = threading.Lock()

    # ---- indexing ----
    def sync(self, tools=None) -> dict:
        """Add new tools, update changed ones, delete removed ones."""
        if tools is not None:
            self.source = tools
        source = self.source
        if callable(source):
            source = source()
            if inspect.isawaitable(source):
                source = asyncio.run(source)
        return self._locked_index(list(source))

    def _locked_index(self, items: list) -> dict:
        with self._lock:
            return self._index(items)

    def _stale(self) -> bool:
        return (self._ready and self.refresh_interval is not None and callable(self.source)
                and time.monotonic() - self._synced_at >= self.refresh_interval)

    async def _refresh(self) -> None:
        if not self._ready:
            await self.async_sync()
        elif self._stale():
            self._synced_at = time.monotonic()  # one refresh at a time
            try:
                await self.async_sync()
            except Exception as exc:  # e.g. a server is down: keep the current tools
                log.warning("tool refresh failed, keeping the current tools: %s", exc)

    async def async_sync(self, tools=None) -> dict:
        if tools is not None:
            self.source = tools
        source = self.source
        if callable(source):
            source = source()
            if inspect.isawaitable(source):
                source = await source
        return await asyncio.to_thread(self._locked_index, list(source))

    def _as_tool(self, item):
        from langchain_core.tools import BaseTool, StructuredTool

        if isinstance(item, BaseTool):
            return item
        if inspect.iscoroutinefunction(item):
            return StructuredTool.from_function(coroutine=item)
        return StructuredTool.from_function(item)

    def _index(self, items: list) -> dict:
        tools: dict[str, Any] = {}
        for item in items:
            tool = self._as_tool(item)
            if tool.name in tools:
                raise ValueError(f"two tools are named {tool.name!r}; rename one "
                                 "(MultiServerMCPClient(..., tool_name_prefix=True) helps)")
            tools[tool.name] = tool

        report: dict = {"added": [], "updated": [], "removed": []}
        stored = self._stored([n for n in tools if n not in self._synced])
        pending: list = []      # (record, cached entry) for new or changed tools
        to_describe: list = []  # records that still need LLM text
        for name, tool in tools.items():
            schema = tool.tool_call_schema
            if not isinstance(schema, dict):
                schema = schema.model_json_schema()
            description = tool.description or ""
            signature = self.describer.signature if self.describer else "raw"
            fingerprint = hashlib.sha256(
                json.dumps([name, description, schema, signature], sort_keys=True).encode()).hexdigest()
            if self._synced.get(name) == fingerprint:
                continue
            params = " ".join(schema.get("properties") or {})
            record = ToolRecord(name, "local", name, description, schema, fingerprint=fingerprint,
                                texts=[f"{' '.join(tokenize(name))}. {description} {params}".strip()[:2000]])

            old = self.cache.get(name)
            found = stored.get(name)
            if found and found["key"] == self._index_key(fingerprint):
                # already in the vector DB (e.g. after a restart): no LLM, no write
                record.texts = found["texts"]
                self.records[name] = record
                self.cache[name] = {"fingerprint": fingerprint, "texts": record.texts,
                                    "count": len(record.texts)}
                self._synced[name] = fingerprint
                continue
            if found:
                old = {**(old or {"fingerprint": "", "texts": []}),
                       "count": max(found["count"], old["count"] if old else 0)}
            if old and old["fingerprint"] == fingerprint:
                record.texts = old["texts"]
            elif self.describer:
                to_describe.append(record)
            pending.append((record, old))

        failed = self._describe_all(to_describe)
        for record, old in pending:  # keep the LLM text even if a write below crashes
            if record.id not in failed:
                self.cache[record.id] = {"fingerprint": record.fingerprint, "texts": record.texts,
                                         "count": max(len(record.texts), old["count"] if old else 0)}
        self._save_cache()

        # Writes stay in one thread: not every vector DB is safe with concurrent writes.
        batch, size = [], 0
        for i, (record, old) in enumerate(pending):
            batch.append((record, old))
            size += len(record.texts)
            if size < _BATCH and i < len(pending) - 1:
                continue
            self._write([(r, o["count"] if o else 0) for r, o in batch], failed)
            for r, o in batch:  # recorded only after its batch was written
                described = r.id not in failed
                self.records[r.id] = r
                self.cache[r.id] = {"fingerprint": r.fingerprint if described else "",
                                    "texts": r.texts, "count": len(r.texts)}
                if described:
                    self._synced[r.id] = r.fingerprint
                if not o:
                    report["added"].append(r.id)
                elif o["fingerprint"] != r.fingerprint:
                    report["updated"].append(r.id)
            batch, size = [], 0

        for name in list(self.cache):
            if name not in tools:
                self._delete(name, self.cache.pop(name)["count"])
                self.records.pop(name, None)
                self._synced.pop(name, None)
                report["removed"].append(name)

        self.tools = tools
        self._ready = True
        self._synced_at = time.monotonic()
        self._save_cache()
        return report

    def _describe_all(self, records: list) -> set[str]:
        """Add LLM text to the records in parallel. Returns the names that failed."""
        def one(record: ToolRecord):
            try:
                record.texts += self.describer.describe(record)
            except Exception as exc:  # still searchable; retried on the next sync
                log.warning("LLM description failed for %s: %s", record.id, exc)
                return record.id
            return None

        if not records:
            return set()
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(records))) as pool:
            return {name for name in pool.map(one, records) if name}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.cache_path.with_name(self.cache_path.name + ".tmp")
        temp.write_text(json.dumps(self.cache), encoding="utf-8")
        os.replace(temp, self.cache_path)  # a crash never leaves a half-written file

    def _index_key(self, fingerprint: str) -> str:
        embeddings = getattr(self.vectorstore, "embeddings", None)
        model = getattr(embeddings, "model", None) or getattr(embeddings, "model_name", "")
        return f"{fingerprint}|{type(embeddings).__name__}|{model}"

    def _stored(self, names: list) -> dict:
        """What the vector DB already holds: {name: {key, count, texts}}."""
        if self.vectorstore is None or not names:
            return {}
        try:
            first = self.vectorstore.get_by_ids([self._doc_id(n, 0) for n in names])
            counts = {d.metadata[_META]: int(d.metadata[_COUNT]) for d in first if _COUNT in d.metadata}
            if not counts:
                return {}
            docs = {d.id: d for d in self.vectorstore.get_by_ids(
                [self._doc_id(n, i) for n, c in counts.items() for i in range(c)])}
        except Exception as exc:  # not supported by this DB, or a new one: write everything
            log.info("cannot read existing entries, re-indexing: %s", exc)
            return {}
        found = {}
        for name, count in counts.items():
            parts = [docs.get(self._doc_id(name, i)) for i in range(count)]
            complete = all(parts) and len({d.metadata.get(_KEY) for d in parts}) == 1
            found[name] = {"count": count, "key": parts[0].metadata.get(_KEY) if complete else None,
                           "texts": [d.page_content for d in parts] if complete else []}
        return found

    def _write(self, batch: list, failed: set) -> None:
        """Write [(record, old_count), ...] with one embedding / insert call."""
        if self.store:
            vectors = self.embedder.embed([t for record, _ in batch for t in record.texts])
            start = 0
            for record, _ in batch:
                self.store.upsert(record, vectors[start:start + len(record.texts)])
                start += len(record.texts)
            return
        from langchain_core.documents import Document

        stale, documents, ids = [], [], []
        for record, old_count in batch:
            stale += [self._doc_id(record.id, i) for i in range(max(old_count, len(record.texts)))]
            ids += [self._doc_id(record.id, i) for i in range(len(record.texts))]
            meta = {_META: record.id, _COUNT: len(record.texts),
                    _KEY: "" if record.id in failed else self._index_key(record.fingerprint)}
            documents += [Document(page_content=t, metadata=meta) for t in record.texts]
        self.vectorstore.delete(ids=stale)
        self.vectorstore.add_documents(documents, ids=ids)

    def _delete(self, name: str, count: int) -> None:
        if self.store:
            self.store.delete(name)
        elif count:
            self.vectorstore.delete(ids=[self._doc_id(name, i) for i in range(count)])

    @staticmethod
    def _doc_id(name: str, i: int) -> str:
        # UUIDs are accepted by every vector database
        import uuid

        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"tool-reducer/{name}/{i}"))

    # ---- search and execute ----
    def _allowed(self, name: str) -> bool:
        return (any(fnmatchcase(name, p) for p in self.allow)
                and not any(fnmatchcase(name, p) for p in self.deny))

    def search(self, query: str, limit: int | None = None) -> list[dict]:
        if not self._ready:
            self.sync()
        elif self._stale():
            self._synced_at = time.monotonic()
            try:
                self.sync()
            except Exception as exc:
                log.warning("tool refresh failed, keeping the current tools: %s", exc)
        limit = max(1, min(int(limit or self.top_k), 20))
        with self._lock:
            records = [r for r in self.records.values() if self._allowed(r.id)]
            if not records:
                return []
            if self.store:
                by_vector = self.store.search(self.embedder.embed([query])[0], len(self.records))
            else:
                docs = self.vectorstore.similarity_search(query, k=min(len(self.records) * 12, limit * 12))
                by_vector = list(dict.fromkeys(d.metadata.get(_META) for d in docs))
            allowed = {r.id for r in records}
            ranked = fuse([n for n in by_vector if n in allowed], bm25(query, records, len(records)))
            found = [self.records[n] for n in ranked[:limit]]
            if self.compact:
                return [compact_tool(r.id, r.description, r.input_schema) for r in found]
            return [{"name": r.id, "description": r.description, "input_schema": r.input_schema}
                    for r in found]

    async def async_execute(self, name: str, arguments: dict | None = None) -> str:
        await self._refresh()
        arguments = arguments or {}
        tool = self.tools.get(name)
        if tool is None or not self._allowed(name):
            return f"ERROR: unknown tool {name!r}. Use search_tools to get the exact name."
        try:
            jsonschema.validate(arguments, self.records[name].input_schema)
        except jsonschema.ValidationError as exc:
            return f"ERROR: invalid arguments: {exc.message}. Schema: {json.dumps(self.records[name].input_schema)}"
        except jsonschema.SchemaError:
            pass
        if self.approve and not self.approve(name, arguments):
            return "ERROR: the user declined this call."
        try:
            result = await tool.ainvoke(arguments)
        except Exception as exc:
            return f"ERROR: {name} failed: {exc}"
        return result if isinstance(result, str) else json.dumps(result, default=str)

    def execute(self, name: str, arguments: dict | None = None) -> str:
        return asyncio.run(self.async_execute(name, arguments))

    def _returns(self) -> str:
        return "their parameters (* = required, no type means string)" if self.compact else "input schemas"

    # ---- the two tools ----
    def client_tools(self) -> list:
        """[search_tools, execute_tool] as LangChain tools. Works with invoke and ainvoke."""
        from langchain_core.tools import StructuredTool

        if not self._ready and not inspect.iscoroutinefunction(self.source):
            self.sync()

        def search_tools(query: str) -> str:
            return json.dumps(self.search(query))

        async def asearch_tools(query: str) -> str:
            await self._refresh()
            return await asyncio.to_thread(search_tools, query)

        def execute_tool(name: str, arguments: dict) -> str:
            return self.execute(name, arguments)

        async def aexecute_tool(name: str, arguments: dict) -> str:
            return await self.async_execute(name, arguments)

        return [
            StructuredTool.from_function(
                func=search_tools, coroutine=asearch_tools, name="search_tools",
                description="Find tools for a task. Describe what you want to do. Returns tool names and "
                            f"{self._returns()}. If nothing fits, search again with different words."),
            StructuredTool.from_function(
                func=execute_tool, coroutine=aexecute_tool, name="execute_tool",
                description="Run a tool returned by search_tools, with arguments matching its parameters."),
        ]
