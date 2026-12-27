"""Vector stores. Each tool has several vectors (one per text); search returns
the best score per tool. Add your own database by subclassing Store."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from pathlib import Path

from .models import ToolRecord


class Store:
    def records(self) -> dict[str, ToolRecord]:
        raise NotImplementedError

    def upsert(self, record: ToolRecord, vectors: list[list[float]]) -> None:
        """Replace everything stored for record.id."""
        raise NotImplementedError

    def delete(self, tool_id: str) -> None:
        raise NotImplementedError

    def search(self, vector: list[float], limit: int) -> list[str]:
        """Tool ids, best first."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def _best_tools(hits, limit: int) -> list[str]:
    seen: list[str] = []
    for tool_id in hits:
        if tool_id not in seen:
            seen.append(tool_id)
    return seen[:limit]


class SQLiteStore(Store):
    """Default. One file, no server, fine up to a few thousand tools."""

    def __init__(self, collection: str, path: str = ".tool-reducer/index.db"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.collection = collection
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS tools (collection TEXT, id TEXT, record TEXT, vectors TEXT,"
            " PRIMARY KEY (collection, id))"
        )
        self.db.commit()

    def _query(self, sql, *args):
        with self.lock, self.db:
            return self.db.execute(sql, args).fetchall()

    def records(self):
        rows = self._query("SELECT record FROM tools WHERE collection=?", self.collection)
        return {r.id: r for r in (ToolRecord(**json.loads(row[0])) for row in rows)}

    def upsert(self, record, vectors):
        self._query("INSERT OR REPLACE INTO tools VALUES (?,?,?,?)", self.collection, record.id,
                    json.dumps(record.to_dict()), json.dumps(vectors))

    def delete(self, tool_id):
        self._query("DELETE FROM tools WHERE collection=? AND id=?", self.collection, tool_id)

    def search(self, vector, limit):
        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1.0)

        scored = []
        for tool_id, blob in self._query("SELECT id, vectors FROM tools WHERE collection=?", self.collection):
            scored.append((max(cosine(vector, v) for v in json.loads(blob)), tool_id))
        return [tool_id for _, tool_id in sorted(scored, reverse=True)[:limit]]

    def close(self):
        self.db.close()


class ChromaStore(Store):
    """pip install "tool-reducer[chroma]". Use `path` (local) or `url` (server)."""

    def __init__(self, collection: str, path: str = ".tool-reducer/chroma", url: str | None = None):
        import chromadb
        from urllib.parse import urlparse

        if url:
            u = urlparse(url)
            client = chromadb.HttpClient(host=u.hostname, port=u.port or 8000, ssl=u.scheme == "https")
        else:
            client = chromadb.PersistentClient(path=path)
        self.col = client.get_or_create_collection(collection, embedding_function=None,
                                                   metadata={"hnsw:space": "cosine"})

    def records(self):
        rows = self.col.get(where={"first": True}, include=["metadatas"])
        return {r.id: r for r in (ToolRecord(**json.loads(m["record"])) for m in rows["metadatas"])}

    def upsert(self, record, vectors):
        self.delete(record.id)
        blob = json.dumps(record.to_dict())
        metas = [{"tool_id": record.id, "first": i == 0, **({"record": blob} if i == 0 else {})}
                 for i in range(len(vectors))]
        self.col.add(ids=[f"{record.id}#{i}" for i in range(len(vectors))], embeddings=vectors, metadatas=metas)

    def delete(self, tool_id):
        self.col.delete(where={"tool_id": tool_id})

    def search(self, vector, limit):
        count = self.col.count()
        if not count:
            return []
        res = self.col.query(query_embeddings=[vector], n_results=min(count, limit * 12), include=["metadatas"])
        return _best_tools((m["tool_id"] for m in res["metadatas"][0]), limit)


class QdrantStore(Store):
    """pip install "tool-reducer[qdrant]". Use `url` (server/cloud) or `path` (local)."""

    def __init__(self, collection: str, url: str | None = None, path: str | None = None,
                 api_key: str | None = None):
        from qdrant_client import QdrantClient

        if url:
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
        self.name = collection

    def _filter(self, key, value):
        from qdrant_client import models as m

        return m.Filter(must=[m.FieldCondition(key=key, match=m.MatchValue(value=value))])

    def records(self):
        if not self.client.collection_exists(self.name):
            return {}
        out, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.name, scroll_filter=self._filter("first", True),
                                                limit=256, offset=offset, with_payload=True)
            for p in points:
                record = ToolRecord(**json.loads(p.payload["record"]))
                out[record.id] = record
            if offset is None:
                return out

    def upsert(self, record, vectors):
        from qdrant_client import models as m

        if not self.client.collection_exists(self.name):
            self.client.create_collection(
                self.name, vectors_config=m.VectorParams(size=len(vectors[0]), distance=m.Distance.COSINE))
        self.delete(record.id)
        blob = json.dumps(record.to_dict())
        self.client.upsert(self.name, points=[
            m.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{record.id}#{i}")), vector=v,
                          payload={"tool_id": record.id, "first": i == 0, **({"record": blob} if i == 0 else {})})
            for i, v in enumerate(vectors)])

    def delete(self, tool_id):
        if self.client.collection_exists(self.name):
            self.client.delete(self.name, points_selector=self._filter("tool_id", tool_id))

    def search(self, vector, limit):
        if not self.client.collection_exists(self.name):
            return []
        res = self.client.query_points(self.name, query=vector, limit=limit * 12, with_payload=True)
        return _best_tools((p.payload["tool_id"] for p in res.points), limit)

    def close(self):
        self.client.close()


STORES = {"sqlite": SQLiteStore, "chroma": ChromaStore, "qdrant": QdrantStore}


def make_store(cfg: dict, embedder_signature: str) -> Store:
    import hashlib

    cfg = dict(cfg)
    kind = cfg.pop("type", "sqlite")
    if kind not in STORES:
        raise ValueError(f"unknown store {kind!r}; choose from {sorted(STORES)}")
    # A different embedding model gets its own collection, so vector sizes never clash.
    suffix = hashlib.sha256(embedder_signature.encode()).hexdigest()[:8]
    return STORES[kind](collection=f"{cfg.pop('collection', 'tool_reducer')}_{suffix}", **cfg)
