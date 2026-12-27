"""Hybrid ranking: vector search + BM25 keywords, merged by reciprocal rank fusion."""
from __future__ import annotations

import math
from collections import Counter

from .embed import tokenize
from .models import ToolRecord


def bm25(query: str, records: list[ToolRecord], limit: int) -> list[str]:
    docs = {r.id: tokenize(" ".join([r.id, r.description, *r.texts])) for r in records}
    if not docs:
        return []
    avg = sum(len(d) for d in docs.values()) / len(docs) or 1
    df = Counter(t for d in docs.values() for t in set(d))
    scores = {}
    for tool_id, doc in docs.items():
        tf = Counter(doc)
        score = sum(
            math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(doc) / avg))
            for t in set(tokenize(query)) if t in tf
        )
        if score > 0:
            scores[tool_id] = score
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def fuse(*rankings: list[str]) -> list[str]:
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, tool_id in enumerate(ranking):
            scores[tool_id] += 1 / (60 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))
