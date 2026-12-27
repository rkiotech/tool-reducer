"""Embedding backends. Add your own by subclassing Embedder."""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
import os
import re

import httpx

log = logging.getLogger("tool-reducer")


def tokenize(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)  # createRefund -> create Refund
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


class Embedder:
    signature = "base"  # changes whenever the vectors would change

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class HashEmbedder(Embedder):
    """Zero-dependency word/trigram hashing. Matches spelling, NOT meaning."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.signature = f"hash-{dim}"

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in tokenize(text):
                padded = f"#{word}#"
                for feat in [word] + [padded[i : i + 3] for i in range(len(padded) - 2)]:
                    h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
                    vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedEmbedder(Embedder):
    """Free local embeddings (pip install "tool-reducer[local]")."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model)
        self.signature = f"fastembed-{model}"

    def embed(self, texts):
        return [[float(x) for x in v] for v in self.model.embed(texts)]


class OpenAICompatibleEmbedder(Embedder):
    """Any /embeddings endpoint: OpenAI, Gemini, Ollama, vLLM, LiteLLM, ..."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None):
        self.model = model
        self.url = base_url.rstrip("/") + "/embeddings"
        self.key = api_key or os.environ.get("OPENAI_API_KEY")
        self.signature = f"openai-{base_url}-{model}"

    def embed(self, texts):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            r = httpx.post(self.url, headers=headers, timeout=60,
                           json={"model": self.model, "input": texts[i : i + 64]})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return out


def make_embedder(cfg: dict) -> Embedder:
    cfg = dict(cfg)
    provider = cfg.pop("provider", "auto")
    if provider == "auto":
        if importlib.util.find_spec("fastembed"):
            provider = "fastembed"
        else:
            log.warning('using keyword-style "hash" embeddings. For meaning-based search: pip install "tool-reducer[local]"')
            provider = "hash"
    kinds = {"hash": HashEmbedder, "fastembed": FastEmbedEmbedder, "openai": OpenAICompatibleEmbedder}
    if provider not in kinds:
        raise ValueError(f"unknown embeddings provider {provider!r}; choose from {sorted(kinds)}")
    return kinds[provider](**cfg)
