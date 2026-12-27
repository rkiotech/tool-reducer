"""Load YAML/JSON config. `${VAR}` and `${VAR:-default}` are read from the environment."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SERVER_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


class ConfigError(ValueError):
    pass


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def repl(m: re.Match) -> str:
        found = os.environ.get(m[1], m[2])
        if found is None:
            raise ConfigError(f"environment variable {m[1]} is not set")
        return found

    return _ENV.sub(repl, value)


@dataclass
class Config:
    servers: dict[str, dict]
    llm: dict = field(default_factory=lambda: {"provider": "none"})
    embeddings: dict = field(default_factory=lambda: {"provider": "auto"})
    store: dict = field(default_factory=lambda: {"type": "sqlite"})
    allow: list[str] = field(default_factory=lambda: ["*"])
    deny: list[str] = field(default_factory=list)
    top_k: int = 2
    compact: bool = True
    sync_interval: float = 300.0
    call_timeout: float = 60.0

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        raw = _expand(raw or {})
        servers = raw.get("mcpServers") or raw.get("servers") or {}
        if not servers:
            raise ConfigError("no servers: add at least one under `mcpServers`")
        for name, spec in servers.items():
            if not _SERVER_NAME.match(name):
                raise ConfigError(f"server name {name!r}: use only letters, digits, _ and -")
            if not isinstance(spec, dict) or bool(spec.get("command")) == bool(spec.get("url")):
                raise ConfigError(f"server {name!r} needs exactly one of `command` or `url`")
        perms = raw.get("permissions") or {}
        cfg = cls(servers=servers)
        for key in ("llm", "embeddings", "store"):
            if raw.get(key):
                setattr(cfg, key, raw[key])
        cfg.allow = perms.get("allow", cfg.allow)
        cfg.deny = perms.get("deny", cfg.deny)
        cfg.top_k = int((raw.get("search") or {}).get("top_k", cfg.top_k))
        cfg.compact = bool((raw.get("search") or {}).get("compact", cfg.compact))
        cfg.sync_interval = float((raw.get("sync") or {}).get("interval", cfg.sync_interval))
        cfg.call_timeout = float(raw.get("call_timeout", cfg.call_timeout))
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"config file not found: {path} (create one with `tool-reducer init`)")
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        cfg = cls.from_dict(raw)
        # Keep the default index next to the config, not in whatever directory we start from.
        if cfg.store.get("type", "sqlite") in ("sqlite", "chroma") and not cfg.store.get("url"):
            default = ".tool-reducer/index.db" if cfg.store.get("type", "sqlite") == "sqlite" else ".tool-reducer/chroma"
            p = Path(cfg.store.get("path", default)).expanduser()
            cfg.store = {**cfg.store, "path": str(p if p.is_absolute() else path.resolve().parent / p)}
        return cfg
