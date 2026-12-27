"""Short form of a tool for search results: name, one sentence and a parameter line.

    {"name": "create_ticket", "description": "Create a ticket.",
     "parameters": "title*, priority(low|high), count:integer, due:date, meta:{owner*, tags:string[]}"}

`*` means required and a parameter without a type is a string. The full schema is not lost:
execute_tool checks arguments against it and returns it when they are wrong.
"""
from __future__ import annotations

import json
import re

_MAX_DESCRIPTION = 200
_MAX_CHOICES = 20
_MAX_DEPTH = 2  # how far into nested objects and arrays to go


def first_sentence(text: str) -> str:
    line = (text or "").strip().split("\n")[0]
    sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)[0]
    if len(sentence) <= _MAX_DESCRIPTION:
        return sentence
    return sentence[:_MAX_DESCRIPTION].rsplit(" ", 1)[0] + "..."


def _resolve(spec, root: dict) -> dict:
    """Follow a local $ref and unwrap Optional[...] (anyOf with null)."""
    for _ in range(5):  # a self-referencing schema must not loop forever
        if not isinstance(spec, dict):
            return {}
        ref = spec.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            target = root
            for part in ref[2:].split("/"):
                target = target.get(part, {}) if isinstance(target, dict) else {}
            spec = target
            continue
        options = spec.get("anyOf") or spec.get("oneOf")
        if options:
            real = [o for o in options if isinstance(o, dict) and o.get("type") != "null"]
            if len(real) == 1:
                spec = real[0]
                continue
        if len(spec.get("allOf") or []) == 1:
            spec = spec["allOf"][0]
            continue
        return spec
    return {}


def _choices(spec: dict) -> str:
    values = spec.get("enum") or ([spec["const"]] if "const" in spec else [])
    if not values or len(values) > _MAX_CHOICES:
        return ""
    return "(" + "|".join(v if isinstance(v, str) else json.dumps(v) for v in values) + ")"


def _kind(spec: dict, root: dict, depth: int) -> str:
    """The type of one parameter. Empty means a plain string."""
    spec = _resolve(spec, root)
    choices = _choices(spec)
    if choices:
        return choices
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if kind is None:
        options = spec.get("anyOf") or spec.get("oneOf") or []
        kinds = [_kind(o, root, depth) or "string" for o in options
                 if isinstance(o, dict) and o.get("type") != "null"]
        if kinds:
            return ":" + "|".join(dict.fromkeys(k.lstrip(":") for k in kinds))
        kind = "object" if "properties" in spec else "any"
    if kind == "string":
        return f":{spec['format']}" if spec.get("format") else ""
    if kind == "object" and spec.get("properties") and depth < _MAX_DEPTH:
        return ":{" + _params(spec, root, depth + 1) + "}"
    if kind == "array":
        item = _kind(spec.get("items") or {}, root, depth + 1) if depth < _MAX_DEPTH else ":any"
        return ":" + (item.lstrip(":") or "string") + "[]"
    return f":{kind}"


def _params(schema: dict, root: dict, depth: int = 0) -> str:
    required = set(schema.get("required") or [])
    return ", ".join(name + ("*" if name in required else "") + _kind(spec, root, depth)
                     for name, spec in (schema.get("properties") or {}).items())


def compact_tool(name: str, description: str, schema: dict) -> dict:
    return {"name": name, "description": first_sentence(description),
            "parameters": _params(_resolve(schema, schema), schema)}
