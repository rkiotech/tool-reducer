import json

import pytest

from tool_reducer.compact import compact_tool, first_sentence


def test_parameter_line():
    schema = {
        "type": "object",
        "required": ["title", "meta"],
        "properties": {
            "title": {"type": "string", "description": "long text that must not appear"},
            "priority": {"anyOf": [{"$ref": "#/$defs/Priority"}, {"type": "null"}]},
            "count": {"type": ["integer", "null"]},
            "due": {"type": "string", "format": "date"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "meta": {"type": "object", "required": ["owner"], "properties": {"owner": {"type": "string"}}},
            "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        },
        "$defs": {"Priority": {"type": "string", "enum": ["low", "high"]}},
    }
    hit = compact_tool("t", "Create a ticket. Use it only when asked.", schema)
    assert hit["description"] == "Create a ticket."
    assert hit["parameters"] == ("title*, priority(low|high), count:integer, due:date, tags:string[], "
                                 "meta*:{owner*}, id:string|integer")


def test_odd_schemas_do_not_break():
    loop = {"properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}}}}
    assert compact_tool("t", "", loop)["parameters"].startswith("a:{")
    assert compact_tool("t", "", {"type": "object"})["parameters"] == ""
    assert first_sentence("x" * 500).endswith("...")


def test_library_defaults_and_full_mode():
    pytest.importorskip("langchain_core")
    from tool_reducer import ToolReducer

    from test_parallel import make_tools

    def build(**kwargs):
        return ToolReducer(make_tools(5), embeddings={"provider": "hash"}, cache_path=None, **kwargs)

    hits = build().search("tool")
    assert len(hits) == 2 and set(hits[0]) == {"name", "description", "parameters"}
    full = build(compact=False, top_k=3).search("tool")
    assert len(full) == 3 and "input_schema" in full[0]
    search, execute = build().client_tools()
    assert "parameters" in json.loads(search.invoke({"query": "tool"}))[0]
    error = execute.invoke({"name": "tool_1", "arguments": {}})
    assert error.startswith("ERROR") and "Schema:" in error
