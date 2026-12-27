import asyncio

import pytest

from tool_reducer.trim import NOTE, BatchToolCallTrimmer, ToolCallTrimmer


def turn(i):
    def call(cid, name):
        return {"role": "assistant", "tool_calls": [{"id": cid, "function": {"name": name}}]}

    return [{"role": "user", "content": "q"},
            call(f"s{i}", "search_tools"), {"role": "tool", "tool_call_id": f"s{i}", "content": "BIG"},
            call(f"e{i}", "execute_tool"), {"role": "tool", "tool_call_id": f"e{i}", "content": "OUT"}]


def test_only_old_search_results_are_shortened():
    history = turn(1) + turn(2)
    sent = ToolCallTrimmer().trim(history)
    assert [m["content"] for m in sent if m["role"] == "tool"] == [NOTE, "OUT", "BIG", "OUT"]
    assert history[2]["content"] == "BIG" and len(sent) == len(history)


def test_langchain_middleware():
    pytest.importorskip("langchain")
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tool_reducer.middleware import ToolCallTrimMiddleware

    history = []
    for i in "12":
        history += [HumanMessage("q"),
                    AIMessage("", tool_calls=[{"id": i, "name": "search_tools", "args": {}}]),
                    ToolMessage("BIG", tool_call_id=i)]

    class Request:
        def __init__(self, messages):
            self.messages = messages

        def override(self, messages):
            return Request(messages)

    async def handler(request):
        return request

    middleware = ToolCallTrimMiddleware()
    for sent in (middleware.wrap_model_call(Request(history), lambda r: r),
                 asyncio.run(middleware.awrap_model_call(Request(history), handler))):
        assert [m.content for m in sent.messages if m.type == "tool"] == [NOTE, "BIG"]
    assert history[2].content == "BIG"


def _chat(questions):
    messages = []
    for i in range(questions):
        messages += [
            {"role": "user", "content": f"q{i}"},
            {"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": "search_tools"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": "result"},
        ]
    return messages


def _trimmed(messages):
    return [m["tool_call_id"] for m in messages if m.get("role") == "tool" and m["content"] != "result"]


@pytest.mark.parametrize("questions,expected", [(0, 0), (1, 0), (3, 0), (4, 3), (6, 3), (7, 6)])
def test_batch_trim(questions, expected):
    original = _chat(questions)
    out = BatchToolCallTrimmer(batch=3).trim(original)
    assert _trimmed(out) == [f"c{i}" for i in range(expected)]
    assert _trimmed(original) == []


def test_batch_middleware():
    pytest.importorskip("langchain")
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tool_reducer.middleware import BatchToolCallTrimMiddleware

    messages = []
    for i in range(3):
        messages += [HumanMessage("q"),
                     AIMessage("", tool_calls=[{"name": "search_tools", "args": {}, "id": f"c{i}"}]),
                     ToolMessage("result", tool_call_id=f"c{i}")]
    out = BatchToolCallTrimMiddleware(batch=2).trim(messages)
    assert [m.content == "result" for m in out if isinstance(m, ToolMessage)] == [False, False, True]
    with pytest.raises(ValueError):
        BatchToolCallTrimMiddleware(batch=0)
