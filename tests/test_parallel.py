import threading

from tool_reducer import ToolReducer
from tool_reducer.describe import Describer
from tool_reducer.stores import SQLiteStore


def make_tools(n):
    def make(i):
        def tool(x: str) -> str:
            """Do something."""
            return x

        tool.__name__ = f"tool_{i}"
        return tool

    return [make(i) for i in range(n)]


class Waiting(Describer):
    """Every call blocks until `parties` calls are running at once."""

    signature = "test"

    def __init__(self, parties, fail=()):
        self.barrier = threading.Barrier(parties, timeout=10)
        self.fail = set(fail)

    def complete(self, prompt):
        self.barrier.wait()
        if any(f'"name": "{name}"' in prompt for name in self.fail):
            raise RuntimeError("boom")
        return '{"description": "d", "examples": ["e"]}'


def build(llm, n, workers):
    reducer = ToolReducer(make_tools(n), llm=llm, embeddings={"provider": "hash"},
                          vector_db=SQLiteStore("t", ":memory:"), cache_path=None, max_workers=workers)
    return reducer, reducer.sync()


def test_calls_run_in_parallel_and_one_failure_is_isolated():
    reducer, report = build(Waiting(4, fail=["tool_2"]), 8, 4)
    assert len(report["added"]) == 8
    assert "tool_2" not in reducer._synced and len(reducer._synced) == 7
    assert len(reducer.records["tool_1"].texts) == 3
    assert len(reducer.records["tool_2"].texts) == 1


def test_default_workers_is_core_count(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 64)
    reducer, _ = build(None, 1, None)
    assert reducer.max_workers == 64
