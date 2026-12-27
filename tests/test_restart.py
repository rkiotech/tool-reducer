import pytest

pytest.importorskip("langchain_core")

from tool_reducer import ToolReducer
from tool_reducer.describe import Describer

from test_bulk import Counting
from test_parallel import make_tools


class Llm(Describer):
    signature = "test"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return '{"description": "d", "examples": ["e"]}'


def start(db, llm, n=5, cache=None):
    reducer = ToolReducer(make_tools(n), vector_db=db, llm=llm, cache_path=cache)
    return reducer, reducer.sync()


def test_restart_without_cache_file_does_no_work():
    db, llm = Counting(), Llm()
    start(db, llm)
    db.inserts.clear()
    reducer, report = start(db, llm)  # new process, cache file gone
    assert llm.calls == 5 and db.inserts == [] and report["added"] == []
    assert len(reducer.records["tool_1"].texts) == 3
    assert reducer.search("tool_1")


def test_only_new_tools_are_indexed_after_restart():
    db, llm = Counting(), Llm()
    start(db, llm)
    db.inserts.clear()
    start(db, llm, n=7)
    assert llm.calls == 7 and db.inserts == [6]


def test_crash_during_write_keeps_llm_text(tmp_path):
    class Broken(Counting):
        def add_documents(self, documents, **kwargs):
            raise ConnectionError("crash")

    llm, cache = Llm(), str(tmp_path / "cache.json")
    with pytest.raises(ConnectionError):
        start(Broken(), llm, cache=cache)
    db = Counting()
    start(db, llm, cache=cache)
    assert llm.calls == 5 and len(db.store) == 15
