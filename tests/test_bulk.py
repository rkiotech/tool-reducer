import pytest

pytest.importorskip("langchain_core")

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from tool_reducer import ToolReducer

from test_parallel import make_tools


class Counting(InMemoryVectorStore):
    def __init__(self):
        super().__init__(DeterministicFakeEmbedding(size=16))
        self.inserts, self.deletes = [], 0

    def add_documents(self, documents, **kwargs):
        self.inserts.append(len(documents))
        return super().add_documents(documents, **kwargs)

    def delete(self, ids=None, **kwargs):
        self.deletes += 1
        return super().delete(ids=ids, **kwargs)


@pytest.mark.parametrize("n, inserts", [(1, [1]), (100, [100]), (250, [100, 100, 50])])
def test_tools_are_inserted_in_bulk(n, inserts):
    db = Counting()
    report = ToolReducer(make_tools(n), vector_db=db, cache_path=None).sync()
    assert db.inserts == inserts and db.deletes == len(inserts)
    assert len(report["added"]) == n and len(db.store) == n
