"""双层记忆测试：分词、BM25、SQLite 持久化、滑窗、记忆工具。"""
from pa.memory import (BM25Index, LongTermMemory, ShortTermMemory,
                       register_memory_tools, tokenize)
from pa.tools import ToolRegistry


def test_tokenize_mixed():
    tokens = tokenize("LRU置换算法")
    assert "lru" in tokens
    assert "置换" in tokens and "算法" in tokens


def test_bm25_ranking():
    idx = BM25Index()
    idx.add(1, "LRU置换算法淘汰最久未使用的页面")
    idx.add(2, "今天食堂的红烧肉很好吃")
    idx.add(3, "页面置换算法有FIFO和CLOCK")
    hits = idx.search("页面置换算法", top_k=2)
    ids = [doc_id for doc_id, _ in hits]
    assert 1 in ids and 3 in ids and 2 not in ids


def test_bm25_empty():
    idx = BM25Index()
    assert idx.search("任意") == []
    idx.add(1, "内容")
    assert idx.search("") == []


def test_ltm_write_search():
    ltm = LongTermMemory()
    doc_id = ltm.write("组会改到周三下午3点", tags="日程")
    assert doc_id == 1 and ltm.count() == 1
    hits = ltm.search("组会 时间")
    assert hits and hits[0]["content"] == "组会改到周三下午3点"
    assert hits[0]["tags"] == "日程"


def test_ltm_persistence(tmp_path):
    db = str(tmp_path / "mem.sqlite3")
    ltm = LongTermMemory(db)
    ltm.write("开题截止12月20日")
    ltm.close()
    reopened = LongTermMemory(db)
    assert reopened.count() == 1
    assert reopened.search("开题 截止")[0]["content"] == "开题截止12月20日"
    reopened.close()


def test_short_term_sliding_window():
    stm = ShortTermMemory(max_messages=3)
    for i in range(5):
        stm.append({"role": "user", "content": str(i)})
    assert len(stm) == 3
    assert [m["content"] for m in stm.messages()] == ["2", "3", "4"]
    stm.clear()
    assert len(stm) == 0


def test_memory_tools_registered():
    reg = ToolRegistry()
    ltm = LongTermMemory()
    register_memory_tools(reg, ltm)
    assert "memory_write" in reg.names() and "memory_search" in reg.names()
    write = reg.call("memory_write", {"content": "房租每月1800元"})
    assert write.ok
    search = reg.call("memory_search", {"query": "房租"})
    assert search.ok and search.output[0]["content"] == "房租每月1800元"