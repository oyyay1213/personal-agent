"""双层记忆：滑窗短期记忆 + SQLite/BM25 长期记忆。

- ShortTermMemory：固定容量滑窗，保存最近对话消息；
- LongTermMemory：SQLite 持久化事实/决策/任务结论，纯 Python BM25 检索；
- 中文分词采用"ASCII 词 + CJK 二元组"策略，无需 jieba 等外部依赖；
- 记忆读写可注册为工具，交给智能体自主调用。
"""

import math
import re
import sqlite3
import threading
from collections import Counter, deque
from datetime import datetime, timezone


def tokenize(text: str) -> list:
    """混合分词：英文/数字按词，中文按二元组（单字保留）。确定性、零依赖。"""
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


class BM25Index:
    """纯 Python BM25（k1=1.5, b=0.75），同分按文档 id 升序保证确定性。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: dict[int, list] = {}
        self._tf: dict[int, Counter] = {}
        self._df: Counter = Counter()
        self._total_len = 0

    def add(self, doc_id: int, text: str) -> None:
        tokens = tokenize(text)
        if doc_id in self._docs:
            self.remove(doc_id)
        self._docs[doc_id] = tokens
        tf = Counter(tokens)
        self._tf[doc_id] = tf
        self._df.update(tf.keys())
        self._total_len += len(tokens)

    def remove(self, doc_id: int) -> None:
        if doc_id not in self._docs:
            return
        self._total_len -= len(self._docs.pop(doc_id))
        self._df.subtract(self._tf.pop(doc_id).keys())
        self._df = Counter({k: v for k, v in self._df.items() if v > 0})

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, top_k: int = 3) -> list:
        """返回 [(doc_id, score)]，按分数降序。空索引/空查询返回 []。"""
        if not self._docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        n = len(self._docs)
        avgdl = self._total_len / n
        scores: dict[int, float] = {}
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._tf.items():
                f = tf.get(term, 0)
                if f == 0:
                    continue
                dl = len(self._docs[doc_id])
                denom = f + self.k1 * (1 - self.b + self.b * dl / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * f * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


class LongTermMemory:
    """SQLite 持久化长期记忆 + BM25 检索索引（启动时从库重建）。"""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'fact', "
            "content TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '')"
        )
        self._conn.commit()
        self.index = BM25Index()
        for row in self._conn.execute("SELECT id, content FROM memories"):
            self.index.add(row["id"], row["content"])

    def write(self, content: str, kind: str = "fact", tags: str = "") -> int:
        """写入一条记忆，返回自增 id。"""
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memories (ts, kind, content, tags) VALUES (?, ?, ?, ?)",
                (ts, kind, content, tags),
            )
            self._conn.commit()
            doc_id = int(cur.lastrowid)
            self.index.add(doc_id, content)
        return doc_id

    def search(self, query: str, top_k: int = 3) -> list:
        """BM25 检索，返回 [{id, content, kind, tags, score}]。"""
        hits = self.index.search(query, top_k)
        results = []
        for doc_id, score in hits:
            row = self._conn.execute(
                "SELECT id, kind, content, tags FROM memories WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is not None:
                results.append({"id": row["id"], "kind": row["kind"],
                                "content": row["content"], "tags": row["tags"],
                                "score": round(score, 4)})
        return results

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def close(self) -> None:
        self._conn.close()


class ShortTermMemory:
    """滑窗短期记忆：只保留最近 max_messages 条消息。"""

    def __init__(self, max_messages: int = 20):
        self._buf: deque = deque(maxlen=max_messages)

    def append(self, message: dict) -> None:
        self._buf.append(dict(message))

    def messages(self) -> list:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


def register_memory_tools(registry, ltm: LongTermMemory) -> None:
    """把记忆读写注册为智能体工具（记忆即工具）。"""

    @registry.register
    def memory_write(content: str, tags: str = "") -> str:
        """把重要事实/决策写入长期记忆，返回记忆编号。"""
        doc_id = ltm.write(content, kind="fact", tags=tags)
        return f"已写入记忆#{doc_id}"

    @registry.register
    def memory_search(query: str, top_k: int = 3) -> list:
        """按关键词检索长期记忆，返回最相关的记忆列表。"""
        return ltm.search(query, top_k)