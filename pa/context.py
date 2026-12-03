"""token 预算驱动的上下文压缩。

策略（确定性、可离线复现）：
1. 总 token 未超预算：原样返回；
2. 超预算：保留 system 消息与最近 keep_recent 条消息原文，
   其余历史做抽取式摘要（可选接 LLM 摘要器），压缩为单条摘要消息；
3. 摘要按剩余预算裁剪；若最近消息本身已超预算，从最旧一侧继续丢弃，
   至少保留最后一条消息，保证结果不超预算。

抽取式摘要打分：含数字/结论 markers 的句子、工具输出优先，
保留原文顺序，避免时间线错乱。
"""

import re
from dataclasses import dataclass

from pa.tokenizer import estimate_tokens, messages_tokens, trim_to_tokens

_MARKERS = ("结论", "结果", "答案", "决定", "完成", "失败", "成功", "已保存", "改为", "截止", "总计")
_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])")


@dataclass
class CompressionStats:
    before_messages: int
    after_messages: int
    before_tokens: int
    after_tokens: int
    compressed: bool

    @property
    def reduction_pct(self) -> float:
        if self.before_tokens == 0:
            return 0.0
        return round((1 - self.after_tokens / self.before_tokens) * 100, 1)

    def to_dict(self) -> dict:
        return {
            "before_messages": self.before_messages,
            "after_messages": self.after_messages,
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "reduction_pct": self.reduction_pct,
            "compressed": self.compressed,
        }


def _sentence_score(sentence: str, role: str) -> float:
    score = 0.0
    score += sum(1 for ch in sentence if ch.isdigit()) * 0.5
    score += sum(2.0 for m in _MARKERS if m in sentence)
    if role == "tool":
        score += 1.0
    if role == "user":
        score += 0.5
    return score


class ContextCompressor:
    """按 token 预算压缩消息历史。"""

    def __init__(self, budget_tokens: int = 1000, keep_recent: int = 6,
                 summarizer=None, max_summary_sentences: int = 8):
        self.budget_tokens = budget_tokens
        self.keep_recent = keep_recent
        self.summarizer = summarizer  # 可选：callable(messages)->str，接真实 LLM
        self.max_summary_sentences = max_summary_sentences

    def _extractive_summary(self, messages: list) -> str:
        scored: list = []
        for idx, msg in enumerate(messages):
            content = str(msg.get("content") or "")
            for sent in _SENT_SPLIT.split(content):
                sent = sent.strip()
                if not sent:
                    continue
                scored.append((_sentence_score(sent, msg.get("role", "")), idx, sent))
        # 取得分最高的若干句，再按原文顺序拼回
        top = sorted(scored, key=lambda x: (-x[0], x[1]))[: self.max_summary_sentences]
        top.sort(key=lambda x: x[1])
        seen = set()
        parts = []
        for _, _, sent in top:
            if sent not in seen:
                seen.add(sent)
                parts.append(sent)
        return " ".join(parts)

    def compress(self, messages: list) -> tuple:
        """返回 (压缩后消息列表, CompressionStats)。"""
        before_tokens = messages_tokens(messages)
        stats = CompressionStats(len(messages), len(messages), before_tokens, before_tokens, False)
        if before_tokens <= self.budget_tokens:
            return list(messages), stats

        system = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        keep = min(self.keep_recent, len(rest))
        recent = rest[len(rest) - keep:] if keep else []
        old = rest[: len(rest) - keep] if keep else list(rest)

        summary_text = self.summarizer(old) if self.summarizer else self._extractive_summary(old)
        summary_text = (summary_text or "").strip() or "（无有效历史内容）"

        fixed_tokens = messages_tokens(system) + messages_tokens(recent)
        # 摘要消息自身还有 3 token 结构开销与 "[历史摘要] " 前缀
        prefix = "[历史摘要] "
        avail = self.budget_tokens - fixed_tokens - estimate_tokens(prefix) - 3
        summary_text = trim_to_tokens(summary_text, max(0, avail))
        summary_msg = {"role": "system", "content": prefix + summary_text}

        # 没有可摘要的历史时不引入摘要消息
        head = system + ([summary_msg] if old else [])
        compressed = head + recent
        # 最近消息本身超预算时，从最旧一侧丢弃（至少保留最后一条）
        while messages_tokens(compressed) > self.budget_tokens and len(recent) > 1:
            recent = recent[1:]
            compressed = head + recent
        # 最后一条仍超预算：裁剪其内容，保证硬预算
        if messages_tokens(compressed) > self.budget_tokens and recent:
            last = dict(recent[-1])
            overhead = messages_tokens(head) + 3
            last["content"] = trim_to_tokens(str(last.get("content") or ""),
                                             max(0, self.budget_tokens - overhead))
            recent = recent[:-1] + [last]
            compressed = head + recent
        after_tokens = messages_tokens(compressed)
        stats = CompressionStats(len(messages), len(compressed), before_tokens, after_tokens, True)
        return compressed, stats