"""上下文压缩测试。"""
from pa.context import ContextCompressor
from pa.tokenizer import messages_tokens


def long_messages(n=40):
    msgs = [{"role": "system", "content": "你是助理。"}]
    for i in range(n):
        msgs.append({"role": "user" if i % 2 else "assistant",
                     "content": f"第{i}轮讨论：学习计划与进度安排，结论是今晚9点前完成练习{i}。"})
    return msgs


def test_noop_under_budget():
    msgs = [{"role": "user", "content": "短消息"}]
    comp = ContextCompressor(budget_tokens=100)
    out, stats = comp.compress(msgs)
    assert out == msgs and not stats.compressed
    assert stats.reduction_pct == 0.0


def test_compress_within_budget():
    msgs = long_messages(60)
    comp = ContextCompressor(budget_tokens=300, keep_recent=4)
    out, stats = comp.compress(msgs)
    assert stats.compressed
    assert messages_tokens(out) <= 300
    assert stats.after_tokens < stats.before_tokens
    assert stats.reduction_pct > 0


def test_recent_messages_kept_verbatim():
    msgs = long_messages(60)
    comp = ContextCompressor(budget_tokens=300, keep_recent=4)
    out, _ = comp.compress(msgs)
    assert out[-4:] == msgs[-4:]


def test_summary_contains_key_facts():
    msgs = [{"role": "system", "content": "你是助理。"}]
    for i in range(30):
        msgs.append({"role": "user", "content": f"闲聊内容第{i}条，没有重点。"})
    msgs.append({"role": "tool", "content": "关键结论：开题截止日期为12月20日，务必记住。"})
    for i in range(6):
        msgs.append({"role": "user", "content": f"最近消息{i}"})
    comp = ContextCompressor(budget_tokens=200, keep_recent=6)
    out, stats = comp.compress(msgs)
    assert stats.compressed
    summary = next(m["content"] for m in out if m["content"].startswith("[历史摘要]"))
    assert "12月20日" in summary


def test_recent_alone_over_budget():
    msgs = [{"role": "user", "content": "长" * 300} for _ in range(10)]
    comp = ContextCompressor(budget_tokens=100, keep_recent=6)
    out, stats = comp.compress(msgs)
    assert messages_tokens(out) <= 100
    # 至少保留最后一条（内容按硬预算裁剪为前缀）
    assert out[-1]["role"] == "user"
    assert msgs[-1]["content"].startswith(out[-1]["content"])