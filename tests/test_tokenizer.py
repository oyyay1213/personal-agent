"""token 估算器测试。"""
from pa.tokenizer import estimate_tokens, message_tokens, messages_tokens, trim_to_tokens


def test_empty_text():
    assert estimate_tokens("") == 0


def test_ascii_four_chars_per_token():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_cjk_one_char_per_token():
    assert estimate_tokens("中文") == 2
    assert estimate_tokens("你好，世界") == 5  # 含全角逗号


def test_mixed_text():
    text = "中文abcd"
    assert estimate_tokens(text) == 3  # 2 CJK + ceil(4/4)


def test_message_overhead():
    assert message_tokens({"role": "user", "content": "中文"}) == 5


def test_messages_tokens_sum():
    msgs = [{"role": "user", "content": "中文"}, {"role": "assistant", "content": "abcd"}]
    assert messages_tokens(msgs) == 5 + 4


def test_trim_to_tokens():
    text = "中" * 100
    trimmed = trim_to_tokens(text, 10)
    assert estimate_tokens(trimmed) <= 10
    assert len(trimmed) == 10
    assert trim_to_tokens(text, 0) == ""
    assert trim_to_tokens("短", 100) == "短"