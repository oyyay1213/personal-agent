"""轻量 token 估算器（零依赖，确定性）。

不引入 tiktoken 等分词库，采用启发式估算：
- CJK 字符（含中文标点/全角符号）按 1 字 ≈ 1 token；
- 其余字符按 4 字符 ≈ 1 token（OpenAI 系模型的经验值）。

估算值用于上下文预算控制，追求"稳定、可复现、偏保守"，
与真实分词器存在少量误差属预期行为，README 中有说明。
"""

import math

# CJK 统一表意文字、中文标点、全角/半角形式
_CJK_RANGES = (
    (0x4E00, 0x9FFF),   # CJK 统一表意文字
    (0x3000, 0x303F),   # CJK 符号和标点
    (0xFF00, 0xFFEF),   # 全角/半角形式
)


def is_cjk(ch: str) -> bool:
    """判断单个字符是否按 CJK 计数。"""
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


def estimate_tokens(text: str) -> int:
    """估算一段文本的 token 数。空串返回 0。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if is_cjk(ch))
    other = len(text) - cjk
    return cjk + (math.ceil(other / 4) if other else 0)


def message_tokens(message: dict) -> int:
    """估算单条消息的 token 数，含 3 token 的角色/结构开销。"""
    content = message.get("content") or ""
    return estimate_tokens(str(content)) + 3


def messages_tokens(messages: list) -> int:
    """估算消息列表的总 token 数。"""
    return sum(message_tokens(m) for m in messages)


def trim_to_tokens(text: str, budget: int) -> str:
    """把文本裁剪到不超过 budget 个 token（二分查找裁剪点，保留前缀）。"""
    if budget <= 0:
        return ""
    if estimate_tokens(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]