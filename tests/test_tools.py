"""工具注册表测试：Schema、校验、重试、超时、故障注入。"""
import time

from pa.tools import ToolRegistry, TransientError


def make_registry():
    reg = ToolRegistry()

    @reg.register
    def add(a: int, b: int = 1) -> int:
        """加法。"""
        return a + b

    return reg


def test_register_and_specs():
    reg = make_registry()
    assert "add" in reg.names()
    spec = reg.specs()[0]["function"]
    assert spec["name"] == "add"
    assert spec["description"] == "加法。"
    assert spec["parameters"]["required"] == ["a"]


def test_call_success():
    reg = make_registry()
    result = reg.call("add", {"a": 2, "b": 3})
    assert result.ok and result.output == 5 and result.attempts == 1
    assert reg.stats == {"calls": 1, "ok": 1, "failed": 0, "attempts": 1}


def test_missing_required_arg():
    reg = make_registry()
    result = reg.call("add", {})
    assert not result.ok and "缺少必填参数" in result.error
    assert result.attempts == 1  # 校验失败不重试


def test_wrong_type_and_unknown_arg():
    reg = make_registry()
    assert not reg.call("add", {"a": "x"}).ok
    assert not reg.call("add", {"a": 1, "c": 2}).ok
    assert not reg.call("add", {"a": True}).ok  # bool 不算 integer


def test_unknown_tool():
    reg = make_registry()
    result = reg.call("nope", {})
    assert not result.ok and "未注册" in result.error


def test_transient_retry_then_success():
    reg = ToolRegistry()
    calls = {"n": 0}

    @reg.register(retries=2)
    def flaky() -> str:
        """前两次失败。"""
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("抖动")
        return "ok"

    result = reg.call("flaky", {})
    assert result.ok and result.attempts == 3


def test_permanent_error_no_retry():
    reg = ToolRegistry()

    @reg.register(retries=3)
    def broken() -> None:
        """永久错误。"""
        raise ValueError("业务错误")

    result = reg.call("broken", {})
    assert not result.ok and result.attempts == 1
    assert "ValueError" in result.error


def test_timeout():
    reg = ToolRegistry()

    @reg.register(timeout=0.05, retries=0)
    def slow() -> str:
        """慢工具。"""
        time.sleep(0.3)
        return "late"

    result = reg.call("slow", {})
    assert not result.ok and "超过" in result.error


def test_fault_injection_deterministic():
    def pattern(seed):
        reg = make_registry()
        reg.set_fault_injection(0.5, seed)
        return [reg.call("add", {"a": i}).ok for i in range(12)]

    assert pattern(7) == pattern(7)
    assert any(not ok for ok in pattern(7))  # 确有故障发生


def test_fault_rate_validation():
    reg = make_registry()
    try:
        reg.set_fault_injection(1.5)
        assert False, "应拒绝非法 rate"
    except ValueError:
        pass