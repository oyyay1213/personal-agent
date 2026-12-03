"""内置工具测试：安全计算器与文件沙箱。"""
from pa.builtin import register_builtin_tools, safe_eval
from pa.tools import ToolRegistry


def test_safe_eval_arithmetic():
    assert safe_eval("(128+72)*3/4") == 150
    assert safe_eval("2**10") == 1024
    assert safe_eval("-5+3") == -2
    assert safe_eval("7//2") == 3
    assert safe_eval("7%3") == 1


def test_safe_eval_rejects_code():
    for expr in ("__import__('os').system('dir')", "open('x')", "a+b", "[1,2]"):
        try:
            safe_eval(expr)
            assert False, f"应拒绝: {expr}"
        except (ValueError, SyntaxError):
            pass


def test_file_roundtrip(tmp_path):
    reg = ToolRegistry()
    register_builtin_tools(reg, tmp_path)
    assert reg.call("write_file", {"path": "a/b.txt", "content": "你好"}).ok
    result = reg.call("read_file", {"path": "a/b.txt"})
    assert result.ok and result.output == "你好"
    files = reg.call("list_files", {}).output
    assert files == ["a/b.txt"]


def test_file_sandbox_escape_blocked(tmp_path):
    reg = ToolRegistry()
    register_builtin_tools(reg, tmp_path)
    result = reg.call("write_file", {"path": "../escape.txt", "content": "x"})
    assert not result.ok and "沙箱" in result.error


def test_final_answer_tool(tmp_path):
    reg = ToolRegistry()
    register_builtin_tools(reg, tmp_path)
    result = reg.call("final_answer", {"answer": "结论"})
    assert result.ok and result.output == "结论"