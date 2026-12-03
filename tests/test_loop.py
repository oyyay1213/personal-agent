"""Agent 主循环测试。"""
import json

from pa.builtin import register_builtin_tools
from pa.llm import ScriptedLLM
from pa.loop import Agent, AgentConfig
from pa.memory import LongTermMemory
from pa.tools import ToolRegistry
from pa.trace import load_trace


def build(tmp_path, llm, config=None, ltm=None):
    reg = ToolRegistry()
    register_builtin_tools(reg, tmp_path)
    return Agent(llm, reg, ltm=ltm, config=config or AgentConfig())


def test_simple_run_success(tmp_path):
    llm = ScriptedLLM(plan=[{"steps": [
        {"goal": "计算", "tool": "calculator", "arguments": {"expression": "2+2"}},
        {"goal": "回答", "tool": "final_answer", "arguments": {"answer": "4"}},
    ]}])
    result = build(tmp_path, llm).run("算2+2")
    assert result.success and result.answer == "4"
    assert result.steps_executed == 2 and result.replans == 0
    assert result.tool_stats["ok"] == 2


def test_failure_triggers_replan(tmp_path):
    llm = ScriptedLLM(plan=[{"steps": [
        {"goal": "除零", "tool": "calculator", "arguments": {"expression": "1/0"}},
        {"goal": "回答", "tool": "final_answer", "arguments": {"answer": "已恢复"}},
    ]}])
    result = build(tmp_path, llm).run("除零后恢复")
    assert result.success and result.answer == "已恢复"
    assert result.replans >= 1


def test_max_steps_guard(tmp_path):
    llm = ScriptedLLM(plan=[{"steps": [
        {"goal": "一", "tool": "calculator", "arguments": {"expression": "1+1"}},
        {"goal": "二", "tool": "calculator", "arguments": {"expression": "2+2"}},
    ]}])
    result = build(tmp_path, llm, AgentConfig(max_steps=1)).run("两步任务")
    assert not result.success and "上限" in result.answer


def test_coarse_step_uses_act_phase(tmp_path):
    llm = ScriptedLLM(
        plan=[{"steps": [{"goal": "算2+2"}]}],
        act=[{"tool": "calculator", "arguments": {"expression": "2+2"}}],
        final=[{"answer": "4"}],
    )
    result = build(tmp_path, llm).run("粗粒度计划")
    assert result.success and result.answer == "4"
    assert "act" in llm.calls and "final" in llm.calls


def test_trace_written(tmp_path):
    trace = str(tmp_path / "t.jsonl")
    llm = ScriptedLLM(plan=[{"steps": [
        {"goal": "回答", "tool": "final_answer", "arguments": {"answer": "ok"}}]}])
    result = build(tmp_path, llm, AgentConfig(trace_path=trace)).run("任务")
    assert result.trace_path == trace
    events = load_trace(trace)
    phases = {e["phase"] for e in events}
    assert {"plan", "act", "observe", "reflect", "final"} <= phases


def test_auto_memory_writes_conclusion(tmp_path):
    ltm = LongTermMemory()
    llm = ScriptedLLM(plan=[{"steps": [
        {"goal": "回答", "tool": "final_answer", "arguments": {"answer": "结论是42"}}]}])
    build(tmp_path, llm, ltm=ltm).run("重要任务")
    hits = ltm.search("重要任务 结论")
    assert hits and "42" in hits[0]["content"]


def test_compression_triggered_in_loop(tmp_path):
    (tmp_path / "big.txt").write_text("内容" * 400, encoding="utf-8")
    llm = ScriptedLLM(
        plan=[{"steps": [{"goal": "读文件", "tool": "read_file",
                          "arguments": {"path": "big.txt"}},
                         {"goal": "汇总"}]}],
        final=[{"answer": "读完"}],
    )
    result = build(tmp_path, llm, AgentConfig(budget_tokens=200)).run("读大文件")
    assert result.compression and result.compression["compressed"]
    assert result.compression["after_tokens"] <= 200