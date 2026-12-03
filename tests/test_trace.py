"""trace 写入与回放测试。"""
import json

from pa.trace import TraceWriter, load_trace, replay


def test_write_and_load(tmp_path):
    path = tmp_path / "t.jsonl"
    with TraceWriter(path) as tw:
        tw.record(0, "plan", steps=[{"goal": "a"}])
        tw.record(0, "act", tool="calculator", arguments={"expression": "1+1"})
    events = load_trace(path)
    assert len(events) == 2
    assert events[0]["phase"] == "plan"
    assert events[0]["run_id"] == events[1]["run_id"]


def test_replay_summary(tmp_path):
    path = tmp_path / "t.jsonl"
    with TraceWriter(path) as tw:
        tw.record(0, "observe", ok=False, attempts=3, error="注入的瞬时故障")
        tw.record(0, "replan", replan_count=1, action="retry")
        tw.record(1, "final", success=True, answer="完成")
    lines = replay(path)
    assert any("observe" in line and "ok=False" in line for line in lines)
    assert any("replan" in line and "retry" in line for line in lines)
    assert any("final" in line and "success=True" in line for line in lines)


def test_corrupt_line_tolerated(tmp_path):
    path = tmp_path / "t.jsonl"
    with TraceWriter(path) as tw:
        tw.record(0, "plan", steps=[])
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("{坏行\n")
    events = load_trace(path)
    assert len(events) == 1