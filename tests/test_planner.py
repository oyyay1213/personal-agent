"""规划器测试：JSON 解析、计划生成、失败重规划。"""
from pa.planner import Planner, Step, parse_json_block, parse_steps


def test_parse_json_with_fence():
    obj = parse_json_block('```json\n{"steps": [{"goal": "a"}]}\n```')
    assert obj["steps"][0]["goal"] == "a"


def test_parse_json_with_noise():
    obj = parse_json_block('好的，计划如下：{"steps": []} 请查收')
    assert obj == {"steps": []}
    assert parse_json_block("完全不是json") == {}


def test_parse_steps_skips_invalid():
    steps = parse_steps({"steps": [{"goal": "a"}, {"no_goal": 1}, "bad",
                                   {"goal": "b", "tool": "t", "arguments": {"x": 1}}]})
    assert len(steps) == 2
    assert steps[1].tool == "t" and steps[1].arguments == {"x": 1}


def test_make_plan_fallback_without_llm():
    planner = Planner(llm=None)
    steps = planner.make_plan("任务X", "system")
    assert steps == [Step(goal="任务X")]


def test_replan_rule_retry_then_skip():
    planner = Planner(mode="rule")
    steps = [Step(goal="失败步"), Step(goal="后续步")]
    # 未超限：失败步重新入队
    new_steps, changed = planner.replan("t", steps, 0, "err", 0, 2, "sys")
    assert changed and new_steps[0].goal == "失败步" and len(new_steps) == 2
    # 超限：跳过失败步
    new_steps, _ = planner.replan("t", steps, 0, "err", 2, 2, "sys")
    assert [s.goal for s in new_steps] == ["后续步"]