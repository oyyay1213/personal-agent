"""任务规划器：LLM 生成计划 + 失败重规划（规则/LLM 双模式）。

计划为步骤列表，每步 {"goal", "tool"(可选), "arguments"(可选)}：
- 带 tool 的步骤直接执行（细粒度计划）；
- 不带 tool 的步骤进入 Act 阶段由 LLM 选择工具（粗粒度计划）。

重规划：
- rule 模式（离线默认）：失败步骤重新入队（最多 max_replans 次），仍失败则跳过；
- llm 模式：把失败观察交给 LLM 重写剩余计划。
"""

import json
import re
from dataclasses import dataclass, field


@dataclass
class Step:
    goal: str
    tool: str | None = None
    arguments: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"goal": self.goal, "tool": self.tool, "arguments": self.arguments}


def parse_json_block(text: str) -> dict:
    """从模型输出中提取 JSON 对象，容忍 ```json 代码围栏与前后缀文本。"""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                obj = json.loads(text[start:end + 1])
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def parse_steps(obj: dict) -> list:
    """把 {"steps":[...]} 解析为 Step 列表，非法条目丢弃。"""
    steps = []
    for item in obj.get("steps") or []:
        if not isinstance(item, dict) or not item.get("goal"):
            continue
        args = item.get("arguments") or {}
        steps.append(Step(goal=str(item["goal"]),
                          tool=item.get("tool"),
                          arguments=args if isinstance(args, dict) else {}))
    return steps


class Planner:
    def __init__(self, llm=None, mode: str = "rule"):
        self.llm = llm
        self.mode = mode  # rule | llm

    def make_plan(self, task: str, system_prompt: str) -> list:
        """生成初始计划。LLM 缺失/解析失败时退化为单步计划。"""
        if self.llm is None:
            return [Step(goal=task)]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": (
                f"任务：{task}\n请把任务拆成可执行步骤，只输出 JSON："
                '{"steps":[{"goal":"...","tool":"可选工具名","arguments":{}}]}'
            )},
        ]
        resp = self.llm.chat(messages, phase="plan")
        steps = parse_steps(parse_json_block(resp.content))
        return steps or [Step(goal=task)]

    def replan(self, task: str, steps: list, failed_idx: int, observation: str,
               replan_count: int, max_replans: int, system_prompt: str) -> tuple:
        """失败重规划。返回 (新步骤列表, 是否重排)。

        rule 模式：失败步骤重新入队一次；超过上限则跳过该步。
        llm 模式：LLM 重写剩余步骤；解析失败回退 rule 行为。
        """
        remaining = steps[failed_idx:]
        if self.mode == "llm" and self.llm is not None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": (
                    f"任务：{task}\n步骤「{steps[failed_idx].goal}」执行失败，观察：{observation}\n"
                    '请重写剩余计划，只输出 JSON：{"steps":[...]}'
                )},
            ]
            resp = self.llm.chat(messages, phase="replan")
            new_steps = parse_steps(parse_json_block(resp.content))
            if new_steps:
                return steps[:failed_idx] + new_steps, True
        if replan_count < max_replans:
            return steps[:failed_idx] + remaining, True  # 失败步骤重新入队
        return steps[:failed_idx] + remaining[1:], True  # 超限跳过