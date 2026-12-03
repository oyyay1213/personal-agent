"""Agent 主循环：Plan-Act-Observe-Reflect（含失败重规划与上下文压缩）。

一轮典型流程：
1. Plan：LLM 把任务拆成步骤（解析失败退化为单步）；
2. Act：细粒度步骤直接执行；粗粒度步骤由 LLM 在工具列表中选择动作；
3. Observe：统一 ToolResult 信封写入对话与 trace；
4. Reflect：规则反思判定成败；失败触发重规划（重试/跳过），成功推进；
5. 每次 LLM 调用前按 token 预算压缩上下文；全程 jsonl trace 可回放。

终止条件：final_answer 工具 / LLM 给出 answer / 步骤耗尽后 final 总结 /
达到 max_steps 上限（标记未完成）。
"""

import json
from dataclasses import dataclass, field

from pa.context import ContextCompressor
from pa.llm import BaseLLM
from pa.memory import LongTermMemory, ShortTermMemory
from pa.planner import Planner, parse_json_block
from pa.tools import ToolRegistry
from pa.trace import TraceWriter

DEFAULT_SYSTEM_PROMPT = (
    "你是一个个人智能体，按 Plan-Act-Observe-Reflect 循环完成任务。"
    "可用工具以注册表为准；调用工具时只输出 JSON："
    '{"tool":"工具名","arguments":{...}}；得出最终结论时输出 {"answer":"..."}。'
    "重要事实应写入长期记忆，回答需基于工具观察结果，不得编造。"
)


@dataclass
class AgentConfig:
    max_steps: int = 12
    max_replans: int = 2
    budget_tokens: int = 1200
    keep_recent: int = 6
    short_term_size: int = 20
    auto_memory: bool = True
    trace_path: str | None = None
    planner_mode: str = "rule"  # 重规划模式：rule | llm
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass
class AgentResult:
    answer: str
    success: bool
    steps_executed: int
    replans: int
    tool_stats: dict = field(default_factory=dict)
    compression: dict | None = None
    trace_path: str | None = None


class Agent:
    def __init__(self, llm: BaseLLM, registry: ToolRegistry,
                 ltm: LongTermMemory | None = None, config: AgentConfig | None = None):
        self.llm = llm
        self.registry = registry
        self.ltm = ltm
        self.config = config or AgentConfig()
        self.compressor = ContextCompressor(self.config.budget_tokens, self.config.keep_recent)
        self.planner = Planner(llm, mode=self.config.planner_mode)
        self.stm = ShortTermMemory(self.config.short_term_size)

    # ---------- 内部 ----------
    def _compressed(self, messages: list, trace: TraceWriter | None, step: int) -> list:
        compressed, stats = self.compressor.compress(messages)
        if stats.compressed:
            self._last_compression = stats.to_dict()
            if trace:
                trace.record(step, "compress", **stats.to_dict())
        return compressed

    def _observe(self, messages: list, tool_name: str, result_dict: dict) -> None:
        content = f"[{tool_name}] {json.dumps(result_dict, ensure_ascii=False)}"
        messages.append({"role": "tool", "content": content})
        self.stm.append({"role": "tool", "content": content})

    # ---------- 主循环 ----------
    def run(self, task: str) -> AgentResult:
        cfg = self.config
        trace = TraceWriter(cfg.trace_path) if cfg.trace_path else None
        self.registry.reset_stats()
        self._last_compression = None
        messages = [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": task},
        ]
        self.stm.append({"role": "user", "content": task})

        steps = self.planner.make_plan(task, cfg.system_prompt)
        if trace:
            trace.record(0, "plan", steps=[s.to_dict() for s in steps])

        idx = 0
        executed = 0
        replans = 0
        answer: str | None = None
        exhausted = False

        while idx < len(steps) and executed < cfg.max_steps:
            step = steps[idx]
            # ---- Act：确定动作 ----
            if step.tool:
                tool_name, args = step.tool, dict(step.arguments)
            else:
                ctx = self._compressed(messages, trace, idx)
                prompt = ctx + [{"role": "user", "content": (
                    f"当前步骤：{step.goal}。请选择工具并给出参数，只输出 JSON。"
                )}]
                resp = self.llm.chat(prompt, tools=self.registry.specs(), phase="act")
                obj = parse_json_block(resp.content)
                if "answer" in obj:
                    answer = str(obj["answer"])
                    break
                tool_name = obj.get("tool")
                args = obj.get("arguments") or {}
                if not tool_name:
                    answer = resp.content
                    break
            if trace:
                trace.record(idx, "act", tool=tool_name, arguments=args)

            # ---- Observe ----
            result = self.registry.call(tool_name, args)
            executed += 1
            self._observe(messages, tool_name, result.to_dict())
            if trace:
                trace.record(idx, "observe", **result.to_dict())

            # ---- Reflect（规则反思）----
            verdict = "ok" if result.ok else "failed"
            if trace:
                trace.record(idx, "reflect", verdict=verdict, goal=step.goal)

            if tool_name == "final_answer" and result.ok:
                answer = str(result.output)
                break

            if not result.ok:
                action = "retry" if replans < cfg.max_replans else "skip"
                steps, _ = self.planner.replan(
                    task, steps, idx, result.error or "", replans, cfg.max_replans, cfg.system_prompt)
                replans += 1
                if trace:
                    trace.record(idx, "replan", replan_count=replans, action=action,
                                 remaining=[s.to_dict() for s in steps[idx:]])
                continue  # retry：idx 不变；skip：失败步已被移除，idx 指向下一步
            idx += 1

        # ---- 收尾 ----
        success = True
        if answer is None:
            if executed >= cfg.max_steps:
                answer = "（达到步骤上限，任务未完成）"
                success = False
                exhausted = True
            else:
                ctx = self._compressed(messages, trace, idx)
                resp = self.llm.chat(
                    ctx + [{"role": "user", "content": "所有步骤已执行，请基于观察给出最终回答，只输出 JSON：{\"answer\":\"...\"}"}],
                    phase="final")
                obj = parse_json_block(resp.content)
                answer = str(obj.get("answer") or obj.get("content") or resp.content)

        if self.ltm is not None and cfg.auto_memory and success and not exhausted:
            self.ltm.write(f"任务「{task}」的结论：{answer}", kind="task")

        if trace:
            trace.record(idx, "final", success=success, answer=answer,
                         steps_executed=executed, replans=replans)
            trace.close()

        return AgentResult(
            answer=answer, success=success, steps_executed=executed, replans=replans,
            tool_stats=dict(self.registry.stats),
            compression=self._last_compression,
            trace_path=str(trace.path) if trace else None,
        )