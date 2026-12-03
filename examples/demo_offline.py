"""离线演示：多步任务（计算→写记忆→检索→回答）走完整主循环。

运行：python examples/demo_offline.py
或在项目根目录 python run_agent.py --offline
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pa.builtin import register_builtin_tools
from pa.computer import ComputerUse
from pa.llm import ScriptedLLM
from pa.loop import Agent, AgentConfig
from pa.memory import LongTermMemory, register_memory_tools
from pa.tools import ToolRegistry
from pa.trace import replay

DEMO_TASK = "计算 (128+72)*3/4，把结果写入记忆，再检索确认，最后给出答案"


def demo_llm() -> ScriptedLLM:
    """演示任务的确定性决策脚本。"""
    return ScriptedLLM(
        plan=[{"steps": [
            {"goal": "计算表达式", "tool": "calculator", "arguments": {"expression": "(128+72)*3/4"}},
            {"goal": "写入记忆", "tool": "memory_write",
             "arguments": {"content": "(128+72)*3/4 的计算结果是 150", "tags": "计算"}},
            {"goal": "检索确认", "tool": "memory_search", "arguments": {"query": "计算结果 150"}},
            {"goal": "给出答案", "tool": "final_answer", "arguments": {"answer": "150"}},
        ]}],
        final=[{"answer": "150"}],
    )


def main():
    with tempfile.TemporaryDirectory() as tmp:
        registry = ToolRegistry()
        ltm = LongTermMemory()
        register_builtin_tools(registry, tmp)
        register_memory_tools(registry, ltm)
        ComputerUse().register(registry)
        trace_path = str(Path(tmp) / "demo_trace.jsonl")
        agent = Agent(demo_llm(), registry, ltm=ltm,
                      config=AgentConfig(trace_path=trace_path))
        result = agent.run(DEMO_TASK)
        print(f"任务：{DEMO_TASK}")
        print(f"回答：{result.answer}｜成功：{result.success}｜重规划：{result.replans}")
        print(f"工具统计：{result.tool_stats}")
        print("\ntrace 回放：")
        for line in replay(trace_path):
            print("  " + line)


if __name__ == "__main__":
    main()