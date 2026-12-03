"""personal-agent 命令行入口。

用法：
  # 离线演示（确定性 LLM 替身，无需 API Key）
  python run_agent.py --offline

  # 接入真实 OpenAI 兼容 API
  set OPENAI_API_KEY=sk-...
  set OPENAI_BASE_URL=https://api.siliconflow.cn/v1
  set LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
  python run_agent.py --task "算一下 (128+72)*3/4，把结果记下来" --trace runs/demo.jsonl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pa.builtin import register_builtin_tools
from pa.config import load_config, to_agent_config
from pa.llm import OpenAICompatClient
from pa.loop import Agent
from pa.memory import LongTermMemory, register_memory_tools
from pa.tools import ToolRegistry
from pa.trace import replay


def build_agent(args, cfg):
    workspace = Path(args.workspace)
    registry = ToolRegistry()
    ltm = LongTermMemory(str(workspace / "memory.sqlite3"))
    register_builtin_tools(registry, workspace)
    register_memory_tools(registry, ltm)
    if args.offline:
        from examples.demo_offline import demo_llm
        llm = demo_llm()
    else:
        llm = OpenAICompatClient(base_url=cfg["llm"]["base_url"], model=cfg["llm"]["model"],
                                 timeout=cfg["llm"]["timeout"], max_retries=cfg["llm"]["max_retries"])
    config = to_agent_config(cfg, trace_path=args.trace)
    return Agent(llm, registry, ltm=ltm, config=config)


def main():
    parser = argparse.ArgumentParser(description="personal-agent：零依赖个人智能体框架")
    parser.add_argument("--task", default="计算 (128+72)*3/4，把结果写入记忆，再检索确认", help="任务描述")
    parser.add_argument("--offline", action="store_true", help="离线演示模式（确定性替身）")
    parser.add_argument("--config", default=str(Path(__file__).parent / "config.json"))
    parser.add_argument("--trace", default=None, help="trace 输出路径（jsonl）")
    parser.add_argument("--workspace", default=str(Path(__file__).parent / "workspace"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = build_agent(args, cfg)
    result = agent.run(args.task)

    print(f"回答：{result.answer}")
    print(f"成功：{result.success}｜执行步骤：{result.steps_executed}｜重规划：{result.replans}")
    print(f"工具统计：{result.tool_stats}")
    if result.compression:
        print(f"上下文压缩：{result.compression}")
    if result.trace_path:
        print(f"\ntrace 回放（{result.trace_path}）：")
        for line in replay(result.trace_path):
            print("  " + line)


if __name__ == "__main__":
    main()