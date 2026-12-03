"""personal-agent：零第三方依赖的个人智能体框架。

参考 smolagents 的 ReAct 式工具调用循环与 PocketFlow 的零依赖极简设计，
独立实现 Plan-Act-Observe-Reflect 主循环、双层记忆、token 预算上下文压缩、
故障重规划与可回放 trace。详见 README.md。
"""

from pa.loop import Agent, AgentConfig, AgentResult
from pa.llm import OpenAICompatClient, ScriptedLLM, LLMResponse
from pa.tools import ToolRegistry, ToolResult
from pa.memory import LongTermMemory, ShortTermMemory, BM25Index
from pa.context import ContextCompressor
from pa.computer import VirtualDesktop

__version__ = "0.1.0"

__all__ = [
    "Agent", "AgentConfig", "AgentResult",
    "OpenAICompatClient", "ScriptedLLM", "LLMResponse",
    "ToolRegistry", "ToolResult",
    "LongTermMemory", "ShortTermMemory", "BM25Index",
    "ContextCompressor", "VirtualDesktop",
]