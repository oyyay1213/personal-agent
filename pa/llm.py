"""LLM 接入层：OpenAI 兼容客户端（标准库 urllib）+ 离线确定性替身。

- OpenAICompatClient：对接任意 OpenAI 兼容 /chat/completions 服务
  （SiliconFlow/DashScope/Ollama/OpenAI 等），支持 Function Calling；
- ScriptedLLM：按 phase（plan/act/replan/final）回放预设决策队列，
  用于离线测试与评测，确定性、无需 API Key。

注意：离线替身只验证框架机制（编排/记忆/压缩/容错），不代表模型能力；
接入真实 API 后可用同一套评测脚本复测。
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list = field(default_factory=list)  # [{"name":..., "arguments":{...}}]


class BaseLLM:
    def chat(self, messages: list, tools: list | None = None, phase: str = "act") -> LLMResponse:
        raise NotImplementedError


class OpenAICompatClient(BaseLLM):
    """OpenAI 兼容 Chat Completions 客户端，仅用标准库。"""

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float = 30.0, max_retries: int = 2):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.max_retries = max_retries

    def build_request(self, messages: list, tools: list | None) -> urllib.request.Request:
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0.2}
        if tools:
            payload["tools"] = tools
        data = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            self.base_url + "/chat/completions",
            data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )

    def chat(self, messages: list, tools: list | None = None, phase: str = "act") -> LLMResponse:
        req = self.build_request(messages, tools)
        last_error: Exception | None = None
        for attempt in range(1 + self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return self._parse(body)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"LLM 请求失败: {last_error}") from last_error

    @staticmethod
    def _parse(body: dict) -> LLMResponse:
        message = body["choices"][0]["message"]
        tool_calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"name": fn.get("name", ""), "arguments": args})
        return LLMResponse(content=message.get("content") or "", tool_calls=tool_calls)


class ScriptedLLM(BaseLLM):
    """离线确定性替身：按 phase 回放决策队列。

    每个 phase 一个队列，元素为 dict：
    - plan/replan: {"steps": [{"goal":..., "tool":..., "arguments":{...}}]}
    - act: {"tool":..., "arguments":{...}} 或 {"answer":...}
    - final: {"answer":...} 或 {"content":...}
    队列耗尽时返回安全兜底，保证主循环可终止。
    """

    def __init__(self, plan: list | None = None, act: list | None = None,
                 replan: list | None = None, final: list | None = None):
        self._queues = {
            "plan": list(plan or []),
            "act": list(act or []),
            "replan": list(replan or []),
            "final": list(final or []),
        }
        self.calls: list = []  # 记录每次调用的 phase，便于测试断言

    def chat(self, messages: list, tools: list | None = None, phase: str = "act") -> LLMResponse:
        self.calls.append(phase)
        queue = self._queues.get(phase, [])
        if queue:
            item = queue.pop(0)
            return LLMResponse(content=json.dumps(item, ensure_ascii=False))
        # 兜底：plan 给单步计划；act/final 直接收尾
        if phase in ("plan", "replan"):
            fallback = {"steps": []}
        else:
            fallback = {"answer": "（脚本耗尽，提前结束）"}
        return LLMResponse(content=json.dumps(fallback, ensure_ascii=False))