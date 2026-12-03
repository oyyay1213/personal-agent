"""工具注册表：自动 Schema、参数校验、超时/重试与故障注入。

设计要点：
- @registry.register 装饰普通函数即可成为工具；
- 调用前做必填/类型校验，校验失败不消耗重试次数；
- 超时与瞬时错误（TransientError）按指数退避重试，永久性错误立即返回；
- 可开启确定性故障注入（指定 rate 与 seed），用于离线评测容错能力；
- 每次调用返回统一的 ToolResult 信封，并累计全局统计。
"""

import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pa.schema import build_tool_schema, first_line


class ToolError(Exception):
    """工具调用错误基类。"""


class TransientError(ToolError):
    """瞬时错误：可重试（网络抖动、故障注入等）。"""


class ValidationError(ToolError):
    """参数校验错误：不可重试。"""


@dataclass
class ToolResult:
    """统一的工具调用结果信封。"""
    ok: bool
    output: Any = None
    error: str | None = None
    attempts: int = 1
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "attempts": self.attempts,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable
    timeout: float = 5.0
    retries: int = 2  # 首次失败后额外重试次数


def _run_with_timeout(func: Callable, kwargs: dict, timeout: float) -> Any:
    """在守护线程中执行函数并限时等待，超时抛 TimeoutError。

    守护线程不会阻塞进程退出；被超时放弃的线程自然结束。
    """
    q: queue.Queue = queue.Queue(maxsize=1)

    def worker():
        try:
            q.put(("ok", func(**kwargs)))
        except BaseException as exc:  # noqa: BLE001 - 需要把任意异常传回主线程
            q.put(("err", exc))

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        kind, value = q.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(f"工具执行超过 {timeout}s") from None
    if kind == "err":
        raise value
    return value


_TYPE_CHECK = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolRegistry:
    """工具注册表。线程内执行 + 统一重试策略 + 可选故障注入。"""

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._fault_rate = 0.0
        self._rng = random.Random(0)
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "ok": 0, "failed": 0, "attempts": 0}

    # ---------- 注册 ----------
    def register(self, func: Callable | None = None, *, name: str | None = None,
                 timeout: float = 5.0, retries: int = 2):
        """装饰器：把函数注册为工具。可带参使用：@registry.register(timeout=3)。"""
        def wrap(f: Callable) -> Callable:
            tool_name = name or f.__name__
            self._tools[tool_name] = Tool(
                name=tool_name,
                description=first_line(f.__doc__) or tool_name,
                parameters=build_tool_schema(f),
                func=f,
                timeout=timeout,
                retries=retries,
            )
            return f
        return wrap(func) if func is not None else wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list:
        return sorted(self._tools)

    def specs(self) -> list:
        """导出 OpenAI Function Calling 风格的工具描述列表。"""
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in sorted(self._tools.values(), key=lambda x: x.name)
        ]

    # ---------- 故障注入 ----------
    def set_fault_injection(self, rate: float, seed: int = 42) -> None:
        """开启确定性故障注入：每次尝试以 rate 概率抛 TransientError。"""
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate 必须在 [0,1]")
        self._fault_rate = rate
        self._rng = random.Random(seed)

    # ---------- 校验 ----------
    def _validate(self, tool: Tool, arguments: dict) -> None:
        props = tool.parameters.get("properties", {})
        required = tool.parameters.get("required", [])
        for key in required:
            if key not in arguments:
                raise ValidationError(f"缺少必填参数: {key}")
        for key, value in arguments.items():
            if key not in props:
                raise ValidationError(f"未知参数: {key}")
            expected = props[key].get("type")
            if expected in _TYPE_CHECK and value is not None:
                py_type = _TYPE_CHECK[expected]
                if expected == "integer" and isinstance(value, bool):
                    raise ValidationError(f"参数 {key} 期望 integer，得到 boolean")
                if not isinstance(value, py_type):
                    raise ValidationError(f"参数 {key} 期望 {expected}，得到 {type(value).__name__}")
            if "enum" in props[key] and value not in props[key]["enum"]:
                raise ValidationError(f"参数 {key} 取值不在枚举内: {value}")

    # ---------- 调用 ----------
    def call(self, name: str, arguments: dict | None = None) -> ToolResult:
        """调用工具，返回统一结果信封。校验失败不重试；瞬时错误/超时重试。"""
        arguments = dict(arguments or {})
        tool = self._tools.get(name)
        t0 = time.perf_counter()
        with self._lock:
            self.stats["calls"] += 1
        if tool is None:
            self._finish(False, 1)
            return ToolResult(ok=False, error=f"未注册的工具: {name}",
                              elapsed_ms=(time.perf_counter() - t0) * 1000)
        try:
            self._validate(tool, arguments)
        except ValidationError as exc:
            self._finish(False, 1)
            return ToolResult(ok=False, error=str(exc),
                              elapsed_ms=(time.perf_counter() - t0) * 1000)

        last_error = "unknown"
        max_attempts = 1 + tool.retries
        attempts_used = 0
        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            try:
                if self._fault_rate > 0 and self._rng.random() < self._fault_rate:
                    raise TransientError("注入的瞬时故障")
                output = _run_with_timeout(tool.func, arguments, tool.timeout)
                self._finish(True, attempt)
                return ToolResult(ok=True, output=output, attempts=attempt,
                                  elapsed_ms=(time.perf_counter() - t0) * 1000)
            except (TransientError, TimeoutError) as exc:
                last_error = str(exc)
                if attempt < max_attempts:
                    time.sleep(0.01 * attempt)  # 轻量退避，评测可快速跑完
            except Exception as exc:  # noqa: BLE001 - 永久性业务错误，不重试
                last_error = f"{type(exc).__name__}: {exc}"
                break
        self._finish(False, attempts_used)
        return ToolResult(ok=False, error=last_error, attempts=attempts_used,
                          elapsed_ms=(time.perf_counter() - t0) * 1000)

    def _finish(self, ok: bool, attempts: int) -> None:
        with self._lock:
            self.stats["attempts"] += attempts
            self.stats["ok" if ok else "failed"] += 1

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = {"calls": 0, "ok": 0, "failed": 0, "attempts": 0}