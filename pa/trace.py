"""jsonl  trace：每轮 Plan/Act/Observe/Reflect/Replan/Compress 全记录，可回放。

每行一个 JSON 事件：{ts, run_id, step, phase, ...payload}。
replay() 按行读回并生成人类可读摘要，用于定位"哪一步、哪个阶段、为什么失败"。
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class TraceWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex[:8]
        self._fh = open(self.path, "a", encoding="utf-8")

    def record(self, step: int, phase: str, **payload) -> None:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "step": step,
            "phase": phase,
            **payload,
        }
        self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_trace(path: str | Path) -> list:
    """读回全部事件。坏行跳过并计数于返回事件之外（容错回放）。"""
    events = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def replay(path: str | Path) -> list:
    """回放 trace，返回可读摘要行列表。"""
    lines = []
    for ev in load_trace(path):
        step, phase = ev.get("step"), ev.get("phase")
        if phase == "plan":
            detail = f"{len(ev.get('steps', []))} 个步骤"
        elif phase == "act":
            detail = f"tool={ev.get('tool')} args={json.dumps(ev.get('arguments', {}), ensure_ascii=False)}"
        elif phase == "observe":
            detail = f"ok={ev.get('ok')} attempts={ev.get('attempts')} error={ev.get('error')}"
        elif phase == "reflect":
            detail = f"verdict={ev.get('verdict')}"
        elif phase == "replan":
            detail = f"replan_count={ev.get('replan_count')} action={ev.get('action')}"
        elif phase == "compress":
            detail = (f"{ev.get('before_tokens')}→{ev.get('after_tokens')} token "
                      f"(-{ev.get('reduction_pct')}%)")
        elif phase == "final":
            detail = f"success={ev.get('success')} answer={str(ev.get('answer'))[:60]}"
        else:
            detail = json.dumps({k: v for k, v in ev.items()
                                 if k not in ("ts", "run_id", "step", "phase")}, ensure_ascii=False)
        lines.append(f"[step {step}] {phase}: {detail}")
    return lines