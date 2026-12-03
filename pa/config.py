"""配置加载：config.json + 环境变量覆盖。

环境变量：
- OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL：LLM 接入；
- PA_BUDGET_TOKENS / PA_MAX_STEPS：覆盖同名 agent 配置。
"""

import json
import os
from pathlib import Path

from pa.loop import AgentConfig

DEFAULTS = {
    "agent": {
        "max_steps": 12,
        "max_replans": 2,
        "budget_tokens": 1200,
        "keep_recent": 6,
        "short_term_size": 20,
        "auto_memory": True,
        "planner_mode": "rule",
    },
    "llm": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "timeout": 30,
        "max_retries": 2,
    },
}


def load_config(path: str | Path = "config.json") -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))  # 深拷贝默认值
    p = Path(path)
    if p.exists():
        user = json.loads(p.read_text(encoding="utf-8"))
        for section in ("agent", "llm"):
            cfg[section].update(user.get(section, {}))
    if os.environ.get("PA_BUDGET_TOKENS"):
        cfg["agent"]["budget_tokens"] = int(os.environ["PA_BUDGET_TOKENS"])
    if os.environ.get("PA_MAX_STEPS"):
        cfg["agent"]["max_steps"] = int(os.environ["PA_MAX_STEPS"])
    if os.environ.get("OPENAI_BASE_URL"):
        cfg["llm"]["base_url"] = os.environ["OPENAI_BASE_URL"]
    if os.environ.get("LLM_MODEL"):
        cfg["llm"]["model"] = os.environ["LLM_MODEL"]
    return cfg


def to_agent_config(cfg: dict, trace_path: str | None = None) -> AgentConfig:
    a = cfg["agent"]
    return AgentConfig(
        max_steps=a["max_steps"], max_replans=a["max_replans"],
        budget_tokens=a["budget_tokens"], keep_recent=a["keep_recent"],
        short_term_size=a["short_term_size"], auto_memory=a["auto_memory"],
        planner_mode=a["planner_mode"], trace_path=trace_path,
    )