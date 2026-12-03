"""四组离线评测：多步任务 / 记忆检索 / 上下文压缩 / 故障注入。

全部确定性、无需 API Key：LLM 用 ScriptedLLM 替身回放决策，
验证的是框架机制（编排、记忆、压缩、容错），不代表模型能力。
接入真实 OpenAI 兼容 API 后，可用同一套任务与指标复测。

运行：
  python evaluation/evaluate.py                 # 全部四组
  python evaluation/evaluate.py --suite memory  # 单组
结果写入 evaluation/results.json。
"""

import argparse
import json
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pa.builtin import register_builtin_tools
from pa.computer import ComputerUse
from pa.context import ContextCompressor
from pa.llm import ScriptedLLM
from pa.loop import Agent, AgentConfig
from pa.memory import LongTermMemory, register_memory_tools
from pa.tools import ToolRegistry

HERE = Path(__file__).resolve().parent


# ---------- 任务评测 ----------
def _check(cond: dict, result, workspace: Path, desktop) -> bool:
    kind = cond["type"]
    if kind == "equals":
        return str(result.answer).strip() == cond["expected"]
    if kind == "contains":
        return cond["expected"] in str(result.answer)
    if kind == "file":
        p = workspace / cond["path"]
        return p.exists() and cond.get("contains", cond.get("expected", "")) in p.read_text(encoding="utf-8")
    if kind == "computer_fs":
        return desktop.fs.get(cond["path"]) == cond["expected"]
    if kind == "replans_min":
        return result.replans >= cond["expected"]
    if kind == "compressed":
        return bool(result.compression and result.compression.get("compressed"))
    raise ValueError(f"未知检查类型: {kind}")


def run_task(spec: dict, fault_rate: float = 0.0, seed: int = 42) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        for rel, content in (spec.get("seed_files") or {}).items():
            p = workspace / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        knowledge = None
        if spec.get("seed_memory"):
            knowledge = LongTermMemory()
            for fact in spec["seed_memory"]:
                knowledge.write(fact, kind="knowledge")
        registry = ToolRegistry()
        ltm = LongTermMemory()
        register_builtin_tools(registry, workspace, knowledge=knowledge)
        register_memory_tools(registry, ltm)
        cu = ComputerUse()
        cu.register(registry)
        if fault_rate > 0:
            registry.set_fault_injection(fault_rate, seed)
        llm = ScriptedLLM(plan=[{"steps": spec["plan"]}],
                          act=spec.get("act"),
                          final=[spec.get("final", {"answer": "完成"})])
        cfg = AgentConfig(trace_path=str(workspace / "trace.jsonl"))
        for key, value in (spec.get("config") or {}).items():
            setattr(cfg, key, value)
        agent = Agent(llm, registry, ltm=ltm, config=cfg)
        result = agent.run(spec["task"])
        checks = [_check(c, result, workspace, cu.desktop) for c in spec["checks"]]
        return {
            "id": spec["id"], "name": spec["name"],
            "success": result.success and all(checks),
            "answer": result.answer, "checks": checks,
            "steps_executed": result.steps_executed, "replans": result.replans,
            "tool_stats": result.tool_stats, "compression": result.compression,
        }


def run_tasks_suite(fault_rate: float = 0.0, seed: int = 42, exclude=()) -> dict:
    specs = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    # 每个任务用不同种子，避免同一种子的随机序列在每个任务里复现相同故障位置
    details = [run_task(s, fault_rate, seed + i)
               for i, s in enumerate(specs) if s["id"] not in exclude]
    success = sum(1 for d in details if d["success"])
    calls = sum(d["tool_stats"]["calls"] for d in details)
    ok = sum(d["tool_stats"]["ok"] for d in details)
    return {
        "total": len(details), "success": success,
        "success_rate_pct": round(success / len(details) * 100, 1) if details else 0.0,
        "tool_calls": calls, "tool_ok": ok,
        "tool_success_after_retry_pct": round(ok / calls * 100, 1) if calls else 0.0,
        "details": details,
    }


# ---------- 记忆评测 ----------
def run_memory_suite() -> dict:
    data = json.loads((HERE / "memory_queries.json").read_text(encoding="utf-8"))
    ltm = LongTermMemory()
    for fact in data["facts"]:
        ltm.write(fact, kind="fact")
    details = []
    hits = 0
    for q in data["queries"]:
        top3 = ltm.search(q["query"], top_k=3)
        ids = [r["id"] for r in top3]
        hit = q["expected_fact"] in ids
        hits += int(hit)
        details.append({"query": q["query"], "expected_fact": q["expected_fact"],
                        "top3": ids, "hit": hit})
    total = len(data["queries"])
    return {"facts": len(data["facts"]), "queries": total, "hits_at_3": hits,
            "recall_at_3_pct": round(hits / total * 100, 1), "details": details}


# ---------- 压缩评测 ----------
def build_long_conversation(n: int = 121) -> list:
    """构造 n 条确定性学习助理对话（1 条 system + n-1 条对话）。"""
    messages = [{"role": "system", "content": "你是学习助理，帮助用户整理课程资料与日程。"}]
    topics = [("操作系统", "页面置换算法"), ("计算机网络", "TCP拥塞控制"),
              ("数据库", "事务隔离级别"), ("机器学习", "梯度下降"), ("英语", "长难句拆解")]
    for i in range(n - 1):
        role = ("user", "assistant", "tool")[i % 3]
        subject, point = topics[i % len(topics)]
        if role == "user":
            content = (f"第{i + 1}个问题：请帮我整理{subject}里{point}的要点，"
                       f"顺便确认第{(i % 7) + 1}章的作业截止时间，"
                       f"另外上次错的题型这次想重点练一下，帮我排进今晚的计划。")
        elif role == "assistant":
            content = (f"已整理{subject}的{point}要点：核心结论是理解机制后做题巩固，"
                       f"建议今晚9点前完成第{(i % 7) + 1}章练习，明天组会前复习一遍，"
                       f"错题重点练的安排已加到计划末尾，完成后记得打卡。")
        else:
            content = (f"工具返回：检索到{i % 5 + 2}条相关笔记，关键结果已写入知识库，"
                       f"截止时间为周{(i % 5) + 1}下午{(i % 3) + 2}点，请核对，"
                       f"相似题型的历年正确率约为{(i % 4) + 6}成，建议优先补弱项。")
        messages.append({"role": role, "content": content})
    return messages


def run_compression_suite(budget: int = 1000, keep_recent: int = 6) -> dict:
    messages = build_long_conversation(121)
    compressor = ContextCompressor(budget_tokens=budget, keep_recent=keep_recent)
    compressed, stats = compressor.compress(messages)
    return {"budget_tokens": budget, "keep_recent": keep_recent, **stats.to_dict(),
            "within_budget": stats.after_tokens <= budget}


# ---------- 入口 ----------
def main():
    parser = argparse.ArgumentParser(description="personal-agent 离线评测")
    parser.add_argument("--suite", choices=["all", "tasks", "memory", "compression", "fault"], default="all")
    parser.add_argument("--fault-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results: dict = {
        "meta": {
            "mode": "offline-deterministic",
            "note": "离线评测使用确定性LLM替身，验证框架机制（编排/记忆/压缩/容错），不代表模型能力",
            "python": platform.python_version(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    }
    if args.suite in ("all", "tasks"):
        results["tasks"] = run_tasks_suite()
        t = results["tasks"]
        print(f"[任务] {t['success']}/{t['total']} 成功（{t['success_rate_pct']}%）")
        for d in t["details"]:
            print(f"  {'✓' if d['success'] else '✗'} {d['id']}: {d['answer']}")
    if args.suite in ("all", "memory"):
        results["memory"] = run_memory_suite()
        m = results["memory"]
        print(f"[记忆] Recall@3 = {m['hits_at_3']}/{m['queries']}（{m['recall_at_3_pct']}%）")
        for d in m["details"]:
            print(f"  {'✓' if d['hit'] else '✗'} {d['query']} → top3={d['top3']}")
    if args.suite in ("all", "compression"):
        results["compression"] = run_compression_suite()
        c = results["compression"]
        print(f"[压缩] {c['before_messages']}条/{c['before_tokens']}token → "
              f"{c['after_messages']}条/{c['after_tokens']}token（下降{c['reduction_pct']}%，"
              f"预算{c['budget_tokens']}，达标={c['within_budget']}）")
    if args.suite in ("all", "fault"):
        results["fault"] = {"rate": args.fault_rate, "seed": args.seed,
                            **run_tasks_suite(args.fault_rate, args.seed, exclude=("error_recover",))}
        f = results["fault"]
        print(f"[故障注入 {int(args.fault_rate * 100)}%] 任务 {f['success']}/{f['total']}，"
              f"重试后工具成功率 {f['tool_ok']}/{f['tool_calls']}（{f['tool_success_after_retry_pct']}%）")

    out = HERE / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()