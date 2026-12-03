# Personal Agent：零依赖个人智能体框架

参考开源项目 [smolagents](https://github.com/huggingface/smolagents) 与 [PocketFlow](https://github.com/The-Pocket/PocketFlow) 架构思想的**独立二次开发实现**：不依赖LangChain/AutoGen，用Python标准库实现 Plan-Act-Observe-Reflect 主循环，覆盖任务规划、工具调用、双层记忆、token预算上下文压缩、失败重规划与 Computer Use。

作者：曹江涛（北方工业大学·计算机技术硕士在读）
定位：个人学习与研究项目，持续开发中。

## 项目背景

通用Agent框架功能强大，但依赖重、抽象层多，记忆与上下文策略难以按个人场景定制。本项目参考smolagents的ReAct式工具调用循环与PocketFlow的零依赖极简设计，针对"个人助理"场景做了独立实现与功能扩展：**代码为独立编写，未复制上述项目源码**（见[开源致谢](#开源致谢与许可)）。

## 核心特性

| 特性 | 说明 |
| --- | --- |
| 四阶段主循环 | Plan-Act-Observe-Reflect显式分离，规则反思判定成败，失败触发重规划 |
| 自动工具Schema | `@registry.register`装饰带类型标注的函数，inspect+typing自动生成JSON Schema |
| 统一容错 | 参数校验不消耗重试；超时/瞬时错误指数退避重试；永久错误立即返回 |
| 双层记忆 | 滑窗短期记忆 + SQLite持久化长期记忆，纯Python BM25检索（CJK二元组分词） |
| 记忆即工具 | memory_write/memory_search注册为工具，智能体自主决定读写 |
| 上下文压缩 | token预算驱动：保留system与最近消息，历史抽取式摘要，超预算硬裁剪 |
| Computer Use | 确定性虚拟桌面沙箱（元素树+虚拟文件系统），接口可替换真实桌面适配器 |
| 可回放trace | 每轮plan/act/observe/reflect/replan/compress写入jsonl，支持回放定位问题 |
| OpenAI兼容接入 | 标准库urllib对接任意兼容API（SiliconFlow/DashScope/Ollama等） |
| 离线可复现 | ScriptedLLM确定性替身 + 四组离线评测，无API Key也能跑通全流程 |

## 相对参考项目的升级点

| 维度 | smolagents | PocketFlow | personal-agent |
| --- | --- | --- | --- |
| 运行时依赖 | transformers/litellm等 | 零依赖 | 零依赖（仅标准库） |
| 循环结构 | ReAct（代码/JSON动作） | 图编排，无内置Agent循环 | Plan-Act-Observe-Reflect四阶段 |
| 工具定义 | 类属性/手写描述 | 自定义节点 | 类型标注自动生成Schema |
| 记忆 | 扁平消息列表 | 无内置 | 滑窗+SQLite/BM25双层，记忆即工具 |
| 上下文管理 | 无内置预算压缩 | 无内置 | token预算+抽取式摘要+硬裁剪 |
| 容错 | 执行日志 | 无内置 | 超时/重试+失败重规划+故障注入评测 |
| 运行trace | 内存步骤对象 | 无内置 | jsonl持久化+回放 |
| 离线评测 | 无内置 | 无内置 | 任务/记忆/压缩/故障四组评测 |
| Computer Use | webagent（浏览器） | 无内置 | 虚拟桌面沙箱，可换真实适配器 |

## 系统架构

```
任务
│
▼
Plan（LLM拆解步骤；解析失败退化为单步）
│
▼
┌─────────────── 主循环（每步） ───────────────┐
│ Act：细粒度步骤直接执行；粗粒度步骤由LLM选工具 │
│      │                                       │
│      ▼                                       │
│ ToolRegistry：校验→超时/重试→统一ToolResult   │
│      │                                       │
│      ▼                                       │
│ Observe：观察写入对话与jsonl trace            │
│      │                                       │
│      ▼                                       │
│ Reflect：规则反思；失败→重规划（重试/跳过）   │
│                                              │
│ 每次LLM调用前：token预算上下文压缩            │
│ 记忆读写作为工具贯穿全程                      │
└──────────────────────────────────────────────┘
│
▼
final_answer / final总结 → 回答（结论自动写入长期记忆）
```

## 快速开始

环境要求：Python 3.10+（开发验证于3.13）。运行时零第三方依赖。

```bash
git clone https://github.com/oyyay1213/personal-agent.git
cd personal-agent

# 离线演示：确定性LLM替身，无需API Key
python run_agent.py --offline

# 跑全部测试（需 pytest）
pip install -r requirements-dev.txt
python -m pytest tests -q

# 四组离线评测
python evaluation/evaluate.py
```

接入真实OpenAI兼容API：

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-..."
$env:OPENAI_BASE_URL="https://api.siliconflow.cn/v1"
$env:LLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
python run_agent.py --task "算一下 (128+72)*3/4，把结果记下来" --trace runs/demo.jsonl
```

## 注册自己的工具

```python
from pa.tools import ToolRegistry
from pa.llm import OpenAICompatClient
from pa.loop import Agent

registry = ToolRegistry()

@registry.register(timeout=5, retries=2)
def search_notes(query: str, top_k: int = 3) -> list:
    """检索我的笔记。"""
    ...  # 类型标注自动生成JSON Schema，docstring首行即工具描述

agent = Agent(OpenAICompatClient(), registry)
result = agent.run("帮我找昨天关于RAG的笔记")
print(result.answer)
```

## 记忆与上下文策略

- **短期记忆**：固定容量滑窗（默认20条），只保留最近对话；
- **长期记忆**：SQLite持久化，BM25（k1=1.5, b=0.75）检索；中文按二元组、英文数字按词切分，无需外部分词库；任务结论自动入库；
- **上下文压缩**：总token超预算时，保留system与最近keep_recent条原文，其余历史做抽取式摘要（含数字/结论markers的句子优先），摘要按剩余预算裁剪；单条仍超预算时硬裁剪，保证不超预算。token计数为CJK感知的启发式估算（中文1字≈1token，其余4字符≈1token），与真实分词器存在少量误差属预期。

## Computer Use

`pa/computer.py`提供确定性虚拟桌面：screenshot返回元素清单，click/type_text/press_key/scroll操作便签应用与虚拟文件系统。沙箱设计让Computer Use能力**可离线测试、可复现、不触碰真实系统**；接入真实桌面时实现同接口的适配器（如pyautogui）替换即可，不在默认依赖中。

## 评测（真实结果）

四组评测全部离线、确定性运行（ScriptedLLM替身回放决策）。**评测验证的是框架机制——编排、记忆、压缩、容错——不代表模型能力**；接入真实API后可用同一套任务复测。

```bash
python evaluation/evaluate.py            # 全部四组
python evaluation/evaluate.py --suite memory
```

| 评测组 | 设置 | 结果 |
| --- | --- | --- |
| 多步任务 | 10个任务（算术/文件/记忆/知识库/Computer Use/失败恢复/长上下文） | 10/10成功 |
| 记忆检索 | 40条事实、12条自然语言查询 | Recall@3 = 12/12（100%） |
| 上下文压缩 | 121条消息/8648token，预算1000 | 压至8条/960token，下降88.9%，达标 |
| 故障注入 | 30%瞬时故障率（每任务独立种子），重试2次+失败重规划 | 任务9/9，重试后工具成功率33/34（97.1%） |

明细见`evaluation/results.json`（随仓库提交，含每条查询的top3与每个任务的工具统计）。

## 测试

```bash
python -m pytest tests -q   # 67个用例，覆盖分词/Schema/工具/记忆/压缩/LLM/规划/主循环/trace/Computer Use/内置工具
```

## 项目结构

```
personal-agent/
├── pa/
│   ├── tokenizer.py    # CJK感知token估算
│   ├── schema.py       # 类型标注→JSON Schema
│   ├── tools.py        # 注册表：校验/超时/重试/故障注入
│   ├── memory.py       # 滑窗+SQLite/BM25双层记忆
│   ├── context.py      # token预算上下文压缩
│   ├── llm.py          # OpenAI兼容客户端+离线替身
│   ├── planner.py      # 计划生成+失败重规划
│   ├── loop.py         # Plan-Act-Observe-Reflect主循环
│   ├── trace.py        # jsonl trace写入与回放
│   ├── computer.py     # 虚拟桌面沙箱
│   ├── builtin.py      # 安全计算器/沙箱文件/知识检索
│   └── config.py       # 配置加载与环境变量覆盖
├── config.json
├── run_agent.py        # CLI入口
├── examples/demo_offline.py
├── evaluation/         # 四组评测+任务/查询数据+真实结果
├── tests/              # 67个pytest用例
└── requirements*.txt
```

## 配置说明

核心配置见`config.json`，环境变量`OPENAI_API_KEY`/`OPENAI_BASE_URL`/`LLM_MODEL`/`PA_BUDGET_TOKENS`/`PA_MAX_STEPS`可覆盖：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `agent.max_steps` | 12 | 单次运行最大工具执行步数 |
| `agent.max_replans` | 2 | 失败重规划次数上限（超出跳过失败步） |
| `agent.budget_tokens` | 1200 | 上下文token预算 |
| `agent.keep_recent` | 6 | 压缩时保留原文的最近消息数 |
| `agent.short_term_size` | 20 | 短期记忆滑窗容量 |
| `agent.auto_memory` | true | 任务结论自动写入长期记忆 |
| `agent.planner_mode` | rule | 重规划模式：rule/llm |

## 开发路线

- [x] Plan-Act-Observe-Reflect主循环与失败重规划
- [x] 类型标注自动Schema+统一超时/重试
- [x] 双层记忆（SQLite+BM25）与记忆即工具
- [x] token预算上下文压缩
- [x] Computer Use虚拟桌面沙箱
- [x] jsonl trace与回放
- [x] 四组离线评测
- [ ] 流式输出（SSE）
- [ ] LLM摘要器替换抽取式摘要（接口已预留）
- [ ] 真实桌面适配器（pyautogui）
- [ ] 基于真实API的完整评测报告

## 开源致谢与许可

本项目架构设计参考了以下开源项目，**代码为独立实现，未复制其源码**：

- [smolagents](https://github.com/huggingface/smolagents)（Apache-2.0）：ReAct式工具调用循环、记忆作为对话消息的组织方式、模型无关接入思路；
- [PocketFlow](https://github.com/The-Pocket/PocketFlow)（MIT）：零依赖、极简抽象的设计哲学。

本项目以 [Apache License 2.0](LICENSE) 发布。