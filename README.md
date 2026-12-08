# MKT · 供应链建模与决策 Agent

[![Tests](https://github.com/xuefu222/mkt-supply-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/xuefu222/mkt-supply-agent/actions/workflows/ci.yml)

将库存补货、多仓调拨和促销预算需求转换为 **结构化优化模型**，通过 HiGHS/Gurobi 求解、数值验算与无解诊断，给出可以检查和导出的决策结果。

项目使用 LangGraph 编排 MCP 取数、案例检索、模型生成及有限修复。网页主链路是**受控的建模与校验工作流**，求解和验算由确定性程序完成；不是多个独立自治 Agent 自由协商。业务数据来自固定种子的模拟器。

![工作台预览](docs/images/workbench.png)

*截图来自 2026-12-06 本地验收；当前版本另增加了公网口令和额度保护。*

## 核心能力

- **自然语言 → Structured IR：**用 Pydantic 明确变量、目标与约束，由确定性编译器生成求解器模型，Web 主链路不执行模型生成的任意代码。
- **工具与知识：**独立进程 MCP 仅提供业务需求，不返回标准答案；BM25/BGE 从训练数据检索建模范例。
- **可检查的求解：**默认使用无需商业许可的 HiGHS；可选 Gurobi。独立标量运算检查变量界限、整数性及约束满足情况。
- **显式无解处理：**提供 IIS/删除过滤冲突定位。用户选定不等式并授权后才修改 RHS；未知编号和等式松弛明确报错，不静默跳过。
- **后训练实验：**提供 LoRA SFT、求解器筛选的拒绝采样微调（RFT）、DPO 和 vLLM 推理评测脚本，公开跨规模退化结果。

## 从需求到方案

```mermaid
flowchart TD
    U[用户需求与历史] --> API[FastAPI 配额与访问校验]
    API --> G[LangGraph]
    G --> K[MCP 取数与训练案例检索]
    K --> M[模型生成 Pydantic IR]
    M --> S[HiGHS 或 Gurobi 求解]
    S --> V{求解与数值验算}
    V -->|失败且预算内| M
    V -->|成功| O[方案、图表和导出]
    V -->|无解| C[冲突集合]
    C --> H[用户确认放宽的不等式]
    H --> S
```

## 快速开始

需要 Python 3.11+，网页测试另需 Node.js 22+。HiGHS 随 SciPy 安装；模型推理由你配置的本地或云端接口提供。

```powershell
git clone https://github.com/xuefu222/mkt-supply-agent.git
cd mkt-supply-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m supply.deployment_check
node --test tests/sse.test.cjs tests/workbench.test.cjs
```

仓库已包含模拟场景和数据；`python -m supply.dataset` 会重新生成数据，仅在需要重建时使用。DPO 梯度测试需要 PyTorch，轻量安装会跳过该测试模块，CI 单独安装 CPU PyTorch 后运行。

将 [`.env.example`](.env.example) 复制为 `.env`，填写 `MODEL_API_KEY`、接口和模型名，并设置 `ALLOW_PAID_API=1`。已有配置不要覆盖。可设置 `DEMO_ACCESS_CODE` 控制共享接口体验。

```powershell
.\.venv\Scripts\python.exe -m uvicorn supply.app:app --env-file .env --host 127.0.0.1 --port 8112
```

打开 <http://127.0.0.1:8112>，选择预置补货/调拨/营销场景，查看结构化模型与逐条验算；对无解场景确认放宽约束后重算。结果可导出 JSON、CSV 或调用本仓库求解器的 Python 脚本。

Linux/macOS 对应使用 `.venv/bin/python`。完整混合检索需要 `pip install -e ".[retrieval]"` 并设置 `EMBED_MODEL`；不配置模型时，公网演示模式明确降级为 BM25。使用 Gurobi 可安装 `.[gurobi]`，并自行配置有效许可。

## 历史评测摘要

| 对照 | 题数 | 结果 |
| --- | ---: | --- |
| IR → IR + RAG | 120 | 等价约束复核正确率 51.7% → 97.5% |
| 未做领域微调 → LoRA SFT | 120 | 等价约束复核正确率 50.8% → 97.5% |
| 无解诊断 | 20 | IIS F1 1.00；所测案例单次松弛恢复可行率 100% |
| 跨规模挑战 | 30 | Base 30.0%；SFT 6.7%；RFT 16.7%；DPO 6.7% |

主测是同模板的独立数值实例，不能外推为未知业务准确率。跨规模结果显示明显泛化不足；数值验算只检查 **IR 已表达的约束**，不能证明模型没有遗漏原始需求。原始评分、复核评分与 Pass@3 分列于 [历史评测](docs/benchmarks.md)，统计来源见 [冻结汇总快照](reports/benchmark_snapshot.json)。

## 代码导航

| 入口 | 职责 |
| --- | --- |
| [`supply/ir.py`](supply/ir.py)、[`solver.py`](supply/solver.py) | 结构化模型、编译求解、独立验算和约束松弛 |
| [`supply/agent.py`](supply/agent.py) | 检索、建模、求解与有界修复图 |
| [`supply/mcp_server.py`](supply/mcp_server.py) | 模拟场景只读工具，不泄露 gold IR |
| [`supply/experience.py`](supply/experience.py) | 训练范例检索；经验模式的批准记录检索 |
| [`supply/app.py`](supply/app.py)、[`web/`](web/) | SSE、Plotly 展示、授权重算和文件导出 |
| [`scripts/`](scripts/) | 训练数据准备、SFT/RFT/DPO 配置与训练辅助 |
| [`evaluation/`](evaluation/)、[`tests/`](tests/) | 业务评分、泛化挑战与工程回归 |

更多运行配置见 [部署指南](docs/deployment.md)，模型/评分边界见 [实现说明](docs/implementation.md)。

Web 批准经验只保存人工确认记录，不代表自动通过回归门禁；实验 E5 使用模拟审批并单独计分。当前任务结果存于进程内存，服务重启后需重新运行；部署定位为单实例演示，不提供生产级持久化任务队列。
