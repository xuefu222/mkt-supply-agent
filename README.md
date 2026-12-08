# 应用 MKT（MKT Supply Agent）· 多 Agent 供应链运营决策助手

面向电商大促期间**库存补货、多仓调拨与促销预算分配**场景的多 Agent 建模与优化决策工作台。项目基于 **LangGraph 工作流编排**、**MCP 业务场景取数**、**Pydantic 结构化中间表示（Structured IR）**、**HiGHS / Gurobi 双后端 MILP 求解与独立验算**、**IIS 不可约冲突约束诊断与松弛重算**，以及 **Qwen2.5-7B LoRA（SFT / 拒绝采样微调 / DPO）后训练与 vLLM 推理优化**，配套原生 Web + Plotly 交互界面与完整评测套件。

> **数据与范围说明**：本项目使用固定种子的程序化模拟供应链场景（9,000 训练 / 1,000 验证 / 120 主测 / 25 留出 / 30 跨规模挑战集，数值实例严格零重叠），实验指标反映该受控基准下的系统效果，不宣称为任意企业生产环境的通用泛化准确率。

---

## 系统架构

```mermaid
flowchart LR
    U["运营人员 / 面试官 (Web + Plotly)"] -->|SSE 实时进度| API["FastAPI 网关 + 口令/配额护栏"]
    API --> LG["LangGraph 建模与验算闭环"]
    LG --> N1["1. 需求解析"]
    N1 --> N2["2. MCP 拉取场景数据 + BM25/BGE 范式检索"]
    N2 --> N3["3. Pydantic Structured IR 建模 (受限解码 + 强校验)"]
    N3 --> N4["4. 确定性 MILP 编译与求解 (HiGHS / Gurobi)"]
    N4 -->|最优解| N5["5. 独立数学验算 + Plotly 可视化 + CSV/Python 导出"]
    N4 -->|无解 Infeasible| IIS["IIS 不可约冲突约束定位 → 用户确认放宽 25% 重算"]
    N5 --> EXP["人工批准沉淀经验 / SFT & RFT & DPO 数据飞轮"]
    N5 --> U
```

---

## 核心工程设计

1. **为什么使用 Structured IR + 确定性编译器，而不直接执行模型生成的求解代码？**
   - 直接由大模型生成求解脚本极易出现变量索引错配、语法异常与安全执行风险（120 题实测中纯代码基线正确率仅 `0.0%`，附 API 参考文档版仅 `9.2%`）。引入 `Pydantic Structured IR` 后，模型仅需输出标准化变量、目标与约束结构，由确定性编译器统一转译给 `HiGHS / Gurobi` 求解并逐条独立验算，大幅提升可靠性与可审计性。
2. **无解（Infeasible）冲突诊断与人机松弛闭环**
   - 大促业务约束冲突时，系统通过删除过滤（HiGHS）或原生 `computeIIS`（Gurobi）定位不可约冲突约束集合，由用户在 Web 端明确选择允许放宽的约束编号并一键按比例放宽重算。
3. **求解器核验驱动的后训练与推理工程优化**
   - **LoRA SFT**：基于 9,000 训练 / 1,000 验证样本对 `Qwen2.5-7B-Instruct` 微调；
   - **拒绝采样微调（RFT）**：收集真实 SFT 模型采样输出并经独立求解器筛选正样本继续微调（明确区分于在线 RLVR）；
   - **DPO 显存优化**：基于求解器核验的约束扰动构造偏好对，针对单卡同时加载策略与参考模型前向 OOM 问题，改为先预计算冻结 SFT 参考 logprobs 再保留策略梯度图，零改动损失函数完成全量训练；
   - **vLLM 0.7.3 xgrammar 适配与 Prefix Caching**：拆分完整 Pydantic Schema 为解码器兼容结构子集（`decoder_schema.py`）配合应用层强校验，消除编译超时并将 Schema 非法率降至 `0%`。

---

## 实验评测汇总

### 1. 架构消融与模型后训练对照（120 题同模板独立数值实例，等价约束复核口径）

| 方案 / 模型分支 | 样本数 | 原始业务正确率 | 等价约束复核正确率 | 3 次采样 Pass@3 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 纯代码生成基线（qwen-base） | 120 | 0.0% | 0.0% | — | 无参考文档直接生成代码 |
| 代码生成 + API 参考（qwen-base） | 120 | 9.2% | 9.2% | — | 提供数组声明与 API 协议 |
| Structured IR（qwen-base） | 120 | 35.8% | 51.7% | — | 结构化建模（无范式检索） |
| **Structured IR + RAG（qwen-base）** | 120 | **95.8%** | **97.5%** | — | 较无检索 +60.0 个百分点（$p=7.75\times 10^{-20}$） |
| Qwen2.5-7B Base（E3 基线） | 120 | 35.0% | 50.8% | 67.5% | 未微调基线 |
| **LoRA SFT** | 120 | **96.7%** | **97.5%** | **99.2%** | 9,000 训练 / 1,000 验证，较 Base 显著提升（$p=2.04\times 10^{-21}$） |
| **SFT + 拒绝采样微调（RFT）** | 120 | **100.0%** | **100.0%** | **100.0%** | 求解器筛选 166 条真实 SFT 正样本 |
| **SFT + DPO** | 120 | **100.0%** | **100.0%** | **100.0%** | 约束扰动偏好对，单卡参考 logprobs 预计算 |

### 2. 求解器核验、无解诊断与推理性能（E2 / E4）

- **双求解器一致性核验**：本地 Windows 上 `HiGHS` 与 `Gurobi 13.0.3` 在 **150 条标准 IR** 及 **20 条 IIS 冲突案例**上核验通过率均为 **100%**。
- **无解诊断（E2，20 题 S4 冲突场景）**：IIS 冲突约束定位 **F1 = 1.00**，单次显式松弛后恢复可行率 **100.0%**。
- **推理工程（E4，30 题流式测速）**：`xgrammar` 受限解码将 Schema 非法率由 `3.3%` 降至 **0.0%**；开启 `Prefix Caching` 后首字延迟（TTFT P50）在 Guided 模式由 `281.9 ms → 192.4 ms`（**-32%**），Standard 模式由 `155.1 ms → 83.6 ms`（**-46%**）。

### 3. 跨规模挑战集与泛化反思（OOD，30 题独立冻结集）

在扩大变量规模并引入开单固定费用、MOQ、缺货罚损及 3×3 仓网的新挑战集（30 题）上：
- `qwen-base`: **30.0%** ｜ `SFT`: **6.7%** ｜ `RFT`: **16.7%** ｜ `DPO`: **6.7%**
- **结论与改进方向**：实测表明同模板单规模数据微调虽在域内达到 97.5%–100%，但会导致跨规模建模泛化退化（RFT 退化幅度低于 SFT/DPO）；后续迭代方向为引入多规模混合建模样本与通用指令数据回放。

---

## 快速运行

### 本机开发模式

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

启动 Web 工作台（访问 `http://127.0.0.1:8112`）：

```powershell
$env:MODEL_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:MODEL_API_KEY="your-api-key"
$env:MODEL_NAME="qwen-plus"
$env:PUBLIC_DEMO_MODE="1"
$env:ALLOW_PAID_API="1"
$env:DEMO_ACCESS_CODE="your-demo-code"
.\.venv\Scripts\python.exe -m uvicorn supply.app:app --host 127.0.0.1 --port 8112
```

### Docker / 魔搭 ModelScope 创空间部署

仓库内置针对免费 CPU 容器优化的 `Dockerfile`（监听 `0.0.0.0:7860`，构建期自动安装 CPU 版 PyTorch、生成模拟场景库、预下载 `BAAI/bge-small-zh-v1.5` 并预算 9,000 条范式向量索引，启动耗时仅数秒）。部署时在平台 **Secrets / 环境变量** 配置 `MODEL_BASE_URL`、`MODEL_API_KEY`、`MODEL_NAME`、`DEMO_ACCESS_CODE` 即可。

---

## 代码结构

| 目录 / 文件 | 说明 |
| --- | --- |
| `supply/ir.py` / `decoder_schema.py` | Pydantic 整数规划 IR 定义与 vLLM xgrammar 兼容结构子集 |
| `supply/solver.py` | HiGHS / 可选 Gurobi 双后端编译器、独立数值验算、IIS 冲突定位与显式松弛 |
| `supply/agent.py` | LangGraph 建模-求解-验算-有限修复状态机 |
| `supply/experience.py` | 9,000 条训练范式 BM25 + BGE RRF 混合检索与批准经验融合 |
| `supply/mcp_server.py` / `mcp_client.py` | 独立进程 MCP stdio 供应链场景数据服务 |
| `supply/demo_guard.py` / `llm.py` | 体验口令、北京时间原子日配额、BYOK 白名单与 vLLM/云端 API 双兼容 |
| `supply/app.py` / `web/` | FastAPI SSE 工作台、离线 Plotly 可视化、松弛重算与 CSV/Python/JSON 导出 |
| `scripts/` / `evaluation/` / `tests/` | SFT/RFT/DPO 配置与预算训练脚本、E1–E6 评测及 25 项单元测试 |
