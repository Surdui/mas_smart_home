# 🏠 Privacy-First Proactive MAS (主动式多智能体智能家居系统)

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pydantic](https://img.shields.io/badge/Pydantic-V2-green)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5_14B-orange)
![Architecture](https://img.shields.io/badge/Architecture-Plan--and--Execute-critical)

> **打破传统智能家居的"被动响应"与大模型的"执行幻觉"。**
> 这是一个基于 Edge-Native（边缘原生）理念，专为单卡 RTX 3090 打造的纯本地、高隐私、具备 ReAct 物理闭环的具身智能管家中枢。

## ✨ 核心特性 
* 🛡️ **三级物理防抖护城河 (Event Daemon)**：保护本地 LLM 算力免受高频传感数据冲击。
* 🧠 **极低成本长期记忆 (MiniRAG)**：基于本地 Markdown 与 TF-IDF，极速检索用户习惯。
* 🫱 **插拔式技能执行器 (Execution Agent)**：采用 `Registry` 模式，大模型生成物模型 JSON，本地路由执行。
* 👀 **零幻觉的物理闭环 (Feedback Agent)**：异步监工宽容匹配物理状态，失败自动触发大模型 ReAct 局部重规划。

## 🗺️ 核心逻辑架构 (Architecture Workflow)

![MAS 核心逻辑架构图](./docs/architecture.png)

上图完整呈现了系统从物理信号感知到设备闭环控制的全链路数据流。以下对四大核心环节做深度拆解：

### 1. 感知防抖 — EventDaemon 三级漏斗

物理世界的传感器（温湿度、人体感应、门窗磁等）会以极高频率持续上报原始信号。如果将这些脉冲直接灌入本地大模型，14B 参数的推理算力会在几秒内被击穿。`EventDaemon`（事件触发器）正是为此而生的第一道护城河：

- **L1 阈值门限**：仅当传感器读数超过预设阈值（如温度 > 28°C）时，信号才有资格进入后续判定，绝大多数正常波动在此被过滤。
- **L2 滑动防抖**：即使超过阈值，当前值与上次触发值之差必须大于 0.5°C。这消灭了读数在阈值边缘来回横跳的抖动噪声。
- **L3 绝对冷却**：同一设备在成功触发意图后的 300 秒（5 分钟）内，无论读数如何变化，一律静默丢弃。

三级漏斗的效果：**10 条/秒的物理脉冲 → 1 条/5 分钟的高价值意图**，算力消耗降至千分之一。

### 2. 意图收束 — 从原始信号到标准 Intent JSON

系统有两条意图输入通道，最终汇聚为统一的 `IntentData` 结构：

- **传感器通道**：EventDaemon 过滤后的遥测事件，自动组装为 `source_type="sensor_trigger"` 的结构化意图。
- **用户通道**：用户的语音/文本指令，经意图净化模块（NLU）解析后，同样输出标准 `IntentData`（`source_type="user_voice"` 或 `"user_text"`）。

无论来源如何，进入决策 Agent 的数据契约完全一致——由 Pydantic V2 强类型校验保证，消灭了上下游的格式歧义。

### 3. 认知决策 — Planner + MiniRAG 联合规划

决策 Agent 是系统的"大脑"，采用 Plan-and-Execute 范式：

1. **记忆检索**：收到 `IntentData` 后，先根据 `semantic_goal`（如 `bedroom_cooling`）到 MiniRAG 知识库检索用户习惯事实（如"用户偏好 25°C 冷气模式"）。
2. **Skill 查询**：查询技能注册表，确认目标设备是否已注册可用的执行处理器。
3. **LLM 推理**：将意图 JSON + 用户习惯事实 + 历史失败教训（如有）一并注入 System Prompt，调用本地 Qwen2.5-14B 生成严格匹配 `ThingModelData` 结构的物模型 JSON 指令。

关键点：大脑不是"裸推理"，而是带着记忆和教训做决策，因此能输出高情商、个性化的控制方案。

### 4. 执行闭环 — Feedback Agent 根除执行幻觉

这是整个架构最具创新性的环节，也是与传统智能家居方案的本质区别：

1. **指令下发**：ThingModel JSON 经 IOT 统一网关路由到目标设备（红外 / 蓝牙 / MQTT / HTTP）。
2. **异步监工**：Feedback Agent 在指令下发后，等待 `check_delay_seconds`（如空调等 30-60 秒），然后主动拉取设备的真实遥测数据。
3. **宽容匹配**：逐字段对比预期状态与真实状态，内置三级匹配算法（直接相等 → 字符串归一化 → 数值近似 ε=0.01），兼容设备回报数据类型不一致的问题。
4. **ReAct 纠错闭环**：若发现 `power_state` 预期 `"on"` 实际 `"off"`（如红外信号被遮挡），立即组装包含 `diff` 详情的失败报告，注入大脑的 `feedback_history`，触发 LLM 重规划（如切换蓝牙直连通道）。

这条 **ReAct 局部纠错闭环**（图中右上角标注）确保了：大模型永远无法"自我欺骗"——只有物理世界真正改变了，任务才算完成。

---

## 📂 项目结构
包含 `agent_core.py` (总调度)、`llm_client.py` (大脑)、`execution_agent.py` (双手)、`feedback_agent.py` (眼睛) 等解耦模块。详见代码注释。

## 🚀 快速启动
1. 安装依赖: `pip install -r requirements.txt`
2. 启动 Ollama: `ollama run qwen2.5:14b`
3. 运行沙盘演习: `python test_agent_run.py`
