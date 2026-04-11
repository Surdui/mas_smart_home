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

## 📂 项目结构
包含 `agent_core.py` (总调度)、`llm_client.py` (大脑)、`execution_agent.py` (双手)、`feedback_agent.py` (眼睛) 等解耦模块。详见代码注释。

## 🚀 快速启动
1. 安装依赖: `pip install -r requirements.txt`
2. 启动 Ollama: `ollama run qwen2.5:14b`
3. 运行沙盘演习: `python test_agent_run.py`
