"""
总司令部沙盘演习 (test_agent_run.py)
=====================================
模拟极端"物理失控"场景，验证 ProactiveAgent 的完整 ReAct 闭环：

  第 1 轮：LLM 规划 → 指令下发 → 监工发现空调没开（红外被遮挡）
           → ReAct 把失败教训塞回大脑
  第 2 轮：大脑重规划 → 指令再次下发 → 监工确认空调已开、温度达标
           → 任务圆满闭环

全程使用 Mock（不依赖 Ollama），可直接运行。
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from schemas import IntentData, ThingModelData, Expectation
from knowledge_base import KnowledgeBase
from execution_agent import ExecutionAgent
from feedback_agent import FeedbackAgent
from agent_core import ProactiveAgent

# ────────────────────────── 日志配置 ──────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_agent_run")

# ────────────────────── Mock: LLM 规划函数 ──────────────────────

_plan_call_count = 0


async def mock_plan_fn(intent: IntentData, facts: str = "") -> ThingModelData:
    """
    模拟 LLM 大脑的规划输出。

    第 1 次调用：常规方案（红外下发）。
    第 2 次调用：大脑参考了失败教训后，切换策略（蓝牙直连 + 强制重启）。
    """
    global _plan_call_count
    _plan_call_count += 1

    if _plan_call_count == 1:
        logger.info("🧪 [Mock LLM] 第 1 次规划 → 常规红外方案")
        return ThingModelData(
            task_id=intent.intent_id,
            target_device="bedroom_ac_01",
            action="set_state",
            parameters={
                "power": "on",
                "mode": "cool",
                "temperature": 25,
                "channel": "infrared",
            },
            expectation=Expectation(
                check_delay_seconds=30,
                expected_telemetry={
                    "power_state": "on",
                    "mode": "cool",
                    "temperature": 25,
                },
            ),
        )

    logger.info("🧪 [Mock LLM] 第 %d 次规划 → 吸取教训，切换蓝牙直连 + 强制重启", _plan_call_count)
    return ThingModelData(
        task_id=intent.intent_id,
        target_device="bedroom_ac_01",
        action="force_restart_and_set",
        parameters={
            "power": "on",
            "mode": "cool",
            "temperature": 25,
            "channel": "bluetooth_direct",
            "force_restart": True,
        },
        expectation=Expectation(
            check_delay_seconds=45,
            expected_telemetry={
                "power_state": "on",
                "mode": "cool",
                "temperature": 25,
            },
        ),
    )


# ────────────────────── Mock: 恶意物理环境 ──────────────────────

_observe_call_count = 0


async def mock_physical_world() -> dict[str, Any]:
    """
    模拟真实物理世界的遥测回报。

    第 1 次（对应第 1 轮 Observe）：空调没开，红外信号被遮挡。
    第 2 次（对应第 2 轮 Observe）：蓝牙直连成功，空调已开启并降温。
    """
    global _observe_call_count
    _observe_call_count += 1

    if _observe_call_count == 1:
        logger.info("🌡️ [Mock 物理世界] 第 1 次回报 → 空调没开（红外被遮挡）")
        return {
            "power_state": "off",
            "mode": "standby",
            "temperature": 28.5,
            "humidity": 72,
        }

    logger.info("🌡️ [Mock 物理世界] 第 %d 次回报 → 空调已开启，温度达标", _observe_call_count)
    return {
        "power_state": "on",
        "mode": "cool",
        "temperature": 25.0,
        "humidity": 55,
    }


# ────────────────────── Mock: 设备处理器 ──────────────────────


async def mock_ac_handler(action: str, params: dict[str, Any]) -> dict[str, Any]:
    """模拟空调设备接收指令（永远返回成功，实际效果由物理世界 Mock 决定）"""
    return {"ack": True, "action": action, "channel": params.get("channel", "unknown")}


# ────────────────────────── 主流程 ──────────────────────────


async def main() -> None:
    logger.info("=" * 64)
    logger.info("🏛️  总司令部沙盘演习 · 开始")
    logger.info("=" * 64)

    # ── 1. 组装 Agent 生态 ──

    # 知识库
    kb = KnowledgeBase(knowledge_dir="knowledge")
    kb.load_local_files()

    # 执行器（注入空调设备处理器）
    executor = ExecutionAgent(
        registry={"bedroom_ac_01": mock_ac_handler},
    )

    # 反馈监工（测试模式，截断等待时间）
    feedback = FeedbackAgent(test_mode=True)

    # 总调度（注入 Mock LLM 规划函数）
    agent = ProactiveAgent(
        knowledge_base=kb,
        execution_agent=executor,
        feedback_agent=feedback,
        plan_fn=mock_plan_fn,
        max_retries=2,
    )

    # ── 2. 构造意图 ──

    intent = IntentData(
        intent_id=str(uuid.uuid4()),
        source_type="sensor_trigger",
        priority="high",
        semantic_goal="bedroom_cooling",
        context_vars={
            "current_temp": 28.5,
            "target_temp": 25.0,
            "room": "bedroom",
            "device_hint": "bedroom_ac_01",
        },
        requires_feedback=True,
    )

    logger.info("")
    logger.info("📋 输入意图:")
    print(intent.model_dump_json(indent=2))

    # ── 3. 启动推演 ──

    await agent.run(intent, fetch_telemetry_callback=mock_physical_world)

    # ── 4. 验证 ──

    assert _plan_call_count == 2, f"期望大脑被调用 2 次，实际 {_plan_call_count} 次"
    assert _observe_call_count == 2, f"期望监工被调用 2 次，实际 {_observe_call_count} 次"

    logger.info("")
    logger.info("✅ ═══════════════════════════════════════════════════")
    logger.info("✅ 沙盘演习断言全部通过！")
    logger.info("✅ 大脑调用: %d 次 | 监工核验: %d 次", _plan_call_count, _observe_call_count)
    logger.info("✅ Agent 经历了: 检索习惯 → 首次规划 → 下发红外")
    logger.info("✅   → 监工发现没开 → ReAct 注入教训 → 重规划蓝牙直连")
    logger.info("✅   → 监工确认成功 → 圆满闭环")
    logger.info("✅ ═══════════════════════════════════════════════════")


if __name__ == "__main__":
    asyncio.run(main())
