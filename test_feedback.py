"""
闭环反馈 · ReAct 触发测试 (test_feedback.py)
=============================================
模拟两种现实场景，验证 FeedbackAgent 的校验逻辑：

  场景 A — 执行成功：红外信号正常送达，空调已开启，遥测回报与预期一致。
  场景 B — 执行幻觉：红外信号被遮挡，空调实际未开启，遥测回报与预期不符，
           触发 ReAct 告警，失败报告应被封装为新 Intent 送回 Planner。
"""

from __future__ import annotations

import asyncio
import json
import logging

from feedback_agent import FeedbackAgent

# ────────────────────────── 日志配置 ──────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_feedback")


# ────────────────────── 模拟物模型预期 ──────────────────────

TASK_ID = "intent-abc-001"

EXPECTATION: dict = {
    "check_delay_seconds": 30,
    "expected_telemetry": {
        "power_state": "on",
        "mode": "cool",
        "temperature": 25,
    },
}


# ────────────────────── Mock 回调 ──────────────────────


async def mock_telemetry_success() -> dict:
    """模拟成功场景：设备如期响应"""
    return {
        "power_state": "on",
        "mode": "cool",
        "temperature": 25.0,
        "humidity": 58,
    }


async def mock_telemetry_hallucination() -> dict:
    """模拟执行幻觉：红外信号被遮挡，空调根本没开"""
    return {
        "power_state": "off",
        "mode": "standby",
        "temperature": 28.5,
        "humidity": 72,
    }


# ────────────────────── 主测试流程 ──────────────────────


async def main() -> None:
    agent = FeedbackAgent(test_mode=True)

    # ═══════════════ 场景 A：执行成功 ═══════════════
    logger.info("=" * 60)
    logger.info("场景 A — 执行成功（遥测与预期对齐）")
    logger.info("=" * 60)

    report_a = await agent.verify_execution(
        task_id=TASK_ID,
        expectation=EXPECTATION,
        fetch_telemetry_callback=mock_telemetry_success,
    )
    print(json.dumps(report_a, ensure_ascii=False, indent=2))

    assert report_a["status"] == "success", (
        f"场景 A 应返回 success，实际: {report_a['status']}"
    )
    assert report_a["message"] == "环境状态已对齐"
    logger.info("✔ 场景 A 断言全部通过\n")

    # ═══════════════ 场景 B：执行幻觉 ═══════════════
    logger.info("=" * 60)
    logger.info("场景 B — 执行幻觉（空调未响应，遥测不匹配）")
    logger.info("=" * 60)

    report_b = await agent.verify_execution(
        task_id=TASK_ID,
        expectation=EXPECTATION,
        fetch_telemetry_callback=mock_telemetry_hallucination,
    )
    print(json.dumps(report_b, ensure_ascii=False, indent=2))

    assert report_b["status"] == "failed", (
        f"场景 B 应返回 failed，实际: {report_b['status']}"
    )
    assert "diff" in report_b
    assert report_b["reason"] == "执行幻觉：物理环境未发生预期改变"

    # 校验 diff 中每个不匹配字段
    diff = report_b["diff"]
    assert "power_state" in diff, "diff 应包含 power_state 不匹配"
    assert diff["power_state"]["expected"] == "on"
    assert diff["power_state"]["actual"] == "off"

    assert "temperature" in diff, "diff 应包含 temperature 不匹配"
    assert diff["temperature"]["expected"] == 25
    assert diff["temperature"]["actual"] == 28.5

    logger.info("✔ 场景 B 断言全部通过")

    # ── ReAct 触发提示 ──
    logger.info("")
    logger.info("!" * 60)
    logger.info(
        "[ReAct 触发] 将把以下失败报告封装为新的 Intent，"
        "喂回给大模型进行重规划！"
    )
    logger.info("!" * 60)
    logger.info("失败报告 ↓")
    print(json.dumps(report_b, ensure_ascii=False, indent=2))

    logger.info("")
    logger.info("=" * 60)
    logger.info("全部场景测试完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
