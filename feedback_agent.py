"""
闭环反馈监工 (feedback_agent.py)
=================================
在物模型指令下发到设备之后，FeedbackAgent 负责异步等待物理环境变化，
然后拉取真实遥测数据与 ThingModelData.expectation 进行逐字段对比，
根除"执行幻觉"（指令已发但设备实际未响应的情况）。

核心流程：
  等待 check_delay → 拉取真实遥测 → 逐字段对比 → 输出校验报告

如果校验失败，上层 ReAct 循环可将失败报告封装为新 Intent，
喂回 Decision Planner 进行重规划（如切换红外信道、加大功率等）。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# 测试环境下，等待时间的上限（避免单元测试跑太久）
_MAX_WAIT_IN_TEST: int = 2

# 回调函数签名：无参异步函数，返回遥测 payload dict
FetchTelemetryCallback = Callable[[], Awaitable[dict[str, Any]]]


class FeedbackAgent:
    """
    闭环反馈 Agent

    职责单一：校验设备执行结果是否与预期状态对齐。
    不负责重试或重规划——这些留给上层 ReAct 循环处理。
    """

    def __init__(self, *, test_mode: bool = True) -> None:
        """
        :param test_mode: 为 True 时，将 check_delay_seconds > _MAX_WAIT_IN_TEST
                          的等待时间截断，便于快速测试。
                          生产环境应设为 False。
        """
        self._test_mode = test_mode

    # ──────────────── 核心校验方法 ────────────────

    async def verify_execution(
        self,
        task_id: str,
        expectation: dict[str, Any],
        fetch_telemetry_callback: FetchTelemetryCallback,
    ) -> dict[str, Any]:
        """
        异步校验物理环境是否达到预期状态。

        :param task_id:                    任务 ID（用于关联日志和报告）
        :param expectation:                来自 ThingModelData.expectation 的字典，
                                           必须包含 check_delay_seconds 和 expected_telemetry
        :param fetch_telemetry_callback:   异步回调，返回设备最新遥测 payload
        :return: 校验报告 dict，status 为 "success" 或 "failed"
        """
        check_delay: int = expectation.get("check_delay_seconds", 5)
        expected: dict[str, Any] = expectation.get("expected_telemetry", {})

        # ── 步骤 1：等待物理环境变化 ──
        actual_delay = self._clamp_delay(check_delay)
        logger.info(
            "[%s] 等待物理环境变化 | 原始延迟=%ds, 实际等待=%ds",
            task_id, check_delay, actual_delay,
        )
        await asyncio.sleep(actual_delay)

        # ── 步骤 2：拉取真实遥测 ──
        try:
            actual_telemetry = await fetch_telemetry_callback()
        except Exception as exc:
            logger.error("[%s] 拉取遥测失败: %s", task_id, exc)
            return {
                "status": "failed",
                "task_id": task_id,
                "reason": f"遥测回调异常: {exc}",
                "diff": {},
            }

        if not actual_telemetry:
            logger.warning("[%s] 遥测回调返回空数据", task_id)
            return {
                "status": "failed",
                "task_id": task_id,
                "reason": "执行幻觉：无法获取设备真实状态",
                "diff": {k: {"expected": v, "actual": None} for k, v in expected.items()},
            }

        # ── 步骤 3：逐字段对比 ──
        diff = self._compare(expected, actual_telemetry)

        # ── 步骤 4：组装报告 ──
        if not diff:
            logger.info("[%s] ✔ 校验通过 | 环境状态已对齐", task_id)
            return {
                "status": "success",
                "task_id": task_id,
                "message": "环境状态已对齐",
            }

        logger.warning(
            "[%s] ✘ 校验失败 | 差异字段: %s", task_id, list(diff.keys()),
        )
        return {
            "status": "failed",
            "task_id": task_id,
            "reason": "执行幻觉：物理环境未发生预期改变",
            "diff": diff,
        }

    # ──────────────── 私有工具方法 ────────────────

    def _clamp_delay(self, delay: int) -> int:
        """测试模式下截断过长的等待时间"""
        if self._test_mode and delay > _MAX_WAIT_IN_TEST:
            return _MAX_WAIT_IN_TEST
        return delay

    @staticmethod
    def _compare(
        expected: dict[str, Any],
        actual: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """
        逐字段对比预期值与真实值，返回不匹配的字段及其 diff。

        对比策略——包容数据类型差异：
          - 先尝试直接相等比较
          - 若不等，将双方统一转为 str 后再比一次（兼容 int/float/str 混用）
          - 数值类型额外做近似比较（容差 0.01），兼容浮点精度问题
        """
        diff: dict[str, dict[str, Any]] = {}

        for key, expected_val in expected.items():
            actual_val = actual.get(key)

            if actual_val is None and key not in actual:
                diff[key] = {"expected": expected_val, "actual": "字段缺失"}
                continue

            if _values_match(expected_val, actual_val):
                continue

            diff[key] = {"expected": expected_val, "actual": actual_val}

        return diff


def _values_match(expected: Any, actual: Any) -> bool:
    """宽容的值比较：直接相等 → 字符串相等 → 数值近似"""
    if expected == actual:
        return True

    if str(expected).strip().lower() == str(actual).strip().lower():
        return True

    try:
        if abs(float(expected) - float(actual)) < 0.01:
            return True
    except (TypeError, ValueError):
        pass

    return False
