"""
总调度中心 (agent_core.py)
============================
ProactiveAgent 是 MAS 智能家居系统的中枢智能体，
将大脑 (LLM)、记忆 (KnowledgeBase)、双手 (ExecutionAgent)、
眼睛 (FeedbackAgent) 缝合为完整的 Plan → Execute → Observe → ReAct 闭环。

状态机流转：
  🧠 Plan  →  🫱 Execute  →  👀 Observe  →  ✅ 成功退出
                                    ↓ (失败)
                               💢 ReAct (把教训喂回大脑) → 🧠 Plan (重规划)

最多重试 max_retries 次后强制终止，防止死循环。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from schemas import IntentData, ThingModelData
from knowledge_base import KnowledgeBase
from execution_agent import ExecutionAgent
from feedback_agent import FeedbackAgent

logger = logging.getLogger(__name__)

# LLM 规划函数签名（默认使用 llm_client.generate_thing_model，测试时可注入 Mock）
PlanFunction = Callable[..., Awaitable[ThingModelData]]

# 遥测回调签名
FetchTelemetryCallback = Callable[[], Awaitable[dict[str, Any]]]


class ProactiveAgent:
    """
    主动式中枢智能体

    实现标准 ReAct 循环：接收一条 IntentData，
    自主完成规划、执行、观察、纠错，直到物理环境对齐或耗尽重试次数。
    """

    def __init__(
        self,
        *,
        knowledge_base: KnowledgeBase,
        execution_agent: ExecutionAgent,
        feedback_agent: FeedbackAgent,
        plan_fn: PlanFunction | None = None,
        max_retries: int = 2,
    ) -> None:
        """
        :param knowledge_base:   MiniRAG 知识中枢实例
        :param execution_agent:  设备执行器实例
        :param feedback_agent:   闭环反馈监工实例
        :param plan_fn:          LLM 规划函数，默认使用 llm_client.generate_thing_model；
                                 测试时可注入 Mock 函数，避免依赖 Ollama
        :param max_retries:      最大重试次数（不含首次执行）
        """
        self._kb = knowledge_base
        self._executor = execution_agent
        self._feedback = feedback_agent
        self._max_retries = max_retries

        if plan_fn is None:
            from llm_client import generate_thing_model
            self._plan_fn: PlanFunction = generate_thing_model
        else:
            self._plan_fn = plan_fn

    # ──────────────── 核心运行循环 ────────────────

    async def run(
        self,
        intent: IntentData,
        fetch_telemetry_callback: FetchTelemetryCallback,
    ) -> None:
        """
        接收一条意图，驱动 Plan-Execute-Observe-ReAct 闭环直至收敛。

        :param intent: 结构化意图
        :param fetch_telemetry_callback: 异步回调，用于拉取设备最新遥测
        """
        total_attempts = self._max_retries + 1

        logger.info("")
        logger.info("🚀 ═══════════════════════════════════════════════")
        logger.info("🚀 ProactiveAgent 启动 | intent_id=%s", intent.intent_id)
        logger.info("🚀 semantic_goal=%s | max_attempts=%d", intent.semantic_goal, total_attempts)
        logger.info("🚀 ═══════════════════════════════════════════════")

        # ── Step A：Memory 提取 ──
        facts = self._retrieve_memory(intent)
        feedback_history = ""

        for attempt in range(1, total_attempts + 1):
            logger.info("")
            logger.info("── 第 %d/%d 次尝试 ──", attempt, total_attempts)

            # ── Plan 阶段 ──
            thing_model = await self._plan(intent, facts, feedback_history)
            if thing_model is None:
                logger.error("🧠 规划失败，终止循环")
                return

            # ── Execute 阶段 ──
            exec_ok = await self._execute(thing_model)
            if not exec_ok:
                logger.error("🫱 执行器层面报错，终止循环")
                return

            # ── Observe 阶段 ──
            if not intent.requires_feedback:
                logger.info("👀 该意图不要求反馈闭环，跳过观察阶段")
                logger.info("🎉 任务完成（无反馈模式）")
                return

            report = await self._observe(thing_model, fetch_telemetry_callback)

            if report["status"] == "success":
                logger.info("")
                logger.info("🎉 ═══════════════════════════════════════════════")
                logger.info("🎉 任务圆满闭环 | task_id=%s", thing_model.task_id)
                logger.info("🎉 ═══════════════════════════════════════════════")
                return

            # ── ReAct 纠错 ──
            if attempt < total_attempts:
                feedback_history = self._react(report, feedback_history, attempt)
            else:
                logger.error("")
                logger.error("❌ ═══════════════════════════════════════════════")
                logger.error("❌ 已耗尽全部 %d 次尝试，任务失败", total_attempts)
                logger.error("❌ 最后一次失败报告: %s", json.dumps(report, ensure_ascii=False))
                logger.error("❌ ═══════════════════════════════════════════════")

    # ──────────────── 各阶段实现 ────────────────

    def _retrieve_memory(self, intent: IntentData) -> str:
        """Step A：从知识库检索用户习惯事实"""
        logger.info("📚 Memory 提取 | goal=%s", intent.semantic_goal)
        facts = self._kb.query_habits(intent.semantic_goal)
        if facts:
            logger.info("📚 命中 %d 字符的用户习惯事实", len(facts))
        else:
            logger.info("📚 知识库无相关命中，大脑将自主决策")
        return facts

    async def _plan(
        self,
        intent: IntentData,
        facts: str,
        feedback_history: str,
    ) -> ThingModelData | None:
        """Plan 阶段：调用 LLM 生成物模型指令"""
        logger.info("🧠 Plan 阶段 — 正在调用大脑进行规划 ...")

        # 将用户习惯 + 历史失败教训合并注入
        combined_facts = facts
        if feedback_history:
            combined_facts += "\n\n## ⚠️ 历史失败教训（你必须参考并调整策略）\n" + feedback_history

        try:
            thing_model = await self._plan_fn(intent, facts=combined_facts)
        except Exception as exc:
            logger.error("🧠 LLM 调用异常: %s", exc, exc_info=True)
            return None

        logger.info(
            "🧠 Plan 产出 → target=%s, action=%s, params=%s",
            thing_model.target_device,
            thing_model.action,
            json.dumps(thing_model.parameters, ensure_ascii=False),
        )
        return thing_model

    async def _execute(self, thing_model: ThingModelData) -> bool:
        """Execute 阶段：将指令下发给设备"""
        logger.info("🫱 Execute 阶段 — 正在下发指令到设备 ...")
        result = await self._executor.execute(thing_model)

        if not result.get("success"):
            logger.error(
                "🫱 执行失败: %s",
                result.get("detail", "未知错误"),
            )
            return False

        logger.info("🫱 指令已成功下发")
        return True

    async def _observe(
        self,
        thing_model: ThingModelData,
        fetch_telemetry_callback: FetchTelemetryCallback,
    ) -> dict[str, Any]:
        """Observe 阶段：调用 FeedbackAgent 核验物理环境"""
        logger.info("👀 Observe 阶段 — 监工开始核验物理环境 ...")

        expectation_dict = thing_model.expectation.model_dump()

        report = await self._feedback.verify_execution(
            task_id=thing_model.task_id,
            expectation=expectation_dict,
            fetch_telemetry_callback=fetch_telemetry_callback,
        )

        if report["status"] == "success":
            logger.info("👀 监工报告: ✅ 环境状态已对齐")
        else:
            logger.warning("👀 监工报告: ❌ %s", report.get("reason", "未知"))
        return report

    def _react(
        self,
        report: dict[str, Any],
        prev_history: str,
        attempt: int,
    ) -> str:
        """ReAct 纠错：将失败 diff 封装为教训，追加到 feedback_history"""
        diff = report.get("diff", {})
        diff_text = json.dumps(diff, ensure_ascii=False, indent=2)

        lesson = (
            f"[第 {attempt} 次执行失败]\n"
            f"原因: {report.get('reason', '未知')}\n"
            f"差异详情:\n{diff_text}\n"
            f"要求: 你必须换一种策略重新规划，确保物理环境能真正改变。"
        )

        logger.warning("")
        logger.warning("💢 ═══════════════════════════════════════════════")
        logger.warning("💢 ReAct 触发 — 执行幻觉检测到！")
        logger.warning("💢 将失败教训注入大脑，启动重规划 ...")
        logger.warning("💢 diff: %s", diff_text)
        logger.warning("💢 ═══════════════════════════════════════════════")

        if prev_history:
            return prev_history + "\n\n" + lesson
        return lesson
