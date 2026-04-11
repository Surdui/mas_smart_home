"""
全链路连通测试 (main_test.py)
==============================
模拟完整数据流：
  卧室温度过高 → 意图生成 → 知识库检索用户习惯 → LLM 决策 → 物模型指令

验证本地 RTX 3090 + Ollama + qwen2.5:14b + MiniRAG 知识库
能否将意图精准转化为遵循用户偏好的标准物模型 JSON。
"""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid

from schemas import IntentData
from knowledge_base import KnowledgeBase
from llm_client import generate_thing_model

# ────────────────────────── 日志配置 ──────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main_test")


# ────────────────────────── 构造模拟意图 ──────────────────────────


def build_mock_intent() -> IntentData:
    """
    模拟场景：卧室温度传感器上报 28.5°C，触发自动降温规则，
    目标温度 25.0°C。
    """
    return IntentData(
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


# ────────────────────────── 主流程 ──────────────────────────


async def main() -> None:
    logger.info("=" * 60)
    logger.info("MAS 智能家居 · 全链路连通测试 (含知识库)")
    logger.info("=" * 60)

    # 1. 初始化知识库并加载本地文件
    kb = KnowledgeBase(knowledge_dir="knowledge")
    kb.load_local_files()

    # 2. 构造模拟意图
    intent = build_mock_intent()
    logger.info("[INPUT] IntentData ↓")
    print(intent.model_dump_json(indent=2))

    # 3. 根据意图的语义目标，检索用户习惯事实
    facts = kb.query_habits(intent.semantic_goal)
    if facts:
        logger.info("[FACTS] 知识库命中 ↓")
        print(facts)
    else:
        logger.info("[FACTS] 知识库无相关命中，LLM 将自主决策")

    # 4. 调用本地大模型进行决策（注入知识库事实）
    logger.info("正在调用本地 LLM 进行 Intent → ThingModel 转译 ...")
    try:
        thing_model = await generate_thing_model(intent, facts=facts)
    except Exception as exc:
        logger.error("调用失败: %s", exc, exc_info=True)
        sys.exit(1)

    # 5. 输出物模型指令
    logger.info("[OUTPUT] ThingModelData ↓")
    print(thing_model.model_dump_json(indent=2))

    # 6. 校验断言
    assert thing_model.task_id == intent.intent_id, (
        f"task_id 不匹配! 期望 {intent.intent_id}，实际 {thing_model.task_id}"
    )
    logger.info("✔ task_id 一致性校验通过")

    # 检查 LLM 是否遵循了知识库中"设定为 25 度冷气模式"的偏好
    params = thing_model.parameters
    if params.get("temperature") == 25 or params.get("temperature") == 25.0:
        logger.info("✔ LLM 遵循了知识库偏好：温度设定为 25 度")
    else:
        logger.warning(
            "⚠ LLM 温度设定为 %s，知识库建议 25 度，请人工确认",
            params.get("temperature"),
        )

    if params.get("mode") in ("cool", "cooling", "冷气"):
        logger.info("✔ LLM 遵循了知识库偏好：冷气模式")
    else:
        logger.warning(
            "⚠ LLM 模式为 '%s'，知识库建议冷气模式，请人工确认",
            params.get("mode"),
        )

    logger.info("=" * 60)
    logger.info("全链路测试完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
