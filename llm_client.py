"""
本地大模型调用中枢 (llm_client.py)
====================================
通过 Ollama REST API 调用部署在本地 RTX 3090 上的 qwen2.5:14b，
将结构化意图 (IntentData) 转译为物模型下发指令 (ThingModelData)。
所有网络请求均为异步 (httpx)，响应经 Pydantic 强类型校验。
"""

from __future__ import annotations

import json
import logging

import httpx

from schemas import IntentData, ThingModelData

logger = logging.getLogger(__name__)

# ────────────────────────── 默认配置 ──────────────────────────

OLLAMA_API_URL: str = "http://localhost:11434/api/generate"
OLLAMA_MODEL: str = "qwen2.5:14b"
REQUEST_TIMEOUT: float = 120.0  # 本地 14B 模型生成可能较慢，预留充足超时

# ────────────────────────── System Prompt ──────────────────────────

SYSTEM_PROMPT: str = """你是一个智能家居系统中的 Decision Planner Agent。
你的职责是：接收一条结构化的用户/传感器意图 (IntentData)，然后输出一条严格匹配 ThingModelData 结构的 JSON 指令，用于下发给目标设备。

## ThingModelData 结构要求（你必须严格遵循）

{
  "task_id":        "<string, 与输入的 intent_id 保持一致>",
  "target_device":  "<string, 推断出应该控制的设备 ID>",
  "action":         "<string, 如 set_state>",
  "parameters":     { "<动作参数，如 power / mode / temperature>" },
  "expectation": {
    "check_delay_seconds": <int, 执行后多少秒校验>,
    "expected_telemetry":  { "<预期设备回报值>" }
  }
}

## 规则
1. 只输出纯 JSON，不要输出任何多余文字。
2. task_id 必须等于输入中的 intent_id。
3. 根据 semantic_goal 和 context_vars 合理推断 target_device、action 和 parameters。
4. expectation.check_delay_seconds 根据设备类型合理设置（空调建议 30-60 秒）。
5. expected_telemetry 应与 parameters 语义一致。
6. 如果下方提供了"用户习惯事实"，请优先遵循其中的具体偏好设定。
"""

# 当知识库检索到用户习惯时，拼接到 System Prompt 末尾的模板
FACTS_INJECTION_TEMPLATE: str = """

## 用户习惯事实（请优先遵循）
{facts}
"""


# ────────────────────────── 核心调用方法 ──────────────────────────


async def generate_thing_model(
    intent: IntentData,
    facts: str = "",
) -> ThingModelData:
    """
    将 IntentData 发送给本地 Ollama 大模型，
    获取 ThingModelData 格式的设备控制指令。

    :param intent: 结构化意图对象
    :param facts:  从知识库检索到的用户习惯事实（可选），
                   非空时会注入到 System Prompt 中指导决策
    :return: 经 Pydantic 校验的物模型指令
    :raises httpx.HTTPStatusError: Ollama 返回非 2xx
    :raises pydantic.ValidationError: 模型输出不符合 ThingModelData 结构
    """
    # 动态拼接 System Prompt：基础指令 + 可选的用户习惯事实
    system_prompt = SYSTEM_PROMPT
    if facts:
        system_prompt += FACTS_INJECTION_TEMPLATE.format(facts=facts)
        logger.info("已注入用户习惯事实 (%d 字符)", len(facts))

    user_message = (
        "请根据以下 IntentData 生成对应的 ThingModelData JSON：\n"
        f"{intent.model_dump_json(indent=2)}"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": user_message,
        "system": system_prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
        },
    }

    logger.info(">>> 向 Ollama 发送推理请求 | 模型: %s", OLLAMA_MODEL)
    logger.debug("请求体:\n%s", json.dumps(payload, ensure_ascii=False, indent=2))

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()

    result = response.json()
    raw_text: str = result.get("response", "")

    logger.info("<<< Ollama 原始返回:\n%s", raw_text)

    # 使用 Pydantic v2 的 model_validate_json 进行强类型解析
    thing_model = ThingModelData.model_validate_json(raw_text)

    logger.info("✔ ThingModelData 校验通过 | task_id=%s", thing_model.task_id)
    return thing_model
