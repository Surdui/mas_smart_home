"""
设备执行 Agent (execution_agent.py)
====================================
接收 ThingModelData 物模型指令，通过设备注册表 (registry)
查找对应的下发处理器，完成对物理设备的实际控制。

MVP 阶段：处理器为异步回调函数，生产环境可替换为 MQTT/Zigbee 桥接。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from schemas import ThingModelData

logger = logging.getLogger(__name__)

# 设备处理器签名：接收 (action, parameters) → 返回执行结果 dict
DeviceHandler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class ExecutionAgent:
    """
    设备执行器

    通过 registry 将 target_device 映射到具体的异步处理器，
    实现指令分发。找不到处理器时回退到默认 handler。
    """

    def __init__(
        self,
        registry: dict[str, DeviceHandler] | None = None,
        *,
        default_handler: DeviceHandler | None = None,
    ) -> None:
        self._registry: dict[str, DeviceHandler] = registry or {}
        self._default_handler = default_handler

    def register(self, device_id: str, handler: DeviceHandler) -> None:
        self._registry[device_id] = handler

    async def execute(self, thing_model: ThingModelData) -> dict[str, Any]:
        """
        根据 thing_model.target_device 查找处理器并执行。

        :return: {"success": bool, "detail": ...}
        """
        device = thing_model.target_device
        handler = self._registry.get(device, self._default_handler)

        if handler is None:
            logger.error("🫱 设备 '%s' 未注册且无默认处理器", device)
            return {"success": False, "detail": f"设备 {device} 未注册"}

        logger.info(
            "🫱 下发指令 → %s | action=%s | params=%s",
            device, thing_model.action, thing_model.parameters,
        )

        try:
            result = await handler(thing_model.action, thing_model.parameters)
            logger.info("🫱 执行结果 → %s", result)
            return {"success": True, "detail": result}
        except Exception as exc:
            logger.error("🫱 执行异常 → %s: %s", type(exc).__name__, exc)
            return {"success": False, "detail": str(exc)}
