"""
插拔式本地设备技能库 (skill_registry.py)
==========================================
通过装饰器模式将本地设备控制函数注册为"技能"，
ExecutionAgent 可根据 device_id 自动查找并分发。

使用方式::

    from skill_registry import skill, get_registry

    @skill("bedroom_ac_01")
    async def handle_bedroom_ac(action: str, params: dict) -> dict:
        # 实际控制逻辑（HTTP / MQTT / 红外 ...）
        return {"ack": True}

    # 注入到 ExecutionAgent
    executor = ExecutionAgent(registry=get_registry())

设计特点：
  - 装饰器零侵入：业务函数只需加一行 @skill 即可接入系统。
  - 多设备 ID 绑定：同一个处理器可通过 @skill("id_a", "id_b") 绑定多个设备。
  - 懒发现：只要模块被 import，技能就自动注册到全局表中。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# 技能处理器签名（与 ExecutionAgent.DeviceHandler 一致）
SkillHandler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

# 全局技能注册表（模块级单例）
_REGISTRY: dict[str, SkillHandler] = {}


# ────────────────────── 装饰器 ──────────────────────


def skill(*device_ids: str) -> Callable[[SkillHandler], SkillHandler]:
    """
    装饰器：将一个异步函数注册为指定 device_id 的技能处理器。

    支持同时绑定多个设备 ID::

        @skill("bedroom_ac_01", "bedroom_ac_02")
        async def handle_ac(action, params):
            ...

    :param device_ids: 一个或多个设备 ID
    """
    def decorator(fn: SkillHandler) -> SkillHandler:
        for did in device_ids:
            if did in _REGISTRY:
                logger.warning(
                    "设备 '%s' 的技能处理器被覆盖: %s → %s",
                    did, _REGISTRY[did].__name__, fn.__name__,
                )
            _REGISTRY[did] = fn
            logger.info("已注册技能: %s → %s()", did, fn.__name__)
        return fn
    return decorator


# ────────────────────── 查询接口 ──────────────────────


def get_registry() -> dict[str, SkillHandler]:
    """返回当前全局技能注册表的浅拷贝（防止外部意外修改）"""
    return dict(_REGISTRY)


def get_handler(device_id: str) -> SkillHandler | None:
    """按 device_id 查找已注册的技能处理器"""
    return _REGISTRY.get(device_id)


def list_skills() -> list[str]:
    """列出所有已注册的设备 ID"""
    return list(_REGISTRY.keys())


def clear_registry() -> None:
    """清空注册表（主要用于测试隔离）"""
    _REGISTRY.clear()
