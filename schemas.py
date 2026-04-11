"""
核心数据契约层 (schemas.py)
===========================
定义 MAS 智能家居系统中三大数据流转模型：
  - TelemetryData   : 设备上行遥测
  - IntentData       : 结构化意图（来自语音/文本/传感器）
  - ThingModelData   : 物模型下发指令
所有模型均通过 Pydantic v2 进行强类型校验，确保跨 Agent 通信零歧义。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ──────────────────────────── 上行遥测数据 ────────────────────────────


class DeviceSource(BaseModel):
    """设备来源描述"""
    device_id: str = Field(..., description="设备唯一标识")
    protocol: str = Field(..., description="通信协议，如 zigbee / mqtt / ble")


class TelemetryData(BaseModel):
    """
    上行遥测数据
    由传感器或终端设备周期性 / 事件性上报，
    经边缘网关统一封装后流入 MAS。
    """
    event_id: str = Field(..., description="事件唯一 ID（UUID 推荐）")
    timestamp: int = Field(..., description="Unix 时间戳（秒级）")
    source: DeviceSource = Field(..., description="上报设备来源信息")
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="传感器原始数据，如 {'temperature': 28.5, 'humidity': 65}",
    )


# ──────────────────────────── 结构化意图 ────────────────────────────


class IntentData(BaseModel):
    """
    结构化意图
    由 NLU Agent 或规则引擎解析后生成，
    代表用户或系统对家居状态的一次期望变更。
    """
    intent_id: str = Field(..., description="意图唯一 ID")
    source_type: Literal["user_voice", "user_text", "sensor_trigger"] = Field(
        ..., description="意图来源类型",
    )
    priority: str = Field(
        default="normal",
        description="优先级：high / normal / low",
    )
    semantic_goal: str = Field(
        ..., description="高层语义目标，如 bedroom_cooling",
    )
    context_vars: dict[str, Any] = Field(
        default_factory=dict,
        description="上下文变量，如 {'current_temp': 28.5, 'target_temp': 25.0}",
    )
    requires_feedback: bool = Field(
        default=True,
        description="是否需要反馈闭环核验（执行后回查设备状态）",
    )


# ──────────────────────────── 物模型下发指令 ────────────────────────────


class Expectation(BaseModel):
    """执行后的预期状态，用于闭环校验"""
    check_delay_seconds: int = Field(
        ..., description="执行后等待多少秒再校验",
    )
    expected_telemetry: dict[str, Any] = Field(
        ..., description="预期的遥测回报值，如 {'power': 'on', 'temperature': 25}",
    )


class ThingModelData(BaseModel):
    """
    物模型下发指令
    Decision Planner Agent 根据 IntentData 生成，
    经 Executor Agent 下发至目标设备。
    """
    task_id: str = Field(..., description="任务 ID，通常对应 intent_id")
    target_device: str = Field(..., description="目标设备 ID")
    action: str = Field(..., description="执行动作，如 set_state / toggle")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="动作参数，如 {'power': 'on', 'mode': 'cool', 'temperature': 25}",
    )
    expectation: Expectation = Field(
        ..., description="预期状态，用于闭环核验",
    )
