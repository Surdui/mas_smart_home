"""
事件守护进程 (event_daemon.py)
==============================
将高频、杂乱的设备遥测数据流，通过「阈值判断 → 滑动防抖 → 绝对冷却」三级漏斗，
收敛为低频、高价值的结构化意图 (IntentData)。

设计要点：
  - 纯内存状态管理（MVP 阶段），后续可平滑迁移至 Redis。
  - 所有判定参数均可通过构造函数注入，方便单元测试与多场景复用。
  - process_telemetry 为同步方法，适合被上层 asyncio 事件循环直接调用。
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from schemas import IntentData, TelemetryData

logger = logging.getLogger(__name__)

# ────────────────────── 内部状态记录结构 ──────────────────────


@dataclass
class _DeviceSnapshot:
    """单个设备在守护进程中的运行时快照"""
    latest_payload: dict = field(default_factory=dict)
    # 上一次成功触发 Intent 时的温度值（用于防抖的变化量基准）
    last_trigger_temp: float | None = None
    # 上一次成功触发 Intent 的 Unix 时间戳（用于冷却计时）
    last_trigger_ts: int | None = None


# ────────────────────── EventDaemon 主类 ──────────────────────


class EventDaemon:
    """
    遥测事件守护进程

    三级过滤漏斗：
      1. **阈值门限** — 仅当传感器读数超过预设阈值时才进入后续判定。
      2. **滑动防抖** — 当前值与上一次触发值之差必须大于 delta 阈值，
         防止读数在阈值附近来回横跳导致重复触发。
      3. **绝对冷却** — 同一设备在冷却窗口内不再生成任何相同语义的意图。
    """

    def __init__(
        self,
        *,
        temp_threshold: float = 28.0,
        temp_delta: float = 0.5,
        cooldown_seconds: int = 300,
        default_target_temp: float = 25.0,
    ) -> None:
        """
        :param temp_threshold: 温度触发门限（高于此值才可能产生降温意图）
        :param temp_delta:     防抖变化量，当前温度与上次触发温度之差须 > 此值
        :param cooldown_seconds: 同设备同意图的绝对冷却期（秒）
        :param default_target_temp: 降温意图的默认目标温度
        """
        self._temp_threshold = temp_threshold
        self._temp_delta = temp_delta
        self._cooldown_seconds = cooldown_seconds
        self._default_target_temp = default_target_temp

        # 按 device_id 隔离的运行时快照
        self._snapshots: dict[str, _DeviceSnapshot] = {}

    # ──────────────── 私有工具方法 ────────────────

    def _get_snapshot(self, device_id: str) -> _DeviceSnapshot:
        """懒初始化：首次见到的设备自动创建空快照"""
        if device_id not in self._snapshots:
            self._snapshots[device_id] = _DeviceSnapshot()
        return self._snapshots[device_id]

    def _is_in_cooldown(self, snapshot: _DeviceSnapshot, now_ts: int) -> bool:
        if snapshot.last_trigger_ts is None:
            return False
        return (now_ts - snapshot.last_trigger_ts) < self._cooldown_seconds

    def _is_delta_too_small(self, snapshot: _DeviceSnapshot, current_temp: float) -> bool:
        """防抖：与上次触发温度之差是否不够大"""
        if snapshot.last_trigger_temp is None:
            return False
        return abs(current_temp - snapshot.last_trigger_temp) <= self._temp_delta

    def _build_intent(
        self,
        device_id: str,
        current_temp: float,
    ) -> IntentData:
        return IntentData(
            intent_id=str(uuid.uuid4()),
            source_type="sensor_trigger",
            priority="high",
            semantic_goal="bedroom_cooling",
            context_vars={
                "current_temp": current_temp,
                "target_temp": self._default_target_temp,
                "room": "bedroom",
                "device_hint": device_id,
            },
            requires_feedback=True,
        )

    # ──────────────── 核心公开方法 ────────────────

    def process_telemetry(self, telemetry: TelemetryData) -> IntentData | None:
        """
        接收一条遥测数据，经三级漏斗判定后，
        返回 IntentData（需要行动）或 None（静默丢弃）。
        """
        device_id: str = telemetry.source.device_id
        snapshot = self._get_snapshot(device_id)

        # ── 逻辑 1：无条件更新设备最新状态 ──
        snapshot.latest_payload.update(telemetry.payload)

        temperature: float | None = telemetry.payload.get("temperature")
        if temperature is None:
            logger.debug("[%s] payload 中无温度字段，跳过", device_id)
            return None

        # ── 逻辑 2：阈值门限 ──
        if temperature <= self._temp_threshold:
            logger.debug(
                "[%s] 温度 %.1f ≤ 阈值 %.1f，未达触发条件",
                device_id, temperature, self._temp_threshold,
            )
            return None

        # ── 逻辑 3：滑动防抖（变化量判定） ──
        if self._is_delta_too_small(snapshot, temperature):
            logger.debug(
                "[%s] 温度 %.1f 与上次触发值 %.1f 差值 ≤ %.1f，防抖拦截",
                device_id, temperature, snapshot.last_trigger_temp, self._temp_delta,
            )
            return None

        # ── 逻辑 4：绝对冷却期 ──
        if self._is_in_cooldown(snapshot, telemetry.timestamp):
            logger.debug(
                "[%s] 仍在 %d 秒冷却期内（上次触发: %d, 当前: %d），静默丢弃",
                device_id, self._cooldown_seconds,
                snapshot.last_trigger_ts, telemetry.timestamp,
            )
            return None

        # ── 全部通过 → 生成意图并刷新触发基准 ──
        snapshot.last_trigger_temp = temperature
        snapshot.last_trigger_ts = telemetry.timestamp

        intent = self._build_intent(device_id, temperature)
        logger.info(
            "[%s] ✔ 生成意图 | temp=%.1f | intent_id=%s",
            device_id, temperature, intent.intent_id,
        )
        return intent
