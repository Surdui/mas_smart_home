"""
事件守护进程 · 抗压测试 (test_daemon.py)
==========================================
模拟一次"物理级 DDoS"：10 条遥测在极短时间内涌入 EventDaemon，
验证三级漏斗（阈值 → 防抖 → 冷却）能否将有效意图精确收敛为 2 条。

预期结果：
  ┌─────┬───────┬────────────────────────────────────────────┬──────────┐
  │  #  │ 温度  │ 原因                                       │ 期望结果 │
  ├─────┼───────┼────────────────────────────────────────────┼──────────┤
  │  0  │ 27.5  │ 低于 28.0 阈值                             │ None     │
  │  1  │ 28.2  │ 超阈值，无冷却，首次触发                   │ Intent ✔ │
  │  2  │ 28.3  │ 冷却期 (300s) 内                           │ None     │
  │  3  │ 28.5  │ 冷却期内                                   │ None     │
  │  4  │ 28.1  │ 冷却期内                                   │ None     │
  │  5  │ 29.0  │ 冷却期内                                   │ None     │
  │  6  │ 28.4  │ 冷却期内                                   │ None     │
  │  7  │ 27.8  │ 冷却期内 + 低于阈值                        │ None     │
  │  8  │ 28.6  │ 冷却期内                                   │ None     │
  │  9  │ 28.8  │ 冷却结束(+305s)，Δ=0.6>0.5，二次触发      │ Intent ✔ │
  └─────┴───────┴────────────────────────────────────────────┴──────────┘
"""

from __future__ import annotations

import logging
import uuid

from schemas import TelemetryData, DeviceSource
from event_daemon import EventDaemon

# ────────────────────────── 日志配置 ──────────────────────────

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_daemon")

# ────────────────────────── 测试数据 ──────────────────────────

BASE_TS = 1_700_000_000  # 模拟起始时间戳

DEVICE_ID = "bedroom_sensor_01"
PROTOCOL = "zigbee"

# (相对于 BASE_TS 的偏移秒数, 温度值)
RAW_EVENTS: list[tuple[int, float]] = [
    (0,   27.5),   # #0  低于阈值
    (2,   28.2),   # #1  首次触发 ✔
    (4,   28.3),   # #2  冷却期内
    (6,   28.5),   # #3  冷却期内
    (8,   28.1),   # #4  冷却期内
    (10,  29.0),   # #5  冷却期内
    (12,  28.4),   # #6  冷却期内
    (14,  27.8),   # #7  冷却期内 + 低于阈值
    (16,  28.6),   # #8  冷却期内
    (305, 28.8),   # #9  冷却结束，Δ=0.6 > 0.5 ✔
]


def _make_telemetry(offset_seconds: int, temperature: float) -> TelemetryData:
    return TelemetryData(
        event_id=str(uuid.uuid4()),
        timestamp=BASE_TS + offset_seconds,
        source=DeviceSource(device_id=DEVICE_ID, protocol=PROTOCOL),
        payload={"temperature": temperature, "humidity": 65},
    )


# ────────────────────────── 主测试流程 ──────────────────────────


def main() -> None:
    logger.info("=" * 64)
    logger.info("EventDaemon 抗压测试 · 开始")
    logger.info("=" * 64)

    daemon = EventDaemon(
        temp_threshold=28.0,
        temp_delta=0.5,
        cooldown_seconds=300,
        default_target_temp=25.0,
    )

    generated_intents: list = []

    for idx, (offset, temp) in enumerate(RAW_EVENTS):
        telemetry = _make_telemetry(offset, temp)
        result = daemon.process_telemetry(telemetry)

        status = "→ Intent ✔" if result is not None else "→ None (拦截)"
        logger.info(
            "[#%d] ts=+%4ds | temp=%4.1f | %s",
            idx, offset, temp, status,
        )
        if result is not None:
            print(result.model_dump_json(indent=2))
            generated_intents.append(result)

    # ────────────────── 断言 ──────────────────
    logger.info("-" * 64)
    logger.info("共处理 %d 条遥测，生成 %d 条意图", len(RAW_EVENTS), len(generated_intents))

    assert len(generated_intents) == 2, (
        f"期望生成 2 条 IntentData，实际生成了 {len(generated_intents)} 条！"
    )

    # 两条意图的语义目标均应为 bedroom_cooling
    for intent in generated_intents:
        assert intent.semantic_goal == "bedroom_cooling"
        assert intent.source_type == "sensor_trigger"
        assert intent.priority == "high"

    logger.info("✔ 全部断言通过！三级漏斗工作正常。")
    logger.info("=" * 64)


if __name__ == "__main__":
    main()
