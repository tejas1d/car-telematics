"""What a message on the telemetry topic looks like, and the checks it must pass.

A message is one sensor reading as JSON. A real car doesn't know about trips, so messages
carry no trip id; the processor works out trips itself. `source_trip_id` is optional and only
used to check that the processor split trips correctly.
"""

from __future__ import annotations

import json
import math
from typing import Any

REQUIRED = ("vehicle_id", "ts_ms", "speed_mps")
NUMERIC = ("t_s", "speed_mps", "rpm", "throttle", "brake", "steering_deg", "accel_long_g",
           "accel_lat_g", "pos_x", "pos_y", "speed_limit_kph", "damage")

# Physical sanity limits. Anything outside is a sensor glitch or a bad message.
LIMITS = {
    "speed_mps": (0.0, 120.0),
    "rpm": (0.0, 12000.0),
    "throttle": (0.0, 1.0),
    "brake": (0.0, 1.0),
    "accel_long_g": (-60.0, 60.0),  # crashes can briefly reach tens of g
    "accel_lat_g": (-60.0, 60.0),
}
MIN_TS_MS = 1_577_836_800_000  # 2020-01-01
MAX_TS_MS = 4_102_444_800_000  # 2100-01-01


def encode(reading: dict[str, Any]) -> bytes:
    return json.dumps(reading, separators=(",", ":")).encode()


def decode(payload: bytes) -> dict[str, Any]:
    return json.loads(payload)


def validate(msg: Any) -> str | None:
    """Return None if the message is usable, otherwise a short reason why not."""
    if not isinstance(msg, dict):
        return "not a JSON object"
    for key in REQUIRED:
        if msg.get(key) is None:
            return f"missing {key}"
    if not isinstance(msg["vehicle_id"], str) or not msg["vehicle_id"]:
        return "bad vehicle_id"
    try:
        ts = int(msg["ts_ms"])
    except (TypeError, ValueError):
        return "bad ts_ms"
    if not MIN_TS_MS <= ts <= MAX_TS_MS:
        return "ts_ms out of range"
    for key in NUMERIC:
        value = msg.get(key)
        if value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            return f"bad {key}"
        lo_hi = LIMITS.get(key)
        if lo_hi and not lo_hi[0] <= value <= lo_hi[1]:
            return f"{key} out of range"
    return None
