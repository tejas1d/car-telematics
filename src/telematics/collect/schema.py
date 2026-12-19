"""One shared format for every trip, wherever it came from.

BeamNG trips and synthetic trips are written with exactly these columns, so every later stage
(streaming, features, risk, pricing) works on either without changes.

Two tables:
- telemetry: one row per sensor reading (about 20 per second)
- trips: one row per trip, with its label (driving style) and what happened (crash or not)
"""

from __future__ import annotations

import pyarrow as pa

SAMPLE_HZ = 20

TELEMETRY_SCHEMA = pa.schema(
    [
        ("trip_id", pa.string()),
        ("driver_id", pa.string()),
        ("vehicle_id", pa.string()),
        ("ts", pa.timestamp("ms", tz="UTC")),  # wall-clock time of the reading
        ("t_s", pa.float32()),  # seconds since the trip started
        ("speed_mps", pa.float32()),  # wheel speed, metres per second
        ("rpm", pa.float32()),  # engine speed
        ("gear", pa.int8()),  # 0 = neutral/park, -1 = reverse
        ("throttle", pa.float32()),  # pedal, 0..1
        ("brake", pa.float32()),  # pedal, 0..1
        ("steering_deg", pa.float32()),  # steering wheel angle, degrees
        ("accel_long_g", pa.float32()),  # forward(+)/backward(-) acceleration in g
        ("accel_lat_g", pa.float32()),  # sideways acceleration in g (sign = direction)
        ("pos_x", pa.float32()),  # metres, map coordinates
        ("pos_y", pa.float32()),
        ("speed_limit_kph", pa.float32()),  # null when unknown (BeamNG doesn't give it)
        ("damage", pa.float32()),  # cumulative damage, starts at 0
    ]
)

TRIP_SCHEMA = pa.schema(
    [
        ("trip_id", pa.string()),
        ("driver_id", pa.string()),
        ("vehicle_id", pa.string()),
        ("source", pa.string()),  # "synthetic" or "beamng"
        ("style", pa.string()),  # label: calm / normal / aggressive
        ("trip_index", pa.int16()),  # 0, 1, 2 ... per driver, in time order
        ("start_ts", pa.timestamp("ms", tz="UTC")),
        ("duration_s", pa.float32()),
        ("distance_km", pa.float32()),
        ("night", pa.bool_()),
        ("crashed", pa.bool_()),
        ("crash_t_s", pa.float32()),  # null if no crash
        # Ground truth only the synthetic generator knows: the chance this trip had of ending
        # in a crash, given how it was driven. Null for BeamNG trips. Never used as a feature.
        ("true_crash_prob", pa.float32()),
    ]
)

STYLES = ("calm", "normal", "aggressive")


def validate_columns(columns, schema: pa.Schema = TELEMETRY_SCHEMA) -> list[str]:
    """Return the names of required columns that are missing (empty list = all present)."""
    have = set(columns)
    return [name for name in schema.names if name not in have]
