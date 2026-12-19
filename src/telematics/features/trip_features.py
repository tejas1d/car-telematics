"""Features for one trip: what an insurer would want to know about how it was driven.

Limits (see docs/stage-3-design.md for why these values):
- harsh braking:      forward acceleration below -0.30 g
- harsh acceleration: forward acceleration above +0.25 g
- harsh cornering:    sideways acceleration beyond 0.40 g either way
An event only counts if it lasts at least 0.5 s, so a single noisy reading doesn't count.
Counts are per 100 km so long and short trips can be compared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..carsim import default_car
from ..collect.schema import SAMPLE_HZ

HARSH_BRAKE_G = -0.30
HARSH_ACCEL_G = 0.25
HARSH_CORNER_G = 0.40
MIN_EVENT_S = 0.5
OVERREV_SHARE_OF_REDLINE = 0.90
SPEEDING_MARGIN = 0.10  # more than 10% over the limit
MOVING_MPS = 0.5
CRASH_CUTOFF_S = 2.0  # ignore the last 2 s before a crash (the crash itself isn't "driving style")

FEATURES = [
    "duration_s", "distance_km", "avg_speed_kph", "max_speed_kph",
    "harsh_brake_per_100km", "harsh_accel_per_100km", "harsh_corner_per_100km",
    "harsh_brake_per_hour", "p99_lat_g", "max_brake_g", "overrev_share", "speeding_share",
    "idle_share", "jerk_rms",
]


def count_events(flag: np.ndarray, min_samples: int) -> int:
    """Number of runs of True that last at least `min_samples` readings."""
    if flag.size == 0:
        return 0
    padded = np.concatenate([[False], flag, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, ends = edges[0::2], edges[1::2]
    return int(np.sum(ends - starts >= min_samples))


def trip_features(trip: pd.DataFrame, crash_t_s: float | None = None,
                  redline_rpm: float | None = None) -> dict:
    """Features for one trip's readings (any order; sorted here)."""
    trip = trip.sort_values("t_s")
    if crash_t_s is not None and not np.isnan(crash_t_s):
        trip = trip[trip["t_s"] < crash_t_s - CRASH_CUTOFF_S]
    redline = redline_rpm or default_car().redline_rpm
    t = trip["t_s"].to_numpy(dtype=float)
    v = trip["speed_mps"].to_numpy(dtype=float)
    lon = trip["accel_long_g"].to_numpy(dtype=float)
    lat = trip["accel_lat_g"].to_numpy(dtype=float)
    rpm = trip["rpm"].to_numpy(dtype=float)
    limit_kph = trip["speed_limit_kph"].to_numpy(dtype=float)
    n = len(trip)
    if n < 2:
        return {name: np.nan for name in FEATURES} | {"n_readings": n}

    dt = 1.0 / SAMPLE_HZ
    duration_s = float(t[-1] - t[0] + dt)
    distance_km = float(np.sum(v) * dt / 1000)
    per_100km = 100.0 / distance_km if distance_km > 0.05 else np.nan
    min_samples = int(MIN_EVENT_S * SAMPLE_HZ)
    brakes = count_events(lon < HARSH_BRAKE_G, min_samples)
    accels = count_events(lon > HARSH_ACCEL_G, min_samples)
    corners = count_events(np.abs(lat) > HARSH_CORNER_G, min_samples)

    moving = v > MOVING_MPS
    if np.isnan(limit_kph).all():
        speeding_share = np.nan
    else:
        over = (v * 3.6 > limit_kph * (1 + SPEEDING_MARGIN)) & moving
        speeding_share = float(over.sum() / max(moving.sum(), 1))

    smooth = pd.Series(lon).rolling(5, center=True, min_periods=1).mean().to_numpy()
    jerk = np.diff(smooth) * 9.81 / dt  # m/s^3
    jerk_moving = jerk[moving[1:]]
    return {
        "n_readings": n,
        "duration_s": duration_s,
        "distance_km": distance_km,
        "avg_speed_kph": float(distance_km / (duration_s / 3600)) if duration_s > 0 else np.nan,
        "max_speed_kph": float(v.max() * 3.6),
        "harsh_brake_per_100km": brakes * per_100km,
        "harsh_accel_per_100km": accels * per_100km,
        "harsh_corner_per_100km": corners * per_100km,
        "harsh_brake_per_hour": brakes / (duration_s / 3600),
        "harsh_brake_count": brakes,
        "harsh_accel_count": accels,
        "harsh_corner_count": corners,
        "p99_lat_g": float(np.quantile(np.abs(lat[moving]), 0.99)) if moving.any() else 0.0,
        "max_brake_g": float(-lon.min()),
        "overrev_share": float(np.mean(rpm > OVERREV_SHARE_OF_REDLINE * redline)),
        "speeding_share": speeding_share,
        "idle_share": float(np.mean((~moving) & (rpm > 0))),
        "jerk_rms": float(np.sqrt(np.mean(jerk_moving**2))) if jerk_moving.size else 0.0,
    }


def features_for_trips(telemetry: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """Features for every trip in a telemetry frame, joined to the trip table's labels."""
    crash_t = trips.set_index("trip_id")["crash_t_s"]
    rows = []
    for trip_id, group in telemetry.groupby("trip_id", sort=False):
        row = trip_features(group, crash_t.get(trip_id, np.nan))
        row["trip_id"] = trip_id
        rows.append(row)
    feats = pd.DataFrame(rows)
    keep = ["trip_id", "driver_id", "source", "style", "trip_index", "start_ts", "night",
            "crashed", "crash_t_s", "true_crash_prob"]
    return trips[keep].merge(feats, on="trip_id", how="inner")
