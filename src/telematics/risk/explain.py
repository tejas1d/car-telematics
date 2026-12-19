"""Plain-language reasons behind a score."""

from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = {
    "harsh_brake_per_100km": ("harsh braking", "{:.0f} per 100 km"),
    "harsh_accel_per_100km": ("harsh acceleration", "{:.0f} per 100 km"),
    "harsh_corner_per_100km": ("harsh cornering", "{:.0f} per 100 km"),
    "harsh_brake_per_hour": ("harsh braking", "{:.1f} per hour"),
    "p99_lat_g": ("cornering force", "{:.2f} g in the hardest corners"),
    "max_brake_g": ("hardest stop", "{:.2f} g"),
    "overrev_share": ("over-revving", "{:.1%} of the time"),
    "speeding_share": ("speeding", "{:.0%} of moving time over the limit"),
    "idle_share": ("idling", "{:.0%} of the time"),
    "jerk_rms": ("jerky driving", "{:.2f} m/s³"),
    "avg_speed_kph": ("average speed", "{:.0f} km/h"),
    "night_share": ("night driving", "{:.0%} of trips"),
    "km_observed": ("distance observed", "{:.1f} km"),
    "prior_crashes": ("earlier crashes", "{:.0f}"),
}


def reasons(contrib: pd.Series, values: pd.Series, reference: pd.Series, top: int = 3,
            min_push: float = 0.05) -> list[str]:
    """The `top` features pushing this driver's risk up most, in words.

    contrib: each feature's contribution (SHAP value or weight x z); values: this driver's
    feature values; reference: typical (median) values to compare against. Pushes smaller than
    `min_push` (in log-odds) are too small to be worth saying.
    """
    ups = contrib[contrib > min_push].sort_values(ascending=False)
    out, said = [], set()
    for feature in ups.index:
        name, fmt = LABELS.get(feature, (feature, "{}"))
        if name in said or len(out) >= top:
            continue
        said.add(name)
        value, typical = values.get(feature), reference.get(feature)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        out.append(f"{name}: {fmt.format(value)} (typical driver: {fmt.format(typical)})")
    if not out:
        out.append("no feature pushes the risk above average")
    return out
