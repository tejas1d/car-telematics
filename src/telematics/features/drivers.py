"""Driver table: sum up each driver's earlier trips, and record what happened on later ones.

An insurer prices next year from this year's driving. Here each driver's first
`PROFILE_TRIPS` trips are "this year" (the features) and the remaining trips are "next year"
(what the risk model tries to predict). Using different trips for the two also means a crash
can never leak into its own features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROFILE_TRIPS = 6

DRIVER_FEATURES = [
    "harsh_brake_per_100km", "harsh_accel_per_100km", "harsh_corner_per_100km",
    "harsh_brake_per_hour", "p99_lat_g", "max_brake_g", "overrev_share", "speeding_share",
    "idle_share", "jerk_rms", "avg_speed_kph", "night_share", "km_observed", "prior_crashes",
]


def _weighted(values: pd.Series, weights: pd.Series) -> float:
    ok = values.notna() & weights.notna()
    if not ok.any() or weights[ok].sum() == 0:
        return np.nan
    return float(np.average(values[ok], weights=weights[ok]))


def summarise(trips: pd.DataFrame) -> pd.Series:
    """One driver's trips -> one row of features (distance- or time-weighted)."""
    km = trips["distance_km"].sum()
    hours = trips["duration_s"].sum() / 3600
    per_100km = 100 / km if km > 0 else np.nan
    return pd.Series(
        {
            "harsh_brake_per_100km": trips["harsh_brake_count"].sum() * per_100km,
            "harsh_accel_per_100km": trips["harsh_accel_count"].sum() * per_100km,
            "harsh_corner_per_100km": trips["harsh_corner_count"].sum() * per_100km,
            "harsh_brake_per_hour": trips["harsh_brake_count"].sum() / hours if hours else np.nan,
            "p99_lat_g": _weighted(trips["p99_lat_g"], trips["duration_s"]),
            "max_brake_g": trips["max_brake_g"].max(),
            "overrev_share": _weighted(trips["overrev_share"], trips["duration_s"]),
            "speeding_share": _weighted(trips["speeding_share"], trips["duration_s"]),
            "idle_share": _weighted(trips["idle_share"], trips["duration_s"]),
            "jerk_rms": _weighted(trips["jerk_rms"], trips["duration_s"]),
            "avg_speed_kph": km / hours if hours else np.nan,
            "night_share": trips["night"].mean(),
            "km_observed": km,
            "prior_crashes": int(trips["crashed"].sum()),
            "n_trips": len(trips),
        }
    )


def driver_table(trip_feats: pd.DataFrame, profile_trips: int = PROFILE_TRIPS) -> pd.DataFrame:
    profile = trip_feats[trip_feats["trip_index"] < profile_trips]
    later = trip_feats[trip_feats["trip_index"] >= profile_trips]
    feats = profile.groupby("driver_id").apply(summarise, include_groups=False)
    labels = trip_feats.groupby("driver_id").agg(style=("style", "first"), source=("source", "first"))
    out = labels.join(feats, how="inner")
    if len(later):
        outcome = later.groupby("driver_id").agg(
            crash_next=("crashed", "any"),
            crashes_next=("crashed", "sum"),
            trips_next=("trip_id", "count"),
            km_next=("distance_km", "sum"),
        )
        out = out.join(outcome, how="left")
    # Ground truth that only the synthetic generator knows; never a model input.
    if trip_feats["true_crash_prob"].notna().any():
        out["true_risk_per_trip"] = trip_feats.groupby("driver_id")["true_crash_prob"].mean()
    return out.reset_index()
