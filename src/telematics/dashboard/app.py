"""Stage 6 dashboard: live pit wall, driver report card, insurer view.

Run:  streamlit run src/telematics/dashboard/app.py

Paths can be changed with environment variables (see PATHS below), which is how the tests point
it at small test data.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

PATHS = {
    "raw": os.environ.get("DASH_RAW", "data/raw/synthetic_fleet"),
    "trip_features": os.environ.get("DASH_TRIP_FEATURES", "data/processed/fleet_trip_features.parquet"),
    "pricing": os.environ.get("DASH_PRICING", "reports/stage5_pricing.json"),
    "premiums": os.environ.get("DASH_PREMIUMS", "reports/stage5_fleet_premiums.csv"),
    "model": os.environ.get("MODEL_PATH", "models/risk_model.joblib"),
}
SYNTHETIC_NOTE = ("All data here is synthetic: simulated drivers and made-up claim costs. "
                  "It shows the pipeline working, not real-world risk.")
STYLE_COLORS = alt.Scale(domain=["calm", "normal", "aggressive"], range=["#2da44e", "#bf8700", "#cf222e"])


# ----------------------------------------------------------------------------- data


@st.cache_data
def load_trip_features(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data
def load_trip(raw: str, trip_id: str) -> pd.DataFrame:
    from telematics.collect.io import read_telemetry

    return read_telemetry(f"{raw}/telemetry", trip_ids=[trip_id]).sort_values("t_s")


@st.cache_resource
def load_scorer(path: str):
    from telematics.pricing.scorer import Scorer

    return Scorer.load(path)


def db_latest(seconds: int = 30) -> pd.DataFrame | None:
    """Most recent readings from TimescaleDB, or None if the database isn't running."""
    try:
        from telematics.stream import db

        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT vehicle_id, ts, speed_mps, rpm, gear, accel_long_g, accel_lat_g, ingested_at "
                "FROM telemetry WHERE ts > (SELECT max(ts) FROM telemetry) - make_interval(secs => %s) "
                "ORDER BY ts", (seconds,))
            rows = cur.fetchall()
            cols = [c.name for c in cur.description]
        return pd.DataFrame(rows, columns=cols) if rows else None
    except Exception:
        return None


# ----------------------------------------------------------------------------- views


def show(value, spec: str, scale: float = 1.0, unit: str = "") -> str:
    """Format a reading, or a dash if the sensor didn't send it."""
    if value is None or pd.isna(value):
        return "–"
    return f"{float(value) * scale:{spec}}{unit}"


def gauge_row(trip: pd.DataFrame) -> None:
    now = trip.iloc[-1]
    gear = now["gear"]
    c = st.columns(5)
    c[0].metric("Speed", show(now["speed_mps"], ".0f", 3.6, " km/h"))
    c[1].metric("Engine", show(now["rpm"], ",.0f", unit=" rpm"))
    c[2].metric("Gear", "–" if pd.isna(gear) else ("N" if int(gear) == 0 else str(int(gear))))
    c[3].metric("Forward g", show(now["accel_long_g"], "+.2f"))
    c[4].metric("Sideways g", show(now["accel_lat_g"], "+.2f"))


def pit_wall() -> None:
    st.subheader("Live pit wall")
    live = db_latest()
    if live is not None:
        st.caption("Live from TimescaleDB: the last 30 seconds of readings.")
        vehicle = st.selectbox("Car", sorted(live["vehicle_id"].unique()))
        trip = live[live["vehicle_id"] == vehicle].rename(columns={"ts": "time"})
        trip["t_s"] = (trip["time"] - trip["time"].min()).dt.total_seconds()
        lag = (live["ingested_at"] - live["ts"]).dt.total_seconds()
        st.caption(f"Delay from reading to database: median {lag.median():.2f} s, worst {lag.max():.2f} s")
    else:
        st.caption("Database not running, so this replays a recorded trip. "
                   "Start `docker compose up -d` and the processor to see live data.")
        feats = load_trip_features(PATHS["trip_features"])
        trip_id = st.selectbox("Trip", feats["trip_id"].tolist())
        full = load_trip(PATHS["raw"], trip_id)
        t = st.slider("Seconds into the trip", 0.0, float(full["t_s"].max()), float(full["t_s"].max()), 0.05)
        trip = full[full["t_s"] <= t]
    if trip.empty:
        st.info("No readings yet.")
        return
    gauge_row(trip)
    recent = trip[trip["t_s"] >= trip["t_s"].max() - 60]
    speed = alt.Chart(recent.assign(kmh=recent["speed_mps"] * 3.6)).mark_line().encode(
        x=alt.X("t_s:Q", title="seconds"), y=alt.Y("kmh:Q", title="speed (km/h)")).properties(height=180)
    rpm = alt.Chart(recent).mark_line(color="#cf222e").encode(
        x=alt.X("t_s:Q", title="seconds"), y=alt.Y("rpm:Q", title="rpm")).properties(height=180)
    gg = alt.Chart(recent).mark_circle(size=12, opacity=0.5).encode(
        x=alt.X("accel_lat_g:Q", title="sideways g", scale=alt.Scale(domain=[-0.8, 0.8])),
        y=alt.Y("accel_long_g:Q", title="forward g", scale=alt.Scale(domain=[-0.8, 0.8])),
    ).properties(height=360, title="g-g diagram (last 60 s): the further out, the harder the driving")
    left, right = st.columns(2)
    left.altair_chart(speed, width="stretch")
    left.altair_chart(rpm, width="stretch")
    right.altair_chart(gg, width="stretch")


def report_card() -> None:
    st.subheader("Driver report card")
    from telematics.features.drivers import DRIVER_FEATURES, driver_table
    from telematics.risk.explain import LABELS

    feats = load_trip_features(PATHS["trip_features"])
    drivers = driver_table(feats).set_index("driver_id")
    driver_id = st.selectbox("Driver", drivers.index.tolist())
    row = drivers.loc[[driver_id]]
    if not Path(PATHS["model"]).exists():
        st.warning("No trained model yet: run `python -m telematics.risk.train`.")
        return
    scorer = load_scorer(PATHS["model"])
    q = scorer.quote(row).iloc[0]
    c = st.columns(4)
    c[0].metric("Premium", f"₹{q['premium_inr']:,.0f}", f"{q['premium_inr'] - q['flat_premium_inr']:+,.0f} vs flat",
                delta_color="inverse")
    c[1].metric("Relative risk", f"{q['relative_risk']:.2f}×", help="1.00 = average training driver")
    c[2].metric("Chance of a crash in next 6 trips", f"{q['risk_next_6_trips']:.0%}")
    c[3].metric("Label in the data", str(row["style"].iloc[0]))
    if q["at_cap"]:
        st.caption("This driver is at the cap: the premium can't go higher.")
    if q["at_floor"]:
        st.caption("This driver is at the floor: the premium can't go lower.")
    st.markdown("**Why this price**")
    for reason in q["reasons"]:
        st.markdown(f"- {reason}")
    ref = scorer.bundle["reference"]
    compare = pd.DataFrame({
        "feature": [LABELS.get(f, (f, ""))[0] + f" ({f})" for f in DRIVER_FEATURES],
        "this driver": [row[f].iloc[0] for f in DRIVER_FEATURES],
        "typical driver": [ref.get(f, np.nan) for f in DRIVER_FEATURES],
    })
    st.dataframe(compare, hide_index=True, width="stretch")
    trips = feats[feats["driver_id"] == driver_id][
        ["trip_index", "start_ts", "distance_km", "harsh_brake_count", "harsh_corner_count",
         "speeding_share", "jerk_rms", "night", "crashed"]]
    st.markdown("**Trips** (the first 6 set the price; the rest are what happened next)")
    st.dataframe(trips, hide_index=True, width="stretch")


def insurer_view() -> None:
    st.subheader("Insurer portfolio view")
    if not Path(PATHS["pricing"]).exists():
        st.warning("Run `python -m telematics.pricing.fleet` first.")
        return
    r = json.loads(Path(PATHS["pricing"]).read_text())
    a = r["assumptions"]
    st.caption(f"Assumptions (made up): {a['claim_frequency']:.0%} claims a year, average claim "
               f"₹{a['avg_claim_inr']:,.0f}, target loss ratio {a['target_loss_ratio']:.0%}, "
               f"limits {a['floor']}×-{a['cap']}× of ₹{r['base_premium_inr']:,.0f}.")
    rows = []
    for name, label in (("flat", "Flat"), ("rebalanced", "Behaviour (rebalanced)"), ("hand", "Hand-made score")):
        p = r["portfolio"][name]
        rows.append({"method": label, "premiums collected (₹)": round(p["revenue_inr"]),
                     "expected claims (₹)": round(p["mean_claims_inr"]),
                     "loss ratio": f"{p['loss_ratio_mean']:.0%}",
                     "90% of years between": f"{p['loss_ratio_p5']:.0%} - {p['loss_ratio_p95']:.0%}",
                     "chance of losing money": f"{p['chance_loss_ratio_over_100pct']:.0%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    adv = r["adverse_selection"]
    st.markdown(f"**If a competitor prices by behaviour:** {adv['drivers_leaving']} drivers leave the flat "
                f"insurer, and its loss ratio goes to **{adv['flat_insurer_loss_ratio_after']:.0%}**.")
    if Path(PATHS["premiums"]).exists():
        prem = pd.read_csv(PATHS["premiums"])
        long = prem.melt(id_vars=["driver_id", "style", "fair_premium"],
                         value_vars=["premium_flat", "premium_rebalanced"],
                         var_name="method", value_name="premium")
        long["method"] = long["method"].map({"premium_flat": "flat", "premium_rebalanced": "behaviour"})
        chart = alt.Chart(long).mark_circle(size=40, opacity=0.8).encode(
            x=alt.X("fair_premium:Q", title="fair premium from true risk (₹)", scale=alt.Scale(type="log")),
            y=alt.Y("premium:Q", title="premium charged (₹)"),
            color=alt.Color("style:N", scale=STYLE_COLORS), column=alt.Column("method:N", title=None),
            tooltip=["driver_id", "style", "premium", "fair_premium"],
        ).properties(width=330, height=300)
        st.altair_chart(chart)
    st.markdown("**Fairness: premium ÷ fair premium by group** (1.00 = pays for its own risk)")
    fair = []
    for group, table in r["fairness_premium_over_fair"].items():
        for name, vals in table.items():
            fair.append({"group": group, "who": name, "drivers": int(vals["drivers"]),
                         "flat": vals["flat"], "behaviour": vals["rebalanced"], "hand-made": vals["hand"]})
    st.dataframe(pd.DataFrame(fair), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Telematics pricing", layout="wide")
    st.title("Car telematics and pay-how-you-drive pricing")
    st.info(SYNTHETIC_NOTE)
    view = st.radio("View", ["Live pit wall", "Driver report card", "Insurer view"], horizontal=True)
    {"Live pit wall": pit_wall, "Driver report card": report_card, "Insurer view": insurer_view}[view]()


main()
