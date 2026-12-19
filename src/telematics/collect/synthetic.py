"""Synthetic drivers: a stand-in for BeamNG until real trips are recorded.

Every driver gets a hidden personality (how hard they accelerate and brake, how fast they take
corners, how close they follow, when they change gear). Each trip is a made-up route of city
streets, highway and hill road. A small physics loop drives the car along it 20 times a second
using the Stage 0 engine and gearbox, and writes the same columns BeamNG trips have.

Crashes come from a hazard rule written below (``_hazard``): speeding, cornering too hard and
following too close make a crash more likely, plus random bad luck and a hidden "distraction"
factor no sensor can see. So a model that finds aggressive driving risky here is recovering this
rule. That proves the pipeline works; it says nothing about real accident rates.

Crash rates are also far higher than real life (a few percent per trip instead of about one in
100,000) so there are enough crashes to learn from. Stage 5 rescales them to an assumed real-world
claim frequency.

Run:
    python -m telematics.collect.synthetic --sample          # 60 trips, quick look
    python -m telematics.collect.synthetic                    # training pool (1,000 drivers)
    python -m telematics.collect.synthetic --fleet            # separate 100-driver pricing fleet
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..carsim import default_car
from ..carsim.car import AIR_DENSITY, CarParams, G
from .io import write_telemetry, write_trips
from .schema import SAMPLE_HZ, STYLES

DT = 1.0 / SAMPLE_HZ
CELL_M = 10.0  # routes are stored as 10 m pieces of road
WHEELBASE_M = 2.6
STEERING_RATIO = 15.0

# Hazard rule (the "ground truth" a model can try to learn). Per second of driving.
HAZARD_BASE_PER_S = 2.0e-5
HAZARD_OVERSPEED = 7.0  # per unit of fractional speeding (10% over -> x2.0)
HAZARD_CORNERING = 9.0  # per g of sideways acceleration above 0.30 g
HAZARD_NIGHT = 1.5  # night trips are 1.5x as risky
EMERGENCY_RATE_PER_MIN = {"city": 0.45, "highway": 0.12, "hill": 0.20}
EMERGENCY_CRASH_MID_G = 0.80  # an emergency stop needing 0.80 g ends in a crash half the time
EMERGENCY_CRASH_SPREAD_G = 0.07


@dataclass
class GeneratorConfig:
    n_drivers: int = 1000
    trips_per_driver: int = 12
    min_trip_s: float = 90.0
    max_trip_s: float = 240.0
    style_mix: tuple[float, float, float] = (0.4, 0.4, 0.2)  # calm, normal, aggressive
    seed: int = 7
    driver_prefix: str = "D"
    batch_trips: int = 800
    start: datetime = datetime(2026, 11, 2, tzinfo=UTC)


# ----------------------------------------------------------------------------- drivers


def make_drivers(n: int, rng: np.random.Generator, prefix: str = "D",
                 style_mix=(0.4, 0.4, 0.2)) -> pd.DataFrame:
    """Hidden personality of each driver. Only `style` is ever used as a label."""
    style = rng.choice(STYLES, size=n, p=list(style_mix))
    beta = {"calm": (2.0, 8.0), "normal": (4.0, 6.0), "aggressive": (7.0, 3.0)}
    a = np.array([rng.beta(*beta[s]) for s in style])  # aggression 0..1

    def jitter(scale):
        return rng.normal(0, scale, n)

    df = pd.DataFrame(
        {
            "driver_id": [f"{prefix}{i:04d}" for i in range(n)],
            "vehicle_id": [f"V{prefix}{i:04d}" for i in range(n)],
            "style": style,
            "aggression": a,
            # how far over the limit they like to cruise (0.10 = 10% over)
            "speed_bias": -0.06 + 0.24 * a + jitter(0.04),
            # how much sideways g they accept in a corner
            "max_lat_g": np.clip(0.20 + 0.34 * a + jitter(0.04), 0.15, 0.75),
            # how hard they like to accelerate and brake for planned stops (m/s^2)
            "accel_pref": np.clip(1.0 + 2.6 * a + jitter(0.25), 0.6, 4.5),
            "brake_pref": np.clip(1.4 + 3.4 * a + jitter(0.3), 1.0, 6.0),
            # gap kept to the car in front, seconds
            "headway_s": np.clip(2.6 - 1.9 * a + jitter(0.25), 0.5, 3.5),
            # engine speed at which they change up
            "upshift_rpm": np.clip(2100 + 3700 * a + jitter(250), 1800, 5900),
            # share of their driving in the city, and at night (not linked to style)
            "urban_share": rng.beta(2.5, 2.5, n),
            "night_share": rng.beta(1.3, 6.0, n),
            # likes to sit with the engine running before setting off (not linked to risk)
            "idle_habit": rng.beta(1.5, 4.0, n),
            # unobservable: distraction, eyesight, luck. No sensor sees this.
            "hidden_risk": rng.lognormal(0.0, 0.45, n),
        }
    )
    return df


# ----------------------------------------------------------------------------- routes


def _make_route(rng: np.random.Generator, urban_share: float, n_cells: int):
    """One random route as 10 m cells: speed limit, curvature (1/m) and stops."""
    limit = np.empty(n_cells, dtype=np.float32)
    curv = np.zeros(n_cells, dtype=np.float32)
    kind = np.empty(n_cells, dtype=np.int8)  # 0 city, 1 highway, 2 hill
    stops, dwells = [], []
    i = 0
    while i < n_cells:
        r = rng.random()
        if r < urban_share:
            seg_kind, length = 0, int(rng.integers(20, 80))
            seg_limit = 50 / 3.6
        elif rng.random() < 0.72:
            seg_kind, length = 1, int(rng.integers(100, 400))
            seg_limit = (80 if rng.random() < 0.3 else 100) / 3.6
        else:
            seg_kind, length = 2, int(rng.integers(50, 200))
            seg_limit = 60 / 3.6
        j = min(i + length, n_cells)
        limit[i:j], kind[i:j] = seg_limit, seg_kind
        k = i
        while k < j:  # sprinkle curves inside the segment
            if seg_kind == 0:
                gap, radius, arc = rng.integers(15, 40), rng.uniform(12, 30), rng.integers(2, 4)
            elif seg_kind == 1:
                gap, radius, arc = rng.integers(20, 80), rng.uniform(250, 1200), rng.integers(10, 40)
            else:
                gap, radius, arc = rng.integers(3, 12), rng.uniform(30, 140), rng.integers(4, 12)
            start = k + int(gap)
            end = min(start + int(arc), j)
            if start < j:
                curv[start:end] = rng.choice([-1, 1]) / radius
            k = end
        if seg_kind == 0 and rng.random() < 0.65:  # traffic signal or stop sign at the end
            stops.append((j - 1) * CELL_M)
            dwells.append(rng.uniform(5, 45) if rng.random() < 0.7 else rng.uniform(1, 3))
        elif seg_kind != 0 and rng.random() < 0.08:  # junction / toll
            stops.append((j - 1) * CELL_M)
            dwells.append(rng.uniform(2, 20))
        i = j
    return limit, curv, kind, np.array(stops, dtype=np.float64), np.array(dwells)


def _speed_envelope(v_adv: np.ndarray, brake: np.ndarray) -> np.ndarray:
    """Fastest speed in each cell that still lets the driver slow down in time for what's ahead.

    Works backwards from the end of the route: v[i] <= sqrt(v[i+1]^2 + 2 * brake * 10 m).
    `v_adv` is (trips, cells); `brake` is per trip.
    """
    env = v_adv.copy()
    reach = 2.0 * brake[:, None] * CELL_M
    for i in range(env.shape[1] - 2, -1, -1):
        env[:, i] = np.minimum(env[:, i], np.sqrt(env[:, i + 1] ** 2 + reach[:, 0]))
    return env


# ----------------------------------------------------------------------------- physics helpers


def _engine_accel_limit(car: CarParams, v: np.ndarray, gear: np.ndarray) -> np.ndarray:
    """Most acceleration the engine can give at full throttle in the chosen gear (m/s^2)."""
    ratios = np.asarray(car.gear_ratios)[np.clip(gear, 1, car.n_gears) - 1] * car.final_drive
    rpm = np.maximum(v / car.wheel_radius_m * ratios * 60 / (2 * np.pi), car.idle_rpm)
    torque = np.interp(rpm, car.torque_curve_rpm, car.torque_curve_nm)
    push = torque * ratios * car.drivetrain_efficiency / car.wheel_radius_m
    resist = 0.5 * AIR_DENSITY * car.drag_coefficient * car.frontal_area_m2 * v**2
    resist += car.rolling_resistance * car.mass_kg * G
    return (push - resist) / car.mass_kg


def _gear_and_rpm(car: CarParams, v: np.ndarray, upshift_rpm: np.ndarray):
    gear = np.full(v.shape, car.n_gears, dtype=np.int8)
    for g in range(car.n_gears, 0, -1):
        rpm_g = v / car.wheel_radius_m * car.overall_ratio(g) * 60 / (2 * np.pi)
        gear = np.where(rpm_g <= upshift_rpm, g, gear)
    ratios = np.asarray(car.gear_ratios)[gear - 1] * car.final_drive
    rpm = np.maximum(v / car.wheel_radius_m * ratios * 60 / (2 * np.pi), car.idle_rpm)
    return gear, rpm


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _hazard_per_s(v, limit, lat_g, night, hidden):
    """Continuous crash hazard per second: the ground-truth rule for speeding and cornering."""
    overspeed = np.maximum(v / limit - 1.0, 0.0)
    corner = np.maximum(np.abs(lat_g) - 0.30, 0.0)
    night_mult = np.where(night, HAZARD_NIGHT, 1.0)
    return (HAZARD_BASE_PER_S * hidden * night_mult
            * np.exp(HAZARD_OVERSPEED * overspeed + HAZARD_CORNERING * corner))


def emergency_crash_prob(g_needed, hidden):
    """Chance that an emergency stop needing `g_needed` of braking ends in a crash."""
    p = _sigmoid((g_needed - EMERGENCY_CRASH_MID_G) / EMERGENCY_CRASH_SPREAD_G)
    return np.clip(p * hidden, 0.0, 1.0)


# ----------------------------------------------------------------------------- one batch


def simulate_batch(trips: pd.DataFrame, drivers: pd.DataFrame, rng: np.random.Generator,
                   car: CarParams | None = None):
    """Drive a batch of trips at once (each numpy array has one slot per trip).

    Returns (telemetry DataFrame, trips DataFrame with outcomes filled in).
    """
    car = car or default_car()
    n = len(trips)
    d = drivers.set_index("driver_id").loc[trips["driver_id"]].reset_index()
    duration = trips["duration_s"].to_numpy()
    night = trips["night"].to_numpy()
    idle_start = trips["idle_start_s"].to_numpy()
    n_steps = int(np.ceil(duration.max() * SAMPLE_HZ)) + 1
    n_cells = int(np.ceil(duration.max() * 45.0 / CELL_M)) + 50

    a = d["aggression"].to_numpy()
    bias = d["speed_bias"].to_numpy() + rng.normal(0, 0.03, n)  # mood varies by trip
    lat_max = d["max_lat_g"].to_numpy()
    accel_pref = d["accel_pref"].to_numpy()
    brake_pref = d["brake_pref"].to_numpy()
    headway = d["headway_s"].to_numpy()
    upshift = d["upshift_rpm"].to_numpy()
    hidden = d["hidden_risk"].to_numpy()
    urban = d["urban_share"].to_numpy()
    gain = 0.6 + 1.0 * a  # how sharply they react to a gap between wanted and actual speed

    # Routes
    limit = np.empty((n, n_cells), dtype=np.float32)
    curv = np.empty((n, n_cells), dtype=np.float32)
    kind = np.empty((n, n_cells), dtype=np.int8)
    stop_lists, dwell_lists = [], []
    for k in range(n):
        lim, cv, kd, st, dw = _make_route(rng, urban[k], n_cells)
        limit[k], curv[k], kind[k] = lim, cv, kd
        stop_lists.append(st)
        dwell_lists.append(dw)
    max_stops = max(1, max(len(s) for s in stop_lists))
    stop_pos = np.full((n, max_stops + 1), np.inf)
    stop_dwell = np.zeros((n, max_stops + 1))
    for k in range(n):
        stop_pos[k, : len(stop_lists[k])] = stop_lists[k]
        stop_dwell[k, : len(dwell_lists[k])] = dwell_lists[k]

    with np.errstate(divide="ignore"):
        v_curve = np.sqrt(lat_max[:, None] * G / np.abs(curv))
    v_adv = np.minimum(limit * (1 + bias[:, None]), v_curve)
    env = _speed_envelope(v_adv, brake_pref)

    # Recording buffers
    shape = (n, n_steps)
    rec = {name: np.zeros(shape, dtype=np.float32) for name in (
        "speed_mps", "rpm", "throttle", "brake", "steering_deg", "accel_long_g",
        "accel_lat_g", "pos_x", "pos_y", "speed_limit_kph", "damage")}
    rec_gear = np.zeros(shape, dtype=np.int8)

    # State
    s = np.zeros(n)
    v = np.zeros(n)
    x = np.zeros(n)
    y = np.zeros(n)
    heading = rng.uniform(0, 2 * np.pi, n)
    ptr = np.zeros(n, dtype=int)
    serving = np.zeros(n, dtype=bool)
    dwell_left = np.zeros(n)
    emerg_left = np.zeros(n)
    emerg_decel = np.zeros(n)
    crashed = np.zeros(n, dtype=bool)
    crash_t = np.full(n, np.nan)
    impact_left = np.zeros(n)
    impact_decel = np.zeros(n)
    damage = np.zeros(n)
    end_t = duration.copy()
    expected_crashes = np.zeros(n)  # sum of hazard: the trip's true crash chance
    jitter = np.zeros(n)
    rows = np.arange(n)

    for step in range(n_steps):
        t = step * DT
        cell = np.minimum((s / CELL_M).astype(int), n_cells - 1)
        lim_now = limit[rows, cell]
        curv_now = curv[rows, cell]

        # What speed does the driver want right now?
        jitter = 0.97 * jitter + rng.normal(0, 0.006, n)
        next_stop = stop_pos[rows, ptr]
        dist = next_stop - s
        v_for_stop = np.sqrt(np.maximum(2 * brake_pref * (dist - 3.0), 0.0))
        look = np.minimum(cell + 1 + (v * 1.2 / CELL_M).astype(int), n_cells - 1)  # look ahead ~1.2 s
        target = np.minimum(np.minimum(env[rows, cell], env[rows, look]), v_for_stop) * (1 + jitter)
        idling = t < idle_start
        target = np.where(idling, 0.0, target)

        arriving = (dist < 6.0) & (v < 0.7) & ~serving
        serving |= arriving
        dwell_left = np.where(arriving, stop_dwell[rows, ptr], dwell_left)
        target = np.where(serving, 0.0, target)
        dwell_left = np.where(serving, dwell_left - DT, dwell_left)
        done_stop = serving & (dwell_left <= 0)
        serving &= ~done_stop
        ran_it = (dist < -8.0) & ~serving
        ptr = np.where(done_stop | ran_it, np.minimum(ptr + 1, max_stops), ptr)

        # Gear, and how hard can the engine push?
        gear, rpm = _gear_and_rpm(car, v, upshift)
        a_engine = _engine_accel_limit(car, v, gear)
        a_cmd = np.clip(gain * (target - v), -1.4 * brake_pref, np.minimum(accel_pref, a_engine))

        # Emergency braking: someone pulls out, the car ahead stops suddenly.
        moving = (v > 5.0) & ~crashed & (emerg_left <= 0)
        kind_now = kind[rows, cell]
        rate = np.select([kind_now == 0, kind_now == 1],
                         [EMERGENCY_RATE_PER_MIN["city"], EMERGENCY_RATE_PER_MIN["highway"]],
                         EMERGENCY_RATE_PER_MIN["hill"]) / 60.0
        event = moving & (rng.random(n) < rate * DT)
        if event.any():
            g_need = np.clip(0.30 + 0.55 * (1 - headway / 2.6) + rng.normal(0, 0.12, n), 0.15, 1.1)
            emerg_left = np.where(event, rng.uniform(0.8, 2.2, n), emerg_left)
            emerg_decel = np.where(event, np.minimum(g_need, 0.95) * G, emerg_decel)
            p = emergency_crash_prob(g_need, hidden)
            expected_crashes += np.where(event, p, 0.0)
            hit = event & (rng.random(n) < p)
            new_crash = hit & ~crashed
        else:
            new_crash = np.zeros(n, dtype=bool)
        in_emerg = emerg_left > 0
        a_cmd = np.where(in_emerg, -emerg_decel, a_cmd)
        emerg_left = np.maximum(emerg_left - DT, 0.0)

        # Continuous hazard from speeding and hard cornering
        lat_g_true = v**2 * curv_now / G
        h = _hazard_per_s(v, lim_now, lat_g_true, night, hidden)
        active = ~crashed & (t < end_t)
        expected_crashes += np.where(active, h * DT, 0.0)
        new_crash |= active & (rng.random(n) < h * DT)
        new_crash &= active

        # Crash: the car stops within a quarter of a second and the trip ends 5 s later.
        if new_crash.any():
            crashed |= new_crash
            crash_t = np.where(new_crash, t, crash_t)
            end_t = np.where(new_crash, np.minimum(t + 5.0, end_t), end_t)
            impact_left = np.where(new_crash, 0.25, impact_left)
            impact_decel = np.where(new_crash, np.maximum(v, 3.0) / 0.25, impact_decel)
            damage = damage + np.where(new_crash, rng.lognormal(7.5, 0.6, n) * (1 + v / 15), 0.0)
        in_impact = impact_left > 0
        a_cmd = np.where(in_impact, -impact_decel, a_cmd)
        a_cmd = np.where(crashed & ~in_impact, -v / DT, a_cmd)  # stays stopped after impact
        impact_left = np.maximum(impact_left - DT, 0.0)

        a_cmd = np.where(v + a_cmd * DT < 0, -v / DT, a_cmd)

        # Record what the sensors would see
        throttle = np.clip(np.where(a_cmd > 0, a_cmd / np.maximum(accel_pref, 0.5), 0.0), 0, 1)
        brake = np.clip(np.where(a_cmd < 0, -a_cmd / (0.9 * G), 0.0), 0, 1)
        stopped = v < 0.3
        rec_gear[:, step] = np.where(stopped, 0, gear)
        rec["rpm"][:, step] = np.where(stopped, car.idle_rpm, rpm) + rng.normal(0, 15, n)
        rec["speed_mps"][:, step] = v
        rec["throttle"][:, step] = throttle
        rec["brake"][:, step] = brake
        rec["steering_deg"][:, step] = (np.degrees(np.arctan(WHEELBASE_M * curv_now)) * STEERING_RATIO
                                        * (v > 0.5) + rng.normal(0, 1.0, n))
        rec["accel_long_g"][:, step] = a_cmd / G + rng.normal(0, 0.015, n)
        rec["accel_lat_g"][:, step] = lat_g_true + rng.normal(0, 0.015, n)
        rec["pos_x"][:, step] = x
        rec["pos_y"][:, step] = y
        rec["speed_limit_kph"][:, step] = lim_now * 3.6
        rec["damage"][:, step] = damage

        # Move forward: F = ma, then position
        v = np.maximum(v + a_cmd * DT, 0.0)
        s = s + v * DT
        heading = heading + v * curv_now * DT
        x = x + v * np.cos(heading) * DT
        y = y + v * np.sin(heading) * DT

    # Flatten the buffers into rows, keeping only each trip's own length
    steps = np.arange(n_steps) * DT
    keep = steps[None, :] < end_t[:, None]
    trip_idx, step_idx = np.nonzero(keep)
    start_ts = pd.to_datetime(trips["start_ts"], utc=True).dt.tz_convert(None).to_numpy().astype("datetime64[ms]")
    tel = pd.DataFrame(
        {
            "trip_id": trips["trip_id"].to_numpy()[trip_idx],
            "driver_id": trips["driver_id"].to_numpy()[trip_idx],
            "vehicle_id": d["vehicle_id"].to_numpy()[trip_idx],
            "ts": pd.to_datetime(start_ts[trip_idx] + (steps[step_idx] * 1000).astype("timedelta64[ms]"), utc=True),
            "t_s": steps[step_idx].astype(np.float32),
            "gear": rec_gear[trip_idx, step_idx],
            **{k: arr[trip_idx, step_idx] for k, arr in rec.items()},
        }
    )
    distance_km = np.array([
        np.sum(rec["speed_mps"][k, : keep[k].sum()]) * DT / 1000 for k in range(n)
    ])
    out = trips.copy()
    out["duration_s"] = end_t.astype(np.float32)
    out["distance_km"] = distance_km.astype(np.float32)
    out["crashed"] = crashed
    out["crash_t_s"] = crash_t.astype(np.float32)
    out["true_crash_prob"] = (1 - np.exp(-expected_crashes)).astype(np.float32)
    return tel, out


# ----------------------------------------------------------------------------- whole dataset


def plan_trips(drivers: pd.DataFrame, cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Decide when each trip happens, how long it is and whether it's at night."""
    rows = []
    for _, drv in drivers.iterrows():
        day = cfg.start + timedelta(days=float(rng.uniform(0, 3)))
        for k in range(cfg.trips_per_driver):
            night = bool(rng.random() < drv["night_share"])
            hour = rng.choice([21, 22, 23, 0, 1, 2, 3]) if night else rng.integers(7, 21)
            start = (day.replace(hour=int(hour), minute=int(rng.integers(0, 60)),
                                 second=int(rng.integers(0, 60)), microsecond=0))
            rows.append(
                {
                    "trip_id": f"{drv['driver_id']}-T{k:02d}",
                    "driver_id": drv["driver_id"],
                    "vehicle_id": drv["vehicle_id"],
                    "source": "synthetic",
                    "style": drv["style"],
                    "trip_index": k,
                    "start_ts": start,
                    "duration_s": float(rng.uniform(cfg.min_trip_s, cfg.max_trip_s)),
                    "idle_start_s": float(rng.exponential(25.0) * drv["idle_habit"] * 2),
                    "night": night,
                }
            )
            day = day + timedelta(days=float(rng.uniform(1, 4)))
    return pd.DataFrame(rows)


def generate(cfg: GeneratorConfig, out_dir: str | Path, verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    rng = np.random.default_rng(cfg.seed)
    drivers = make_drivers(cfg.n_drivers, rng, cfg.driver_prefix, cfg.style_mix)
    planned = plan_trips(drivers, cfg, rng)
    (out_dir / "telemetry").mkdir(parents=True, exist_ok=True)
    finished = []
    t0 = time.time()
    for b, start in enumerate(range(0, len(planned), cfg.batch_trips)):
        batch = planned.iloc[start : start + cfg.batch_trips].reset_index(drop=True)
        tel, done = simulate_batch(batch, drivers, rng)
        write_telemetry(tel, out_dir / "telemetry" / f"part-{b:04d}.parquet")
        finished.append(done)
        if verbose:
            print(f"batch {b}: {len(batch)} trips, {len(tel):,} rows, "
                  f"{done['crashed'].mean():.1%} crashed, {time.time() - t0:.0f}s")
    trips = pd.concat(finished, ignore_index=True)
    write_trips(trips, out_dir / "trips.parquet")
    drivers.to_parquet(out_dir / "drivers_hidden.parquet", index=False)
    return {"drivers": len(drivers), "trips": len(trips), "crash_rate": float(trips["crashed"].mean())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="output folder")
    parser.add_argument("--drivers", type=int, default=None)
    parser.add_argument("--trips-per-driver", type=int, default=12)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample", action="store_true", help="60 trips (10 drivers x 6) for a quick look")
    parser.add_argument("--fleet", action="store_true", help="the separate 100-driver pricing fleet")
    args = parser.parse_args(argv)

    if args.sample:
        cfg = GeneratorConfig(n_drivers=10, trips_per_driver=6, seed=args.seed or 1,
                              driver_prefix="S", style_mix=(0.4, 0.3, 0.3))
        out = args.out or "data/raw/synthetic_sample"
    elif args.fleet:
        cfg = GeneratorConfig(n_drivers=args.drivers or 100, trips_per_driver=args.trips_per_driver,
                              seed=args.seed or 2027, driver_prefix="F")
        out = args.out or "data/raw/synthetic_fleet"
    else:
        cfg = GeneratorConfig(n_drivers=args.drivers or 1000, trips_per_driver=args.trips_per_driver,
                              seed=args.seed or 7)
        out = args.out or "data/raw/synthetic"
    print(generate(cfg, out))


if __name__ == "__main__":
    main()
