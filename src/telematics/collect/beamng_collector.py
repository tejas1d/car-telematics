"""Record labelled trips from BeamNG.tech with BeamNGpy (runs on the laptop, not in the cloud).

Each "driver" is a persona: a driving style (calm, normal, aggressive) plus an AI aggression
value. For every trip the collector loads a scenario on a map, hands the car to BeamNG's AI with
that persona's settings, and logs the sensors 20 times a second for a fixed time.

The simulator is run in deterministic mode and stepped 3 physics frames at a time at 60 frames per
second, so every row is exactly 0.05 s of simulated time apart no matter how fast the laptop is.

Output (same format as the synthetic generator, see schema.py):
    data/raw/beamng/telemetry/<trip_id>.parquet   one file per trip
    data/raw/beamng/trips.parquet                 one row per trip, rewritten after every trip

Run (see RUN_ON_LAPTOP.md first):
    python -m telematics.collect.beamng_collector --check                 # 60 s test drive
    python -m telematics.collect.beamng_collector --drivers 9 --trips 6   # 54 labelled trips
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_dotenv, setting
from .io import write_telemetry, write_trips
from .schema import SAMPLE_HZ, STYLES

G = 9.81
PHYSICS_FPS = 60
STEPS_PER_SAMPLE = PHYSICS_FPS // SAMPLE_HZ  # 3 physics frames = one reading at 20 Hz

# How each style is handed to BeamNG's AI. Aggression is BeamNG's own 0..1 setting.
STYLE_SETTINGS = {
    "calm": {"aggression": (0.05, 0.25), "max_speed_kph": 70, "in_lane": True},
    "normal": {"aggression": (0.35, 0.55), "max_speed_kph": 95, "in_lane": True},
    "aggressive": {"aggression": (0.80, 1.00), "max_speed_kph": 140, "in_lane": False},
}

# Spawn points that exist on BeamNG's maps. The first is the one from the BeamNGpy README.
SPAWNS = {
    "west_coast_usa": [((-717.0, 101.0, 118.0), (0.0, 0.0, 0.3826834, 0.9238795))],
}


@dataclass
class Persona:
    driver_id: str
    style: str
    aggression: float
    max_speed_kph: float
    in_lane: bool


def make_personas(n_drivers: int, seed: int = 0) -> list[Persona]:
    """Spread drivers evenly over the three styles, each with its own aggression value."""
    rng = np.random.default_rng(seed)
    people = []
    for i in range(n_drivers):
        style = STYLES[i % len(STYLES)]
        cfg = STYLE_SETTINGS[style]
        people.append(
            Persona(
                driver_id=f"B{i:03d}",
                style=style,
                aggression=float(rng.uniform(*cfg["aggression"])),
                max_speed_kph=float(cfg["max_speed_kph"]),
                in_lane=bool(cfg["in_lane"]),
            )
        )
    return people


# ----------------------------------------------------------------------------- sensor -> row


def _num(d: dict, *keys, default=np.nan) -> float:
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return default


def parse_gear(electrics: dict) -> int:
    """BeamNG reports the gear as a number (gear_index) or a letter ('N', 'R', 'D')."""
    for key in ("gear_index", "gear_m", "gear_a", "gear"):
        v = electrics.get(key)
        if v is None:
            continue
        if isinstance(v, str):
            letter = v.strip().upper()[:1]
            if letter in ("N", "P"):
                return 0
            if letter == "R":
                return -1
            digits = "".join(ch for ch in v if ch.isdigit())
            if digits:
                return int(digits)
            continue
        return int(round(float(v)))
    return 0


def frame_to_row(t_s: float, electrics: dict, state: dict, damage: dict) -> dict:
    """One poll of the sensors -> one row (accelerations are filled in later)."""
    pos = state.get("pos") or (np.nan, np.nan, np.nan)
    vel = state.get("vel") or (np.nan, np.nan, np.nan)
    direction = state.get("dir") or (np.nan, np.nan, np.nan)
    speed = _num(electrics, "wheelspeed", "airspeed")
    if math.isnan(speed):
        speed = float(np.hypot(vel[0], vel[1]))
    return {
        "t_s": t_s,
        "speed_mps": speed,
        "rpm": _num(electrics, "rpm", "rpm_tacho"),
        "gear": parse_gear(electrics),
        "throttle": _num(electrics, "throttle_input", "throttle", default=0.0),
        "brake": _num(electrics, "brake_input", "brake", default=0.0),
        "steering_deg": _num(electrics, "steering", "steering_input", default=0.0),
        "pos_x": float(pos[0]),
        "pos_y": float(pos[1]),
        "vel_x": float(vel[0]),
        "vel_y": float(vel[1]),
        "dir_x": float(direction[0]),
        "dir_y": float(direction[1]),
        "damage": _num(damage, "damage", default=0.0),
    }


def derive_accelerations(df: pd.DataFrame, smooth: int = 5) -> pd.DataFrame:
    """Forward and sideways acceleration (in g) from the car's velocity and heading.

    - forward: how fast the speed along the car's nose changes
    - sideways: speed x how fast the heading turns (a = v x yaw rate)

    Derived rather than read from BeamNG's GForces sensor so the sign and units are certain;
    `--check` prints both so they can be compared.
    """
    out = df.copy()
    dt = np.gradient(out["t_s"].to_numpy())
    heading = np.unwrap(np.arctan2(out["dir_y"].to_numpy(), out["dir_x"].to_numpy()))
    fwd_speed = out["vel_x"] * np.cos(heading) + out["vel_y"] * np.sin(heading)
    fwd_speed = fwd_speed.rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    yaw_rate = pd.Series(np.gradient(heading) / dt).rolling(smooth, center=True, min_periods=1).mean()
    out["accel_long_g"] = np.gradient(fwd_speed) / dt / G
    out["accel_lat_g"] = (out["speed_mps"].to_numpy() * yaw_rate.to_numpy()) / G
    return out


# ----------------------------------------------------------------------------- recording


def quick_accelerations(prev: dict | None, row: dict) -> tuple[float, float]:
    """Forward and sideways g from just the last two readings (for live streaming).

    Noisier than derive_accelerations, which smooths over the whole trip afterwards, but it can
    be sent the moment the reading arrives.
    """
    if prev is None:
        return 0.0, 0.0
    dt = row["t_s"] - prev["t_s"]
    h0 = math.atan2(prev["dir_y"], prev["dir_x"])
    h1 = math.atan2(row["dir_y"], row["dir_x"])
    turn = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
    fwd0 = prev["vel_x"] * math.cos(h0) + prev["vel_y"] * math.sin(h0)
    fwd1 = row["vel_x"] * math.cos(h1) + row["vel_y"] * math.sin(h1)
    return (fwd1 - fwd0) / dt / G, row["speed_mps"] * turn / dt / G


def record_trip(bng, vehicle, duration_s: float, crash_damage: float, after_crash_s: float = 5.0,
                on_row=None):
    """Step the simulator and poll sensors until the time is up or the car crashes.

    `on_row`, if given, is called with every reading straight away (used to stream it live).
    """
    rows, raw_g = [], []
    start_damage, crash_t = None, None
    n_samples = int(duration_s * SAMPLE_HZ)
    for i in range(n_samples):
        bng.control.step(STEPS_PER_SAMPLE)
        vehicle.sensors.poll()
        t_s = i / SAMPLE_HZ
        row = frame_to_row(t_s, vehicle.sensors["electrics"], vehicle.sensors["state"],
                           vehicle.sensors["damage"])
        g = vehicle.sensors["gforces"]
        raw_g.append((_num(g, "gx"), _num(g, "gy"), _num(g, "gz")))
        if start_damage is None:
            start_damage = row["damage"]
        row["damage"] -= start_damage
        if on_row is not None:
            on_row(row, *quick_accelerations(rows[-1] if rows else None, row))
        rows.append(row)
        if crash_t is None and row["damage"] > crash_damage:
            crash_t = t_s
        if crash_t is not None and t_s >= crash_t + after_crash_s:
            break
    df = derive_accelerations(pd.DataFrame(rows))
    df[["raw_gx", "raw_gy", "raw_gz"]] = np.array(raw_g)
    return df, crash_t


def start_simulator(map_name: str = "west_coast_usa"):
    from beamngpy import BeamNGpy, Scenario, Vehicle
    from beamngpy.sensors import Damage, Electrics, GForces

    load_dotenv()
    home = setting("BEAMNG_HOME")
    if not home:
        raise SystemExit("Set BEAMNG_HOME in .env to the folder where BeamNG.tech is installed.")
    bng = BeamNGpy(setting("BEAMNG_HOST", "localhost"), int(setting("BEAMNG_PORT", "25252")),
                   home=home, user=setting("BEAMNG_USER"))
    bng.open()
    scenario = Scenario(map_name, "telematics_collect", description="Telematics trip recording")
    vehicle = Vehicle("ego", model="etk800", license="TRIPLOG")
    # "state" (position, velocity, heading) is attached by BeamNGpy automatically.
    for name, sensor in (("electrics", Electrics()), ("gforces", GForces()), ("damage", Damage())):
        vehicle.sensors.attach(name, sensor)
    pos, rot = SPAWNS[map_name][0]
    scenario.add_vehicle(vehicle, pos=pos, rot_quat=rot)
    scenario.make(bng)
    bng.settings.set_deterministic(PHYSICS_FPS)
    bng.scenario.load(scenario)
    bng.scenario.start()
    bng.control.pause()
    return bng, scenario, vehicle


def set_driver(vehicle, persona: Persona) -> None:
    vehicle.ai.set_mode("traffic" if persona.in_lane else "span")
    vehicle.ai.set_aggression(persona.aggression)
    vehicle.ai.set_speed(persona.max_speed_kph / 3.6, mode="limit")
    vehicle.ai.drive_in_lane(persona.in_lane)


def to_schema(df: pd.DataFrame, persona: Persona, trip_id: str, start: datetime) -> pd.DataFrame:
    out = df.copy()
    out["trip_id"] = trip_id
    out["driver_id"] = persona.driver_id
    out["vehicle_id"] = f"V{persona.driver_id}"
    out["ts"] = pd.to_datetime(start, utc=True) + pd.to_timedelta(out["t_s"], unit="s")
    out["speed_limit_kph"] = np.nan  # BeamNG does not report the road's speed limit
    out["gear"] = out["gear"].astype("int8")
    return out


def live_publisher(topic: str):
    """Returns a function that sends one reading to Redpanda (Stage 2), plus the producer."""
    from ..stream.messages import encode
    from ..stream.producer import make_producer

    producer = make_producer()
    current = {}

    def publish(row: dict, accel_long_g: float, accel_lat_g: float) -> None:
        persona, start = current["persona"], current["start"]
        msg = {"vehicle_id": f"V{persona.driver_id}", "driver_id": persona.driver_id,
               "source_trip_id": current["trip_id"],
               "ts_ms": int((start.timestamp() + row["t_s"]) * 1000),
               "accel_long_g": accel_long_g, "accel_lat_g": accel_lat_g, "speed_limit_kph": None,
               **{k: row[k] for k in ("t_s", "speed_mps", "rpm", "gear", "throttle", "brake",
                                      "steering_deg", "pos_x", "pos_y", "damage")}}
        msg = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in msg.items()}
        producer.produce(topic, key=msg["vehicle_id"], value=encode(msg))
        producer.poll(0)

    return publish, current, producer


def collect(n_drivers: int, trips_per_driver: int, duration_s: float, out_dir: Path,
            crash_damage: float, map_name: str, seed: int, live_topic: str | None = None) -> pd.DataFrame:
    bng, scenario, vehicle = start_simulator(map_name)
    publish, current, producer = live_publisher(live_topic) if live_topic else (None, {}, None)
    personas = make_personas(n_drivers, seed)
    trips: list[dict] = []
    trips_path = out_dir / "trips.parquet"
    try:
        for k in range(trips_per_driver):
            for persona in personas:
                trip_id = f"{persona.driver_id}-T{k:02d}"
                bng.scenario.restart()  # back to the spawn point, damage repaired
                bng.control.pause()
                set_driver(vehicle, persona)
                start = datetime.now(UTC)
                current.update(persona=persona, start=start, trip_id=trip_id)
                t0 = time.time()
                df, crash_t = record_trip(bng, vehicle, duration_s, crash_damage, on_row=publish)
                tel = to_schema(df, persona, trip_id, start)
                write_telemetry(tel, out_dir / "telemetry" / f"{trip_id}.parquet")
                dist_km = float(tel["speed_mps"].sum() / SAMPLE_HZ / 1000)
                trips.append(
                    {
                        "trip_id": trip_id, "driver_id": persona.driver_id,
                        "vehicle_id": f"V{persona.driver_id}", "source": "beamng",
                        "style": persona.style, "trip_index": k, "start_ts": start,
                        "duration_s": float(tel["t_s"].max()), "distance_km": dist_km,
                        "night": False, "crashed": crash_t is not None,
                        "crash_t_s": crash_t, "true_crash_prob": None,
                    }
                )
                write_trips(pd.DataFrame(trips), trips_path)  # save progress after every trip
                print(f"{trip_id} {persona.style:<10} {dist_km:5.2f} km "
                      f"{f'CRASH at {crash_t:.1f}s' if crash_t is not None else 'no crash':<16}"
                      f" ({time.time() - t0:.0f}s real time)")
    finally:
        if producer is not None:
            producer.flush(10)
        bng.close()
    return pd.DataFrame(trips)


def check(duration_s: float, map_name: str) -> None:
    """Short test drive: are the sensors there, and do the accelerations make sense?"""
    bng, scenario, vehicle = start_simulator(map_name)
    try:
        set_driver(vehicle, make_personas(1)[0])
        df, crash_t = record_trip(bng, vehicle, duration_s, crash_damage=1e12)
    finally:
        bng.close()
    print(df[["t_s", "speed_mps", "rpm", "gear", "throttle", "brake", "accel_long_g",
              "accel_lat_g", "damage"]].describe().T[["mean", "min", "max"]])
    print("\nCorrelation of BeamNG's raw GForces with the derived accelerations")
    print("(the raw axis that matches forward/sideways best should show |r| near 1):")
    print(df[["raw_gx", "raw_gy", "raw_gz", "accel_long_g", "accel_lat_g"]].corr()
          .loc[["raw_gx", "raw_gy", "raw_gz"], ["accel_long_g", "accel_lat_g"]].round(2))
    print("\nElectrics keys present:", sorted(vehicle.sensors["electrics"].keys())[:60])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drivers", type=int, default=9, help="personas, spread over the 3 styles")
    parser.add_argument("--trips", type=int, default=6, help="trips per driver")
    parser.add_argument("--duration", type=float, default=180.0, help="seconds per trip")
    parser.add_argument("--crash-damage", type=float, default=1000.0,
                        help="damage jump that counts as a crash (check typical values with --check)")
    parser.add_argument("--map", default="west_coast_usa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/raw/beamng")
    parser.add_argument("--check", action="store_true", help="one 60 s test drive, prints sensor summary")
    parser.add_argument("--live", action="store_true",
                        help="also stream every reading to Redpanda (Stage 2, needs docker compose up -d)")
    args = parser.parse_args(argv)
    if args.check:
        check(60.0, args.map)
        return
    load_dotenv()
    live_topic = setting("TELEMETRY_TOPIC", "telemetry.raw") if args.live else None
    trips = collect(args.drivers, args.trips, args.duration, Path(args.out), args.crash_damage,
                    args.map, args.seed, live_topic)
    print(trips.groupby("style")[["distance_km", "crashed"]].agg(["count", "mean"]))


if __name__ == "__main__":
    main()
