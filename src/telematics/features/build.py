"""Build the trip feature table from a folder of recorded trips (synthetic or BeamNG).

Run:
    python -m telematics.features.build --raw data/raw/synthetic --out data/processed/trip_features.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from ..collect.io import read_telemetry, read_trips, telemetry_files
from .trip_features import features_for_trips

COLUMNS = ["trip_id", "t_s", "speed_mps", "rpm", "accel_long_g", "accel_lat_g", "speed_limit_kph"]


def build(raw: str | Path, verbose: bool = True) -> pd.DataFrame:
    raw = Path(raw)
    trips = read_trips(raw / "trips.parquet")
    parts = []
    t0 = time.time()
    for i, f in enumerate(telemetry_files(raw / "telemetry")):
        tel = read_telemetry(f, columns=COLUMNS)
        parts.append(features_for_trips(tel, trips))
        if verbose and i % 5 == 0:
            print(f"  {f.name}: {sum(len(p) for p in parts):,} trips done, {time.time() - t0:.0f}s")
    return pd.concat(parts, ignore_index=True).sort_values(["driver_id", "trip_index"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/synthetic")
    parser.add_argument("--out", default="data/processed/trip_features.parquet")
    args = parser.parse_args(argv)
    feats = build(args.raw)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out, index=False)
    print(f"wrote {len(feats):,} trips to {args.out}")


if __name__ == "__main__":
    main()
