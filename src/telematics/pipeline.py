"""Run every offline step in order on synthetic data (the stand-in until BeamNG trips exist).

Run:  python -m telematics.pipeline            (about 5 minutes, ~3 GB of data in data/)
      python -m telematics.pipeline --quick    (small version, about 1 minute)

Steps: Stage 0 plots -> synthetic training pool + pricing fleet -> trip features -> style chart
-> risk models -> 100-driver pricing comparison. The streaming pipeline (Stage 2) runs
separately with Docker; see the README.
"""

from __future__ import annotations

import argparse
import time

from .carsim import report as carsim_report
from .collect import synthetic
from .features import build as features_build
from .features import chart
from .pricing import fleet
from .risk import train


def step(name: str, fn, *args) -> None:
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    fn(*args)
    print(f"--- {name}: {time.time() - t0:.0f}s", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="400 drivers instead of 2,000")
    args = parser.parse_args(argv)
    pool = ["--drivers", "400"] if args.quick else []
    step("Stage 0: car physics plots", carsim_report.main, [])
    step("Stage 1: synthetic training pool", synthetic.main, pool)
    step("Stage 1: synthetic pricing fleet", synthetic.main, ["--fleet"])
    step("Stage 3: trip features (pool)", features_build.main, [])
    step("Stage 3: trip features (fleet)", features_build.main,
         ["--raw", "data/raw/synthetic_fleet", "--out", "data/processed/fleet_trip_features.parquet"])
    step("Stage 3: style separation chart", chart.main, [])
    step("Stage 4: risk models", train.main, [])
    step("Stage 5: pricing comparison", fleet.main, [])
    print("\nDone. Dashboard: streamlit run src/telematics/dashboard/app.py")


if __name__ == "__main__":
    main()
