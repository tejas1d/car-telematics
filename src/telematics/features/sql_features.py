"""Run the SQL version of the trip features against TimescaleDB.

Run:  python -m telematics.features.sql_features      (needs docker compose up -d and data loaded)
"""

from __future__ import annotations

from importlib import resources

import pandas as pd

from ..stream import db


def sql_text() -> str:
    return resources.files("telematics.features").joinpath("sql/trip_features.sql").read_text()


def sql_trip_features(crash_damage: float = 0.0) -> pd.DataFrame:
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(sql_text(), {"crash_damage": crash_damage})
        cols = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def main() -> None:
    feats = sql_trip_features()
    print(feats.head(20).to_string())
    print(f"{len(feats)} trips")


if __name__ == "__main__":
    main()
