"""Send recorded trips into Redpanda, as if the cars were driving now.

Two modes:
- replay (default): send trips with their original timestamps as fast as possible. Good for
  loading history.
- live: play several trips at the same time at real speed, stamping each reading with the
  current time. This is how the pipeline's delay (car -> database) is measured.

Messages are keyed by vehicle id, so all readings of one car land in the same partition and stay
in order.

Run:
    python -m telematics.stream.producer --raw data/raw/synthetic_sample --trips 20
    python -m telematics.stream.producer --raw data/raw/synthetic_sample --trips 5 --live --seconds 60
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from confluent_kafka import Producer

from ..collect.io import read_telemetry, read_trips
from ..config import load_dotenv, setting
from .messages import NUMERIC, encode
from .topics import ensure_topics

FIELDS = NUMERIC


def make_producer() -> Producer:
    load_dotenv()
    return Producer({"bootstrap.servers": setting("KAFKA_BOOTSTRAP", "localhost:19092"),
                     "linger.ms": 5, "enable.idempotence": True})


def row_to_message(row: dict, ts_ms: int) -> dict:
    msg = {"vehicle_id": row["vehicle_id"], "driver_id": row["driver_id"], "ts_ms": ts_ms,
           "source_trip_id": row["trip_id"], "gear": int(row["gear"])}
    for key in FIELDS:
        value = row[key]
        msg[key] = None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)
    return msg


def to_epoch_ms(ts: pd.Series) -> np.ndarray:
    return ts.dt.tz_convert(None).astype("datetime64[ms]").astype("int64").to_numpy()


def pick_trips(raw: str, n: int | None, seed: int = 0) -> pd.DataFrame:
    trips = read_trips(f"{raw}/trips.parquet")
    if n is not None and n < len(trips):
        trips = trips.sample(n, random_state=seed)
    return trips


def replay(producer: Producer, topic: str, raw: str, n_trips: int | None, seed: int = 0) -> int:
    trips = pick_trips(raw, n_trips, seed)
    tel = read_telemetry(f"{raw}/telemetry", trip_ids=trips["trip_id"]).sort_values(["vehicle_id", "ts"])
    ts_ms = to_epoch_ms(tel["ts"])
    sent = 0
    for row, ms in zip(tel.to_dict("records"), ts_ms, strict=True):
        producer.produce(topic, key=row["vehicle_id"], value=encode(row_to_message(row, int(ms))))
        sent += 1
        if sent % 20000 == 0:
            producer.poll(0)
    producer.flush(60)
    return sent


def live(producer: Producer, topic: str, raw: str, n_trips: int, seconds: float, seed: int = 0) -> int:
    """Play n trips side by side in real time, timestamped now (one trip per vehicle)."""
    trips = read_trips(f"{raw}/trips.parquet").sample(frac=1.0, random_state=seed)
    trips = trips.drop_duplicates("vehicle_id").head(n_trips)
    tel = read_telemetry(f"{raw}/telemetry", trip_ids=trips["trip_id"])
    tel = tel[tel["t_s"] <= seconds].sort_values("t_s")
    start = time.time()
    sent = 0
    for t_s, group in tel.groupby("t_s", sort=True):
        wait = start + float(t_s) - time.time()
        if wait > 0:
            time.sleep(wait)
        now_ms = int(time.time() * 1000)
        for row in group.to_dict("records"):
            producer.produce(topic, key=row["vehicle_id"], value=encode(row_to_message(row, now_ms)))
            sent += 1
        producer.poll(0)
    producer.flush(30)
    return sent


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/synthetic_sample")
    parser.add_argument("--topic", default=setting("TELEMETRY_TOPIC", "telemetry.raw"))
    parser.add_argument("--trips", type=int, default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--seconds", type=float, default=60.0, help="live mode: how long to play")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    ensure_topics(setting("KAFKA_BOOTSTRAP", "localhost:19092"), [args.topic])
    producer = make_producer()
    if args.live:
        n = live(producer, args.topic, args.raw, args.trips or 5, args.seconds, args.seed)
    else:
        n = replay(producer, args.topic, args.raw, args.trips, args.seed)
    print(f"sent {n:,} readings to {args.topic}")


if __name__ == "__main__":
    main()
