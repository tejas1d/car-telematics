"""Prove the Stage 2 "done when": live readings reach the database within a second, and a
processor restart loses nothing.

Needs `docker compose up -d`. Uses its own topics and consumer group, and TRUNCATEs the
telemetry and trips tables first when --reset is given (local development only!).

Run:  python -m telematics.stream.check_pipeline --reset
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from confluent_kafka import Consumer, Producer

from ..config import load_dotenv, setting
from . import db
from .producer import live, make_producer, replay
from .topics import ensure_topics


def start_processor(topic: str, dlq: str, group: str, max_idle: float) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "telematics.stream.processor", "--topic", topic,
           "--dlq-topic", dlq, "--group", group, "--max-idle", str(max_idle)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})


def count_rows(source_trip_ids: list[str] | None = None) -> tuple[int, int]:
    with db.connect() as conn, conn.cursor() as cur:
        if source_trip_ids is None:
            cur.execute("SELECT count(*), count(DISTINCT trip_id) FROM telemetry")
        else:
            cur.execute("SELECT count(*), count(DISTINCT trip_id) FROM telemetry "
                        "WHERE source_trip_id = ANY(%s)", (source_trip_ids,))
        return cur.fetchone()


def restart_test(raw: str, n_trips: int, tag: str) -> dict:
    """Load trips, kill the processor hard part-way through, restart it, count what's stored."""
    topic, dlq, group = f"check.restart.{tag}", f"check.dlq.{tag}", f"check-restart-{tag}"
    bootstrap = setting("KAFKA_BOOTSTRAP", "localhost:19092")
    ensure_topics(bootstrap, [topic, dlq])
    producer = make_producer()
    sent = replay(producer, topic, raw, n_trips, seed=1)

    first = start_processor(topic, dlq, group, max_idle=30)
    deadline = time.time() + 60
    while time.time() < deadline and count_rows()[0] < sent * 0.3:
        time.sleep(0.1)
    stored_before_kill = count_rows()[0]
    first.send_signal(signal.SIGKILL)  # no clean shutdown, like a power cut
    first.wait()

    # The new processor waits for the dead one's partitions (session timeout 6 s), then catches up.
    second = start_processor(topic, dlq, group, max_idle=15)
    out, _ = second.communicate(timeout=300)
    final = [line for line in out.splitlines() if "final" in line]
    stored, trips = count_rows()
    return {"sent": sent, "stored_before_kill": stored_before_kill, "stored_after_restart": stored,
            "trips_found": trips, "trips_sent": n_trips, "lost": sent - stored,
            "second_run": final[-1] if final else out[-300:]}


def latency_test(raw: str, n_trips: int, seconds: float, tag: str) -> dict:
    """Play trips live (timestamped now) while the processor runs; measure the delay."""
    topic, dlq, group = f"check.live.{tag}", f"check.dlq.{tag}", f"check-live-{tag}"
    ensure_topics(setting("KAFKA_BOOTSTRAP", "localhost:19092"), [topic, dlq])
    proc = start_processor(topic, dlq, group, max_idle=8)
    time.sleep(4)  # let the consumer join the group
    started = time.time()
    sent = live(make_producer(), topic, raw, n_trips, seconds, seed=2)
    proc.communicate(timeout=120)
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*),
                   percentile_cont(0.5)  WITHIN GROUP (ORDER BY lag),
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY lag),
                   percentile_cont(0.99) WITHIN GROUP (ORDER BY lag),
                   max(lag)
            FROM (SELECT extract(epoch FROM ingested_at - ts) AS lag FROM telemetry
                  WHERE ts >= to_timestamp(%s)) x
            """,
            (started - 1,),
        )
        n, p50, p95, p99, worst = cur.fetchone()
    return {"sent": sent, "stored": n, "p50_s": round(float(p50), 3), "p95_s": round(float(p95), 3),
            "p99_s": round(float(p99), 3), "max_s": round(float(worst), 3),
            "readings_per_s": round(sent / seconds), "vehicles": n_trips}


def bad_message_test(tag: str) -> dict:
    topic, dlq, group = f"check.bad.{tag}", f"check.dlq.bad.{tag}", f"check-bad-{tag}"
    bootstrap = setting("KAFKA_BOOTSTRAP", "localhost:19092")
    ensure_topics(bootstrap, [topic, dlq])
    p = Producer({"bootstrap.servers": bootstrap})
    now = int(time.time() * 1000)
    bad = [b"not json", json.dumps({"vehicle_id": "VX"}).encode(),
           json.dumps({"vehicle_id": "VX", "ts_ms": now, "speed_mps": -5}).encode(),
           json.dumps({"vehicle_id": "VX", "ts_ms": now, "speed_mps": 10, "rpm": "fast"}).encode()]
    good = json.dumps({"vehicle_id": "VX", "ts_ms": now, "speed_mps": 10.0}).encode()
    for value in [*bad, good]:
        p.produce(topic, key=b"VX", value=value)
    p.flush(10)
    proc = start_processor(topic, dlq, group, max_idle=5)
    proc.communicate(timeout=60)
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"read-{tag}", "auto.offset.reset": "earliest"})
    c.subscribe([dlq])
    reasons, deadline = [], time.time() + 15
    while time.time() < deadline and len(reasons) < len(bad):
        m = c.poll(0.5)
        if m is not None and not m.error():
            reasons.append(dict(m.headers() or [])["reason"].decode())
    c.close()
    return {"bad_sent": len(bad), "in_dead_letter_topic": len(reasons), "reasons": reasons}


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/synthetic_sample")
    parser.add_argument("--reset", action="store_true", help="empty the tables first (local only)")
    parser.add_argument("--live-trips", type=int, default=10, help="cars driving at once (max: vehicles in --raw)")
    parser.add_argument("--live-seconds", type=float, default=60)
    parser.add_argument("--restart-trips", type=int, default=40)
    parser.add_argument("--out", default="reports/stage2_pipeline_check.json")
    args = parser.parse_args(argv)
    tag = str(int(time.time()))
    if args.reset:
        with db.connect() as conn:
            db.ensure_schema(conn)
            conn.execute("TRUNCATE telemetry, trips")
    results = {"restart": restart_test(args.raw, args.restart_trips, tag)}
    print("restart:", results["restart"], flush=True)
    if args.reset:
        with db.connect() as conn:
            conn.execute("TRUNCATE telemetry, trips")
    results["latency"] = latency_test(args.raw, args.live_trips, args.live_seconds, tag)
    print("latency:", results["latency"], flush=True)
    results["bad_messages"] = bad_message_test(tag)
    print("bad messages:", results["bad_messages"], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
