"""Stream processor: Redpanda -> checks -> trips -> TimescaleDB.

Loop:
1. Read up to 1,000 messages (or whatever arrived in 0.2 s).
2. Check each one (messages.validate). Bad ones go to the dead-letter topic with the reason,
   so nothing is silently dropped.
3. Give each good reading a trip id (trips.TripSplitter).
4. Write the batch to TimescaleDB in one transaction.
5. Only then tell Redpanda the messages are done (commit the offsets).

If the processor dies between 4 and 5, it reads those messages again after a restart. That's
"at-least-once" delivery. The database ignores readings it already has (primary key on vehicle
+ time), so the end result is every reading stored exactly once.

Run:  python -m telematics.stream.processor
"""

from __future__ import annotations

import argparse
import signal
import time
from datetime import UTC, datetime

from confluent_kafka import Consumer, KafkaException, Producer

from ..config import load_dotenv, setting
from . import db
from .messages import decode, validate
from .topics import ensure_topics
from .trips import TripSplitter


def kafka_config() -> dict:
    load_dotenv()
    return {"bootstrap.servers": setting("KAFKA_BOOTSTRAP", "localhost:19092")}


class Processor:
    def __init__(self, topic: str, dlq_topic: str, group: str = "telemetry-processor",
                 gap_s: float = 120.0, batch: int = 1000):
        self.topic, self.dlq_topic, self.batch = topic, dlq_topic, batch
        ensure_topics(kafka_config()["bootstrap.servers"], [topic, dlq_topic])
        # session.timeout.ms: if this processor dies without saying goodbye, Redpanda hands its
        # partitions to a new processor after 6 s instead of the default 45 s.
        self.consumer = Consumer({**kafka_config(), "group.id": group, "enable.auto.commit": False,
                                  "auto.offset.reset": "earliest", "session.timeout.ms": 6000,
                                  "heartbeat.interval.ms": 1500})
        self.dlq = Producer(kafka_config())
        self.conn = db.connect()
        db.ensure_schema(self.conn)
        self.splitter = TripSplitter(gap_s=gap_s)
        for vehicle_id, trip_id, started, last in db.open_trips(self.conn):
            self.splitter.restore(vehicle_id, trip_id, int(started.timestamp() * 1000),
                                  int(last.timestamp() * 1000))
        self.conn.commit()
        self.stats = {"stored": 0, "duplicates": 0, "rejected": 0, "batches": 0}
        self.running = True

    def handle(self, messages) -> None:
        rows, trips, closed = [], {}, []
        for m in messages:
            if m.error():
                raise KafkaException(m.error())
            try:
                msg = decode(m.value())
                reason = validate(msg)
            except ValueError:
                msg, reason = None, "not valid JSON"
            if reason:
                self.dlq.produce(self.dlq_topic, value=m.value(), key=m.key(),
                                 headers={"reason": reason})
                self.stats["rejected"] += 1
                continue
            vehicle, ts_ms = msg["vehicle_id"], int(msg["ts_ms"])
            previous = self.splitter.vehicles.get(vehicle)
            trip_id, is_new = self.splitter.assign(vehicle, ts_ms)
            if is_new and previous is not None:
                closed.append(previous.trip_id)
            ts = datetime.fromtimestamp(ts_ms / 1000, tz=UTC)
            rows.append((vehicle, ts, trip_id, msg.get("driver_id"), msg.get("source_trip_id"),
                         *(msg.get(c) for c in db.COLUMNS[5:])))
            t = trips.setdefault(trip_id, {"vehicle_id": vehicle, "driver_id": msg.get("driver_id"),
                                           "first": ts, "last": ts})
            t["first"], t["last"] = min(t["first"], ts), max(t["last"], ts)
        if rows:
            with self.conn.transaction():
                new_counts = db.insert_readings(self.conn, rows)
                db.upsert_trips(self.conn, trips, new_counts)
                db.close_trips(self.conn, closed)
            stored = sum(new_counts.values())
            self.stats["stored"] += stored
            self.stats["duplicates"] += len(rows) - stored
        self.dlq.flush(5)
        self.consumer.commit(asynchronous=False)
        self.stats["batches"] += 1

    def run(self, max_idle_s: float | None = None, report_every_s: float = 10.0) -> dict:
        self.consumer.subscribe([self.topic])
        last_msg, last_report = time.time(), time.time()
        try:
            while self.running:
                messages = self.consumer.consume(num_messages=self.batch, timeout=0.2)
                now = time.time()
                if messages:
                    self.handle(messages)
                    last_msg = now
                elif max_idle_s is not None and now - last_msg > max_idle_s:
                    break
                if now - last_report > report_every_s:
                    print(f"[processor] {self.stats}", flush=True)
                    last_report = now
        finally:
            self.consumer.close()
            self.conn.close()
        return self.stats

    def stop(self, *_):
        self.running = False


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default=setting("TELEMETRY_TOPIC", "telemetry.raw"))
    parser.add_argument("--dlq-topic", default=setting("DLQ_TOPIC", "telemetry.dlq"))
    parser.add_argument("--group", default="telemetry-processor")
    parser.add_argument("--gap", type=float, default=120.0, help="seconds of silence that end a trip")
    parser.add_argument("--max-idle", type=float, default=None, help="exit after this long with no messages")
    args = parser.parse_args(argv)
    proc = Processor(args.topic, args.dlq_topic, args.group, args.gap)
    signal.signal(signal.SIGTERM, proc.stop)
    signal.signal(signal.SIGINT, proc.stop)
    print("[processor] final", proc.run(max_idle_s=args.max_idle), flush=True)


if __name__ == "__main__":
    main()
