# Stage 2 design: streaming pipeline

## Goal

Car readings arrive one by one, about 20 a second per car, and must end up in a database that
can answer "how was this trip driven?" Done when live driving reaches the database within a
second and a restart loses nothing.

## The pieces (all in `docker-compose.yml`)

```
car / collector / replay  --(JSON, keyed by vehicle)-->  Redpanda topic telemetry.raw
                                                                 |
                                       stream processor (Python) |  bad messages -> telemetry.dlq
                                                                 v
                                                  TimescaleDB: telemetry, trips
```

- **Redpanda** is a message queue that speaks the Kafka protocol (same client libraries, same
  ideas) but runs as one small container. It holds readings until the processor has dealt with
  them, so a slow or crashed processor doesn't lose data. Messages are keyed by vehicle id, so all
  of one car's readings go to the same partition and stay in order.
- **TimescaleDB** is PostgreSQL with time-series extras. `telemetry` is a *hypertable*: split
  into one-day chunks behind the scenes, so queries on recent data stay fast however much history
  builds up. Plain SQL still works (Stage 3 uses window functions on it).
- **The processor** (`stream/processor.py`) is the only code in the middle.

## What a message looks like (`stream/messages.py`)

One reading as JSON: vehicle id, timestamp in milliseconds, speed, rpm, gear, pedals,
accelerations, position, damage. A real car doesn't know about "trips", so there is no trip id;
`source_trip_id` is only sent by replays so the trip split can be checked.

Each message is checked: required fields present, timestamp between 2020 and 2100, numbers are
real numbers, and values inside physical limits (speed 0-120 m/s, pedals 0-1, ...). A failed
message goes to the dead-letter topic `telemetry.dlq` with the reason in a header, so nothing
disappears silently and bad data can be inspected later.

## Splitting into trips (`stream/trips.py`)

A new trip starts when a car has been silent for more than 120 seconds, measured on the
readings' own timestamps (event time), not on when they arrived. That way a replay of old data,
or a car that uploads late after being offline, is split exactly like live data.

## Not losing anything

1. Read a batch (up to 1,000 messages or 0.2 s).
2. Write it to TimescaleDB in one transaction.
3. *Then* commit the offsets (tell Redpanda "done up to here").

If the processor dies between 2 and 3, Redpanda hands those messages out again. That's
**at-least-once** delivery. The table's primary key is (vehicle, timestamp) and inserts use
`ON CONFLICT DO NOTHING`, so a reading seen twice is stored once. At-least-once delivery +
idempotent writes = every reading stored exactly once.

On start-up the processor also reads the open trips back from the database, so trip ids carry on
across a restart.

## Results (real runs in this repo, `python -m telematics.stream.check_pipeline --reset`)

Run on the cloud build machine with Docker, using synthetic trips. Saved in
`reports/stage2_pipeline_check.json`.

| Check | Result |
|---|---|
| Restart: 40 trips (123,355 readings), processor killed with SIGKILL after 39,000 were stored, then restarted | 123,355 stored, **0 lost**; the restarted processor skipped exactly 1,000 duplicates (the batch whose offsets weren't committed); 40 trips found |
| Delay: 10 cars streaming live for 60 s (200 readings/s) | 12,010 of 12,010 stored; delay from reading to database: median 0.116 s, 95th percentile 0.210 s, worst 0.230 s |
| Bad messages: 4 broken messages + 1 good | all 4 in the dead-letter topic with reasons: not valid JSON, missing ts_ms, speed out of range, bad rpm |

The processor also ran inside its own Docker image (`docker compose --profile app`) against the
same containers and stored 17,199 of 17,199 replayed readings.

## Choices and limits

- **JSON, not Avro/Protobuf.** Easy to read while learning; a schema registry is a later step.
- **One processor.** The topic has 3 partitions, so up to 3 processors in the same consumer group
  could share the work; not needed at this size.
- **Live BeamNG streaming** (`beamng_collector --live`) sends each reading as soon as it is
  polled, with accelerations from the last two readings only (noisier than the smoothed ones
  saved to Parquet after the trip). Not run yet; it needs the laptop.
