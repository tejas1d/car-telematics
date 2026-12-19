-- TimescaleDB schema for the telematics pipeline (Stage 2).
-- Runs automatically when the database container starts for the first time.

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- One row per sensor reading. The primary key (vehicle, time) makes inserts idempotent:
-- if the processor restarts and reads the same message again, ON CONFLICT DO NOTHING skips it.
CREATE TABLE IF NOT EXISTS telemetry (
    vehicle_id      TEXT        NOT NULL,
    ts              TIMESTAMPTZ NOT NULL,
    trip_id         TEXT        NOT NULL,
    driver_id       TEXT,
    source_trip_id  TEXT,
    t_s             REAL,
    speed_mps       REAL,
    rpm             REAL,
    gear            SMALLINT,
    throttle        REAL,
    brake           REAL,
    steering_deg    REAL,
    accel_long_g    REAL,
    accel_lat_g     REAL,
    pos_x           REAL,
    pos_y           REAL,
    speed_limit_kph REAL,
    damage          REAL,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (vehicle_id, ts)
);

-- A hypertable splits the table into time chunks behind the scenes, so recent data stays fast
-- to query however much history piles up.
SELECT create_hypertable('telemetry', 'ts', chunk_time_interval => INTERVAL '1 day',
                         if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS telemetry_trip_idx ON telemetry (trip_id, ts);

-- One row per trip, kept up to date by the processor.
CREATE TABLE IF NOT EXISTS trips (
    trip_id      TEXT PRIMARY KEY,
    vehicle_id   TEXT        NOT NULL,
    driver_id    TEXT,
    started_at   TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    n_readings   BIGINT      NOT NULL DEFAULT 0,
    status       TEXT        NOT NULL DEFAULT 'open'   -- open / closed
);
