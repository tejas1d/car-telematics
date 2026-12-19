"""TimescaleDB access: connect, create the tables, and write batches of readings."""

from __future__ import annotations

from collections import Counter
from importlib import resources

import psycopg

from ..config import load_dotenv, setting

COLUMNS = ("vehicle_id", "ts", "trip_id", "driver_id", "source_trip_id", "t_s", "speed_mps",
           "rpm", "gear", "throttle", "brake", "steering_deg", "accel_long_g", "accel_lat_g",
           "pos_x", "pos_y", "speed_limit_kph", "damage")


def dsn() -> str:
    load_dotenv()
    return (f"host={setting('PGHOST', 'localhost')} port={setting('PGPORT', '5432')} "
            f"dbname={setting('PGDATABASE', 'telematics')} user={setting('PGUSER', 'telematics')} "
            f"password={setting('PGPASSWORD', 'change-me-locally')}")


def connect(autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(dsn(), autocommit=autocommit)


def schema_sql() -> str:
    return resources.files("telematics.stream").joinpath("sql/schema.sql").read_text()


def ensure_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(schema_sql())
    conn.commit()


def insert_readings(conn: psycopg.Connection, rows: list[tuple]) -> Counter:
    """Insert readings, skipping ones already stored. Returns new rows per trip.

    Rows go into a temporary table with COPY (fast), then into `telemetry` with
    ON CONFLICT DO NOTHING, so a reading delivered twice is stored once.
    """
    if not rows:
        return Counter()
    cols = ", ".join(COLUMNS)
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE IF NOT EXISTS incoming (LIKE telemetry INCLUDING DEFAULTS) "
                    "ON COMMIT DELETE ROWS")
        with cur.copy(f"COPY incoming ({cols}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        cur.execute(
            f"INSERT INTO telemetry ({cols}) SELECT {cols} FROM incoming "
            f"ORDER BY vehicle_id, ts ON CONFLICT DO NOTHING RETURNING trip_id"
        )
        return Counter(r[0] for r in cur.fetchall())


def upsert_trips(conn: psycopg.Connection, trips: dict[str, dict], new_counts: Counter) -> None:
    """Create or extend trip rows. `trips` maps trip_id -> vehicle, driver, first/last time."""
    with conn.cursor() as cur:
        for trip_id, t in trips.items():
            cur.execute(
                """
                INSERT INTO trips (trip_id, vehicle_id, driver_id, started_at, last_seen_at, n_readings)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (trip_id) DO UPDATE SET
                    started_at = LEAST(trips.started_at, EXCLUDED.started_at),
                    last_seen_at = GREATEST(trips.last_seen_at, EXCLUDED.last_seen_at),
                    n_readings = trips.n_readings + EXCLUDED.n_readings
                """,
                (trip_id, t["vehicle_id"], t["driver_id"], t["first"], t["last"],
                 new_counts.get(trip_id, 0)),
            )


def close_trips(conn: psycopg.Connection, trip_ids: list[str]) -> None:
    if trip_ids:
        with conn.cursor() as cur:
            cur.execute("UPDATE trips SET status = 'closed' WHERE trip_id = ANY(%s)", (trip_ids,))


def open_trips(conn: psycopg.Connection) -> list[tuple]:
    """(vehicle, trip, start, last seen) for trips still open, newest per vehicle."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (vehicle_id) vehicle_id, trip_id, started_at, last_seen_at
            FROM trips WHERE status = 'open' ORDER BY vehicle_id, last_seen_at DESC
            """
        )
        return cur.fetchall()
