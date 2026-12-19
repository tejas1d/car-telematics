"""Stage 3 tests: event counting, trip features, the driver table and the SQL version."""

import numpy as np
import pandas as pd
import pytest

from telematics.features.chart import separation_auc
from telematics.features.drivers import PROFILE_TRIPS, driver_table
from telematics.features.trip_features import count_events, features_for_trips, trip_features


def make_trip(seconds=60.0, speed=20.0, **channels):
    n = int(seconds * 20)
    df = pd.DataFrame({
        "trip_id": "T", "t_s": np.arange(n) * 0.05, "speed_mps": np.full(n, speed),
        "rpm": np.full(n, 2500.0), "accel_long_g": np.zeros(n), "accel_lat_g": np.zeros(n),
        "speed_limit_kph": np.full(n, 50.0),
    })
    for name, (start_s, end_s, value) in channels.items():
        df.loc[(df["t_s"] >= start_s) & (df["t_s"] < end_s), name] = value
    return df


def test_count_events_needs_minimum_length():
    flag = np.array([0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    assert count_events(flag, 3) == 2
    assert count_events(flag, 4) == 1
    assert count_events(np.array([], dtype=bool), 3) == 0


def test_one_harsh_brake_is_counted_once():
    trip = make_trip(accel_long_g=(10.0, 11.0, -0.45))  # 1 s at -0.45 g
    f = trip_features(trip)
    assert f["harsh_brake_count"] == 1
    assert f["distance_km"] == pytest.approx(1.2, rel=1e-3)  # 20 m/s for 60 s
    assert f["harsh_brake_per_100km"] == pytest.approx(100 / 1.2, rel=1e-3)
    assert f["max_brake_g"] == pytest.approx(0.45)


def test_a_blip_shorter_than_half_a_second_is_ignored():
    trip = make_trip(accel_long_g=(10.0, 10.3, -0.6))
    assert trip_features(trip)["harsh_brake_count"] == 0


def test_cornering_counts_either_direction():
    left = make_trip(accel_lat_g=(5, 7, 0.5))
    right = make_trip(accel_lat_g=(5, 7, -0.5))
    assert trip_features(left)["harsh_corner_count"] == trip_features(right)["harsh_corner_count"] == 1


def test_speeding_and_overrev_shares():
    trip = make_trip(speed=10.0, speed_mps=(0, 30, 16.0), rpm=(0, 15, 5800.0))  # 57.6 km/h in a 50 zone, half the time
    f = trip_features(trip)
    assert f["speeding_share"] == pytest.approx(0.5, abs=0.01)
    assert f["overrev_share"] == pytest.approx(0.25, abs=0.01)


def test_speeding_is_missing_when_the_limit_is_unknown():
    trip = make_trip()
    trip["speed_limit_kph"] = np.nan
    assert np.isnan(trip_features(trip)["speeding_share"])


def test_the_crash_itself_is_not_counted_as_harsh_braking():
    trip = make_trip(accel_long_g=(30.0, 30.5, -8.0))
    assert trip_features(trip)["harsh_brake_count"] == 1
    assert trip_features(trip, crash_t_s=30.0)["harsh_brake_count"] == 0


def test_idle_share():
    trip = make_trip(speed_mps=(0, 15, 0.0))
    assert trip_features(trip)["idle_share"] == pytest.approx(0.25, abs=0.01)


def _trip_table(n_drivers=3, n_trips=10):
    rows, feats = [], []
    for d in range(n_drivers):
        for k in range(n_trips):
            tid = f"D{d}-T{k}"
            crashed = (d == 0 and k == 8)
            rows.append({"trip_id": tid, "driver_id": f"D{d}", "source": "synthetic",
                         "style": "calm", "trip_index": k, "start_ts": pd.Timestamp("2026-01-01", tz="UTC"),
                         "night": k % 2 == 0, "crashed": crashed,
                         "crash_t_s": 30.0 if crashed else np.nan, "true_crash_prob": 0.01})
            feats.append(make_trip().assign(trip_id=tid))
    return features_for_trips(pd.concat(feats), pd.DataFrame(rows))


def test_driver_table_uses_early_trips_for_features_and_later_trips_for_outcome():
    table = driver_table(_trip_table()).set_index("driver_id")
    assert (table["n_trips"] == PROFILE_TRIPS).all()
    assert table.loc["D0", "crash_next"]
    assert table.loc["D0", "prior_crashes"] == 0  # the crash was in trip 8, a "next" trip
    assert not table.loc["D1", "crash_next"]
    assert table.loc["D0", "night_share"] == pytest.approx(0.5)
    assert table.loc["D0", "km_observed"] == pytest.approx(6 * 1.2, rel=1e-3)


def test_separation_auc():
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert separation_auc(values, pd.Series([False, False, True, True])) == 1.0
    assert separation_auc(values, pd.Series([True, True, False, False])) == 0.0
    assert separation_auc(pd.Series([1.0, 1.0]), pd.Series([True, False])) == 0.5


@pytest.mark.integration
def test_sql_features_match_python(tmp_path):

    from telematics.collect.io import read_telemetry, read_trips
    from telematics.collect.synthetic import GeneratorConfig, generate
    from telematics.features.sql_features import sql_trip_features
    from telematics.stream import db
    from telematics.stream.producer import to_epoch_ms
    from telematics.stream.trips import trip_id_for

    raw = tmp_path / "raw"
    generate(GeneratorConfig(n_drivers=3, trips_per_driver=2, seed=4, min_trip_s=60, max_trip_s=90),
             raw, verbose=False)
    tel = read_telemetry(raw / "telemetry")
    trips = read_trips(raw / "trips.parquet")
    starts = tel.groupby("trip_id")["ts"].transform("min")
    rows = [
        (r.vehicle_id, r.ts.to_pydatetime(), trip_id_for(r.vehicle_id, int(ms)), r.driver_id, r.trip_id,
         r.t_s, r.speed_mps, r.rpm, int(r.gear), r.throttle, r.brake, r.steering_deg, r.accel_long_g,
         r.accel_lat_g, r.pos_x, r.pos_y, r.speed_limit_kph, r.damage)
        for r, ms in zip(tel.itertuples(), to_epoch_ms(starts), strict=True)
    ]
    with db.connect() as conn:
        db.ensure_schema(conn)
        conn.execute("TRUNCATE telemetry, trips")
        with conn.transaction():
            db.insert_readings(conn, rows)
    sql = sql_trip_features().set_index("source_trip_id")
    py = features_for_trips(tel, trips).set_index("trip_id").loc[sql.index]
    for col in ["n_readings", "harsh_brake_count", "harsh_accel_count", "harsh_corner_count"]:
        assert (sql[col].astype(int) == py[col].astype(int)).all(), col
    for col in ["distance_km", "p99_lat_g", "overrev_share", "speeding_share", "idle_share"]:
        np.testing.assert_allclose(sql[col].astype(float), py[col].astype(float), atol=1e-4)
