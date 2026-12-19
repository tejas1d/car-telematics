"""Stage 1 tests: the trip format, the synthetic drivers and the BeamNG collector's logic.

The BeamNG tests use a fake simulator (a car driving in a circle), so they run anywhere.
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from telematics.collect import beamng_collector as bc
from telematics.collect.io import read_telemetry, read_trips, write_telemetry
from telematics.collect.schema import TELEMETRY_SCHEMA, TRIP_SCHEMA, validate_columns
from telematics.collect.synthetic import GeneratorConfig, emergency_crash_prob, generate


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    cfg = GeneratorConfig(n_drivers=12, trips_per_driver=3, seed=11, min_trip_s=60,
                          max_trip_s=90, style_mix=(1 / 3, 1 / 3, 1 / 3))
    generate(cfg, out, verbose=False)
    return read_telemetry(out / "telemetry"), read_trips(out / "trips.parquet"), \
        pd.read_parquet(out / "drivers_hidden.parquet")


def test_synthetic_trips_follow_the_shared_schema(sample):
    tel, trips, _ = sample
    assert validate_columns(tel.columns) == []
    assert validate_columns(trips.columns, TRIP_SCHEMA) == []
    assert len(trips) == 36
    assert set(trips["source"]) == {"synthetic"}
    assert set(tel["trip_id"]) == set(trips["trip_id"])


def test_readings_are_20_per_second(sample):
    tel, _, _ = sample
    one = tel[tel["trip_id"] == tel["trip_id"].iloc[0]].sort_values("t_s")
    assert np.allclose(np.diff(one["t_s"]), 0.05, atol=1e-4)
    gaps = one["ts"].diff().dropna().dt.total_seconds()
    assert np.allclose(gaps, 0.05, atol=0.002)


def test_values_are_physically_plausible(sample):
    tel, _, _ = sample
    clean = tel[tel["damage"] == 0]
    assert clean["speed_mps"].between(0, 50).all()
    assert clean["rpm"].between(600, 6100).all()
    assert clean["gear"].between(0, 5).all()
    assert clean["accel_lat_g"].abs().max() < 1.0
    assert clean["throttle"].between(0, 1).all() and clean["brake"].between(0, 1).all()


def test_aggressive_drivers_corner_harder_than_calm(sample):
    tel, trips, _ = sample
    lat = (tel[tel["damage"] == 0].groupby("trip_id")["accel_lat_g"]
           .apply(lambda s: s.abs().quantile(0.99)))
    by_style = trips.set_index("trip_id").join(lat)["accel_lat_g"].groupby(trips.set_index("trip_id")["style"]).mean()
    assert by_style["aggressive"] > by_style["normal"] > by_style["calm"]


def test_crashed_trips_end_soon_after_the_crash(sample):
    _, trips, _ = sample
    crashed = trips[trips["crashed"]]
    assert (crashed["duration_s"] <= crashed["crash_t_s"] + 5.06).all()
    assert trips.loc[~trips["crashed"], "crash_t_s"].isna().all()
    assert trips["true_crash_prob"].between(0, 1).all()


def test_generator_is_reproducible(tmp_path):
    cfg = GeneratorConfig(n_drivers=2, trips_per_driver=1, seed=5, min_trip_s=30, max_trip_s=40)
    generate(cfg, tmp_path / "a", verbose=False)
    generate(cfg, tmp_path / "b", verbose=False)
    a = read_telemetry(tmp_path / "a" / "telemetry")
    b = read_telemetry(tmp_path / "b" / "telemetry")
    pd.testing.assert_frame_equal(a, b)


def test_harder_emergency_stops_are_more_dangerous():
    p = emergency_crash_prob(np.array([0.3, 0.6, 0.8, 1.0]), np.ones(4))
    assert np.all(np.diff(p) > 0)
    assert p[2] == pytest.approx(0.5)


def test_write_rejects_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        write_telemetry(pd.DataFrame({"trip_id": ["x"]}), tmp_path / "x.parquet")
    assert "speed_mps" in TELEMETRY_SCHEMA.names


# ----------------------------------------------------------------------------- BeamNG logic


@pytest.mark.parametrize(
    "electrics,expected",
    [({"gear_index": 3}, 3), ({"gear": "N"}, 0), ({"gear": "R"}, -1), ({"gear": "D4"}, 4),
     ({"gear": 2.0}, 2), ({}, 0)],
)
def test_parse_gear(electrics, expected):
    assert bc.parse_gear(electrics) == expected


def test_personas_cover_all_styles():
    people = bc.make_personas(9)
    assert [p.style for p in people].count("aggressive") == 3
    calm = [p.aggression for p in people if p.style == "calm"]
    rough = [p.aggression for p in people if p.style == "aggressive"]
    assert max(calm) < min(rough)


class FakeSensors(dict):
    def __init__(self, car):
        super().__init__()
        self.car = car

    def poll(self):
        c = self.car
        theta = c.speed * c.t / c.radius
        heading = theta + np.pi / 2
        self["electrics"] = {"wheelspeed": c.speed, "rpm": 2500.0, "gear": "D3",
                             "throttle_input": 0.2, "brake_input": 0.0, "steering": 30.0}
        self["state"] = {"pos": (c.radius * np.cos(theta), c.radius * np.sin(theta), 0.0),
                         "vel": (c.speed * np.cos(heading), c.speed * np.sin(heading), 0.0),
                         "dir": (np.cos(heading), np.sin(heading), 0.0)}
        self["damage"] = {"damage": 5000.0 if c.t > c.crash_at else 10.0}
        self["gforces"] = {"gx": 0.0, "gy": c.speed**2 / c.radius, "gz": 9.81}


class FakeCar:
    """A car going round a circle at constant speed, crashing at `crash_at` seconds."""

    def __init__(self, speed=15.0, radius=60.0, crash_at=1e9):
        self.speed, self.radius, self.crash_at, self.t = speed, radius, crash_at, -0.05
        self.sensors = FakeSensors(self)


class FakeControl:
    def __init__(self, car):
        self.car = car

    def step(self, n):
        self.car.t += n / bc.PHYSICS_FPS


class FakeBeamNG:
    def __init__(self, car):
        self.control = FakeControl(car)


def test_record_trip_derives_sideways_g_on_a_circle():
    car = FakeCar(speed=15.0, radius=60.0)
    df, crash_t = bc.record_trip(FakeBeamNG(car), car, duration_s=10, crash_damage=1000)
    assert crash_t is None
    assert len(df) == 200  # 10 s x 20 per second
    middle = df.iloc[20:-20]
    assert middle["accel_lat_g"].abs().mean() == pytest.approx(15**2 / 60 / 9.81, rel=0.02)
    assert middle["accel_long_g"].abs().max() < 0.01
    assert (df["gear"] == 3).all()


def test_record_trip_stops_5s_after_a_crash():
    car = FakeCar(crash_at=4.0)
    df, crash_t = bc.record_trip(FakeBeamNG(car), car, duration_s=60, crash_damage=1000)
    assert crash_t == pytest.approx(4.05, abs=0.06)
    assert df["t_s"].max() == pytest.approx(crash_t + 5.0, abs=0.06)
    assert df["damage"].iloc[0] == 0  # damage counted from the start of the trip


def test_to_schema_matches_shared_format():
    car = FakeCar()
    df, _ = bc.record_trip(FakeBeamNG(car), car, duration_s=1, crash_damage=1000)
    tel = bc.to_schema(df, bc.make_personas(1)[0], "B000-T00", datetime(2026, 12, 19, tzinfo=UTC))
    assert validate_columns(tel.columns) == []
    assert tel["speed_limit_kph"].isna().all()
