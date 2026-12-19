"""Stage 2 tests. The first group needs nothing running; the `integration` group needs
`docker compose up -d` and runs with `pytest -m integration`."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telematics.collect import beamng_collector as bc
from telematics.stream.messages import decode, encode, validate
from telematics.stream.producer import row_to_message, to_epoch_ms
from telematics.stream.trips import TripSplitter, trip_id_for

NOW = 1_766_000_000_000  # Dec 2025, in milliseconds


def good(**over):
    msg = {"vehicle_id": "V1", "ts_ms": NOW, "speed_mps": 12.0, "rpm": 2000.0, "throttle": 0.3}
    msg.update(over)
    return msg


@pytest.mark.parametrize(
    "msg,reason",
    [
        (good(), None),
        (good(rpm=None), None),
        ("hello", "not a JSON object"),
        ({"vehicle_id": "V1", "speed_mps": 1.0}, "missing ts_ms"),
        (good(vehicle_id=""), "bad vehicle_id"),
        (good(ts_ms="yesterday"), "bad ts_ms"),
        (good(ts_ms=5), "ts_ms out of range"),
        (good(speed_mps=-1.0), "speed_mps out of range"),
        (good(throttle=1.5), "throttle out of range"),
        (good(rpm=float("nan")), "bad rpm"),
        (good(rpm=True), "bad rpm"),
    ],
)
def test_validate(msg, reason):
    assert validate(msg) == reason


def test_encode_decode_round_trip():
    assert decode(encode(good())) == good()


def test_splitter_starts_a_new_trip_after_a_long_gap():
    s = TripSplitter(gap_s=120)
    first, new1 = s.assign("V1", NOW)
    same, new2 = s.assign("V1", NOW + 119_000)
    later, new3 = s.assign("V1", NOW + 119_000 + 121_000)
    assert new1 and not new2 and new3
    assert first == same != later
    assert first == trip_id_for("V1", NOW)


def test_splitter_keeps_vehicles_apart():
    s = TripSplitter()
    a, _ = s.assign("V1", NOW)
    b, _ = s.assign("V2", NOW)
    assert a != b


def test_splitter_restores_open_trip_after_restart():
    s = TripSplitter()
    s.restore("V1", "V1-old", NOW - 50_000, NOW - 1_000)
    trip, new = s.assign("V1", NOW)
    assert trip == "V1-old" and not new


def test_row_to_message_turns_nan_into_null():
    row = {"vehicle_id": "V1", "driver_id": "D1", "trip_id": "T1", "gear": np.int8(3),
           **{k: 1.0 for k in ("t_s", "speed_mps", "rpm", "throttle", "brake", "steering_deg",
                               "accel_long_g", "accel_lat_g", "pos_x", "pos_y", "damage")},
           "speed_limit_kph": float("nan")}
    msg = row_to_message(row, NOW)
    assert msg["speed_limit_kph"] is None
    assert validate(json.loads(encode(msg))) is None


def test_epoch_ms():
    ts = pd.Series(pd.to_datetime(["2026-01-01T00:00:00.050Z"], utc=True))
    assert to_epoch_ms(ts)[0] == 1_767_225_600_050


def test_quick_accelerations_on_a_circle():
    prev = {"t_s": 0.0, "dir_x": 1.0, "dir_y": 0.0, "vel_x": 10.0, "vel_y": 0.0, "speed_mps": 10.0}
    turn = 10.0 * 0.05 / 50.0  # radius 50 m at 10 m/s for 0.05 s
    row = {"t_s": 0.05, "dir_x": math.cos(turn), "dir_y": math.sin(turn),
           "vel_x": 10 * math.cos(turn), "vel_y": 10 * math.sin(turn), "speed_mps": 10.0}
    lon, lat = bc.quick_accelerations(prev, row)
    assert lon == pytest.approx(0.0, abs=1e-9)
    assert lat == pytest.approx(100 / 50 / 9.81, rel=1e-6)


def test_stream_image_pins_match_main_requirements():
    root = Path(__file__).resolve().parents[1]

    def pins(name):
        out = {}
        for line in (root / name).read_text().splitlines():
            m = re.match(r"^([A-Za-z0-9_.\[\]-]+)==([^\s#]+)", line)
            if m:
                out[m.group(1).lower()] = m.group(2)
        return out

    main, stream = pins("requirements.txt"), pins("requirements-stream.txt")
    for package, version in stream.items():
        assert main.get(package) == version, package


# ----------------------------------------------------------------------------- integration


@pytest.mark.integration
def test_restart_loses_nothing(tmp_path):
    from telematics.collect.synthetic import GeneratorConfig, generate
    from telematics.stream import db
    from telematics.stream.check_pipeline import restart_test

    raw = tmp_path / "raw"
    generate(GeneratorConfig(n_drivers=4, trips_per_driver=2, seed=3, min_trip_s=60, max_trip_s=80),
             raw, verbose=False)
    with db.connect() as conn:
        db.ensure_schema(conn)
        conn.execute("TRUNCATE telemetry, trips")
    result = restart_test(str(raw), 8, tag=f"itest{np.random.randint(1e9)}")
    assert result["lost"] == 0
    assert result["trips_found"] == 8


@pytest.mark.integration
def test_bad_messages_go_to_dead_letter_topic():
    from telematics.stream.check_pipeline import bad_message_test

    result = bad_message_test(tag=f"itest{np.random.randint(1e9)}")
    assert result["in_dead_letter_topic"] == result["bad_sent"] == 4
