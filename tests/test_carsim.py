"""Stage 0 tests: the physics should behave the way the design note says it does."""

from dataclasses import replace

import numpy as np
import pytest

from telematics.carsim import (
    default_car,
    gear_for_speed,
    power_kw,
    resistance_force,
    rpm_from_speed,
    simulate_acceleration,
    speed_from_rpm,
    top_speed_in_gear,
    torque_nm,
    wheel_force,
)
from telematics.carsim.drivetrain import gears_for_speeds
from telematics.carsim.dynamics import time_to_speed

CAR = default_car()


def test_torque_matches_measured_points_and_is_zero_outside_range():
    for rpm, nm in zip(CAR.torque_curve_rpm, CAR.torque_curve_nm, strict=True):
        assert torque_nm(CAR, rpm) == pytest.approx(nm)
    assert torque_nm(CAR, 500) == 0.0
    assert torque_nm(CAR, 7000) == 0.0


def test_power_is_torque_times_angular_speed():
    rpm = 4200
    expected_kw = 113 * rpm * 2 * np.pi / 60 / 1000
    assert power_kw(CAR, rpm) == pytest.approx(expected_kw)


@pytest.mark.parametrize("gear", [1, 2, 3, 4, 5])
def test_rpm_and_speed_are_inverses(gear):
    speeds = np.array([1.0, 10.0, 25.0])
    back = speed_from_rpm(CAR, rpm_from_speed(CAR, speeds, gear), gear)
    np.testing.assert_allclose(back, speeds)


def test_first_gear_pulls_hardest_at_the_same_speed():
    v = 30 / 3.6  # 30 km/h works in every gear (idle clutch slip below that)
    forces = [float(wheel_force(CAR, v, g)) for g in range(1, 6)]
    assert forces == sorted(forces, reverse=True)


def test_each_higher_gear_reaches_a_higher_speed_at_the_redline():
    redline_speeds = [float(speed_from_rpm(CAR, CAR.redline_rpm, g)) for g in range(1, 6)]
    assert redline_speeds == sorted(redline_speeds)


def test_no_force_above_the_redline():
    over = float(speed_from_rpm(CAR, CAR.redline_rpm + 100, 1))
    assert wheel_force(CAR, over, 1) == 0.0


def test_top_speed_in_fifth_is_limited_by_drag_with_this_engine():
    top5, why5 = top_speed_in_gear(CAR, 5)
    top4, why4 = top_speed_in_gear(CAR, 4)
    assert why5 == "drag"
    assert why4 == "redline"
    # The honest Stage 0 finding: with only about 60 kW, 4th is the fastest gear.
    assert top4 > top5


def test_a_stronger_engine_makes_fifth_the_fastest_gear():
    strong = replace(CAR, torque_curve_nm=tuple(t * 1.3 for t in CAR.torque_curve_nm))
    tops = [top_speed_in_gear(strong, g)[0] for g in range(1, 6)]
    assert max(tops) == tops[4]


def test_resistance_grows_with_speed_squared():
    rolling = float(resistance_force(CAR, 0.0))
    d10 = float(resistance_force(CAR, 10.0)) - rolling
    d20 = float(resistance_force(CAR, 20.0)) - rolling
    assert d20 == pytest.approx(4 * d10)


def test_f_equals_ma_without_drag():
    # With no drag and no rolling resistance, constant force means constant acceleration.
    car = replace(CAR, drag_coefficient=0.0, rolling_resistance=0.0)
    run = simulate_acceleration(car, duration_s=1.0, dt=0.01)
    expected = float(wheel_force(car, 0.0, 1)) / car.mass_kg  # idle torque, clutch slipping
    assert run.accel[1] == pytest.approx(expected, rel=1e-6)


def test_acceleration_run_is_plausible_for_a_small_hatchback():
    run = simulate_acceleration(CAR)
    t100 = time_to_speed(run, 100 / 3.6)
    assert t100 is not None and 8 < t100 < 18
    assert np.all(np.diff(run.gear) >= 0)  # never shifts down at full throttle


def test_gear_choice_depends_on_shift_point():
    v = 50 / 3.6
    early = gear_for_speed(CAR, v, upshift_rpm=2000)
    late = gear_for_speed(CAR, v, upshift_rpm=5000)
    assert early > late


def test_vectorised_gear_choice_matches_scalar():
    speeds = np.linspace(0, 45, 50)
    vec = gears_for_speeds(CAR, speeds, 3000)
    scalar = [gear_for_speed(CAR, v, 3000) for v in speeds]
    assert list(vec) == scalar
