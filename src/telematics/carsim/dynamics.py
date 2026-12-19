"""Forces against the car, top speed, and F = ma over time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .car import AIR_DENSITY, CarParams, G
from .drivetrain import rpm_from_speed, speed_from_rpm, wheel_force


def resistance_force(car: CarParams, speed_mps):
    """Forces holding the car back on a flat road (newtons).

    - Air drag grows with speed squared: 0.5 x air density x Cd x frontal area x v^2
    - Rolling resistance from the tyres is roughly constant: Crr x mass x g
    """
    v = np.asarray(speed_mps, dtype=float)
    drag = 0.5 * AIR_DENSITY * car.drag_coefficient * car.frontal_area_m2 * v**2
    rolling = car.rolling_resistance * car.mass_kg * G
    return drag + rolling


def top_speed_in_gear(car: CarParams, gear: int) -> tuple[float, str]:
    """Highest steady speed in a gear (m/s) and what limits it.

    Returns (speed, reason) where reason is "redline" (the engine runs out of rpm) or "drag"
    (the push from the wheels can't beat air drag + rolling resistance any more).
    """
    v_redline = float(speed_from_rpm(car, car.redline_rpm, gear))
    v = np.linspace(0.1, v_redline, 4000)
    surplus = wheel_force(car, v, gear) - resistance_force(car, v)
    if surplus[-1] > 0:
        return v_redline, "redline"
    first_negative = int(np.argmax(surplus <= 0))
    return float(v[first_negative]), "drag"


@dataclass
class AccelerationRun:
    t: np.ndarray  # seconds
    speed: np.ndarray  # m/s
    gear: np.ndarray
    rpm: np.ndarray
    accel: np.ndarray  # m/s^2


def simulate_acceleration(
    car: CarParams,
    duration_s: float = 40.0,
    dt: float = 0.05,
    shift_rpm: float | None = None,
    shift_time_s: float = 0.3,
) -> AccelerationRun:
    """Full-throttle run from standstill, changing up at shift_rpm (default: the redline).

    Each step uses Newton's second law: a = (wheel force - resistance) / mass,
    then speed += a x dt. While a gear change is happening there is no push from the engine.
    """
    shift_rpm = car.redline_rpm if shift_rpm is None else shift_rpm
    n = int(duration_s / dt) + 1
    t = np.arange(n) * dt
    speed = np.zeros(n)
    gears = np.ones(n, dtype=int)
    rpm = np.zeros(n)
    accel = np.zeros(n)
    gear, shifting_until, v = 1, -1.0, 0.0
    for i in range(n):
        if gear < car.n_gears and rpm_from_speed(car, v, gear) >= shift_rpm:
            gear += 1
            shifting_until = t[i] + shift_time_s
        push = 0.0 if t[i] < shifting_until else float(wheel_force(car, v, gear))
        a = (push - float(resistance_force(car, v))) / car.mass_kg
        if v <= 0 and a < 0:
            a = 0.0
        speed[i], gears[i], accel[i] = v, gear, a
        rpm[i] = max(float(rpm_from_speed(car, v, gear)), car.idle_rpm)
        v = max(v + a * dt, 0.0)
    return AccelerationRun(t=t, speed=speed, gear=gears, rpm=rpm, accel=accel)


def time_to_speed(run: AccelerationRun, target_mps: float) -> float | None:
    """First time (s) the run reaches target speed, or None if it never does."""
    reached = np.nonzero(run.speed >= target_mps)[0]
    return float(run.t[reached[0]]) if reached.size else None
