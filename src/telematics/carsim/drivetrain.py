"""Gearbox and wheels: turning engine torque into a push on the road.

The key idea: a gear ratio multiplies torque and divides speed by the same number.
1st gear has the biggest ratio, so it gives the biggest push but runs out of engine speed
(hits the redline) at a low road speed. 5th gear has the smallest ratio: a small push, but the
engine can keep up at high road speeds.
"""

from __future__ import annotations

import numpy as np

from .car import CarParams
from .engine import torque_nm

RPM_PER_RAD_S = 60.0 / (2 * np.pi)


def rpm_from_speed(car: CarParams, speed_mps, gear: int):
    """Engine speed for a road speed in a gear (no clutch slip)."""
    wheel_rad_s = np.asarray(speed_mps, dtype=float) / car.wheel_radius_m
    return wheel_rad_s * car.overall_ratio(gear) * RPM_PER_RAD_S


def speed_from_rpm(car: CarParams, rpm, gear: int):
    """Road speed (m/s) for an engine speed in a gear. The inverse of rpm_from_speed."""
    wheel_rad_s = np.asarray(rpm, dtype=float) / RPM_PER_RAD_S / car.overall_ratio(gear)
    return wheel_rad_s * car.wheel_radius_m


def wheel_force(car: CarParams, speed_mps, gear: int, throttle=1.0):
    """Push at the tyres (newtons) in a gear at a road speed.

    force = engine torque x overall ratio x efficiency / wheel radius

    Speeds where the engine would be below idle are treated as if the clutch is slipping at idle
    (that's how a car pulls away from 0). Speeds above the redline give 0 force.
    """
    speed = np.asarray(speed_mps, dtype=float)
    rpm = rpm_from_speed(car, speed, gear)
    rpm_used = np.maximum(rpm, car.idle_rpm)
    torque = torque_nm(car, rpm_used) * np.clip(throttle, 0.0, 1.0)
    force = torque * car.overall_ratio(gear) * car.drivetrain_efficiency / car.wheel_radius_m
    return np.where(rpm <= car.redline_rpm, force, 0.0)


def gear_for_speed(car: CarParams, speed_mps: float, upshift_rpm: float) -> int:
    """The highest gear that keeps the engine at or above a comfortable rpm after an upshift.

    A driver who shifts up early (low upshift_rpm) uses higher gears and lower rpm.
    A driver who shifts up late (high upshift_rpm) holds lower gears and revs the engine more.
    """
    for gear in range(1, car.n_gears + 1):
        if rpm_from_speed(car, speed_mps, gear) <= upshift_rpm:
            return gear
    return car.n_gears


def gears_for_speeds(car: CarParams, speed_mps, upshift_rpm):
    """Vectorised gear_for_speed for many speeds (and per-speed upshift points) at once."""
    speed = np.asarray(speed_mps, dtype=float)
    upshift = np.broadcast_to(np.asarray(upshift_rpm, dtype=float), speed.shape)
    gear = np.full(speed.shape, car.n_gears, dtype=np.int8)
    for g in range(car.n_gears, 0, -1):
        fits = rpm_from_speed(car, speed, g) <= upshift
        gear = np.where(fits, g, gear)
    return gear
