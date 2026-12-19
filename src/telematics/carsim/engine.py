"""The engine: how much twisting force (torque) it makes at each engine speed."""

from __future__ import annotations

import numpy as np

from .car import CarParams


def torque_nm(car: CarParams, rpm):
    """Engine torque at full throttle, in newton metres.

    Below idle or above the redline the engine is outside its working range, so torque is 0 there.
    Between the measured points we draw straight lines (linear interpolation).
    """
    rpm = np.asarray(rpm, dtype=float)
    t = np.interp(rpm, car.torque_curve_rpm, car.torque_curve_nm)
    working = (rpm >= car.idle_rpm) & (rpm <= car.redline_rpm)
    return np.where(working, t, 0.0)


def power_kw(car: CarParams, rpm):
    """Engine power in kilowatts. Power = torque x angular speed (rad/s)."""
    rpm = np.asarray(rpm, dtype=float)
    omega = rpm * 2 * np.pi / 60.0
    return torque_nm(car, rpm) * omega / 1000.0
