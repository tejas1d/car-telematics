"""Stage 0: a tiny car simulator in plain Python (engine, gearbox, forces, F = ma)."""

from .car import CarParams, default_car
from .drivetrain import (
    gear_for_speed,
    rpm_from_speed,
    speed_from_rpm,
    wheel_force,
)
from .dynamics import resistance_force, simulate_acceleration, top_speed_in_gear
from .engine import power_kw, torque_nm

__all__ = [
    "CarParams",
    "default_car",
    "torque_nm",
    "power_kw",
    "rpm_from_speed",
    "speed_from_rpm",
    "wheel_force",
    "gear_for_speed",
    "resistance_force",
    "top_speed_in_gear",
    "simulate_acceleration",
]
