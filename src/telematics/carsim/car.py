"""The numbers that describe one car.

These are made-up values in the range of a typical small 1.2-litre petrol hatchback. They are not
the specs of any real model. Change them and every plot and result changes with them.
"""

from __future__ import annotations

from dataclasses import dataclass

G = 9.81  # gravity, m/s^2
AIR_DENSITY = 1.2  # kg/m^3 at sea level, about 20 C


@dataclass(frozen=True)
class CarParams:
    # Engine: torque (N m) measured at a few engine speeds (rpm). Values in between are
    # interpolated in engine.torque_nm.
    torque_curve_rpm: tuple[float, ...] = (800, 1500, 2500, 3500, 4200, 5000, 6000)
    torque_curve_nm: tuple[float, ...] = (70, 85, 100, 110, 113, 108, 95)
    idle_rpm: float = 800.0
    redline_rpm: float = 6000.0

    # Gearbox: how many times the engine turns for one turn of the gearbox output, per gear.
    gear_ratios: tuple[float, ...] = (3.545, 1.904, 1.233, 0.906, 0.719)
    final_drive: float = 4.11  # extra reduction in the differential
    drivetrain_efficiency: float = 0.90  # share of engine torque that reaches the wheels

    # Body and tyres
    mass_kg: float = 1075.0  # car (1000 kg) + driver (75 kg)
    wheel_radius_m: float = 0.29
    drag_coefficient: float = 0.32  # Cd
    frontal_area_m2: float = 2.1
    rolling_resistance: float = 0.012  # Crr

    @property
    def n_gears(self) -> int:
        return len(self.gear_ratios)

    def overall_ratio(self, gear: int) -> float:
        """Total reduction from engine to wheel in a gear (gears are numbered from 1)."""
        if not 1 <= gear <= self.n_gears:
            raise ValueError(f"gear must be between 1 and {self.n_gears}, got {gear}")
        return self.gear_ratios[gear - 1] * self.final_drive


def default_car() -> CarParams:
    return CarParams()
