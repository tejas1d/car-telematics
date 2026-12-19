"""Make the Stage 0 plots and print the numbers behind them.

Run:  python -m telematics.carsim.report            (writes PNGs to reports/figures/)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .car import CarParams, default_car  # noqa: E402
from .drivetrain import speed_from_rpm, wheel_force  # noqa: E402
from .dynamics import (  # noqa: E402
    resistance_force,
    simulate_acceleration,
    time_to_speed,
    top_speed_in_gear,
)
from .engine import power_kw, torque_nm  # noqa: E402

KMH = 3.6


def plot_engine(car: CarParams, out: Path) -> Path:
    rpm = np.linspace(car.idle_rpm, car.redline_rpm, 300)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(rpm, torque_nm(car, rpm), color="#1f6feb", lw=2, label="Torque (N m)")
    ax1.set_xlabel("Engine speed (rpm)")
    ax1.set_ylabel("Torque (N m)", color="#1f6feb")
    ax2 = ax1.twinx()
    ax2.plot(rpm, power_kw(car, rpm), color="#d1242f", lw=2, label="Power (kW)")
    ax2.set_ylabel("Power (kW)", color="#d1242f")
    ax1.set_title("Engine: torque peaks in the middle, power keeps rising until near the redline")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "stage0_engine_torque_power.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_gears(car: CarParams, out: Path) -> Path:
    v_max = float(speed_from_rpm(car, car.redline_rpm, car.n_gears))
    v = np.linspace(0.5, v_max, 600)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, car.n_gears))
    for gear in range(1, car.n_gears + 1):
        f = wheel_force(car, v, gear)
        mask = f > 0
        top, why = top_speed_in_gear(car, gear)
        label = f"Gear {gear}: tops out at {top * KMH:.0f} km/h ({why})"
        ax.plot(v[mask] * KMH, f[mask], color=colors[gear - 1], lw=2, label=label)
        ax.plot(top * KMH, float(wheel_force(car, top, gear)), "o", color=colors[gear - 1])
    ax.plot(v * KMH, resistance_force(car, v), "k--", lw=2, label="Drag + rolling resistance")
    ax.set_xlabel("Road speed (km/h)")
    ax.set_ylabel("Push at the wheels (N)")
    ax.set_title("Each gear trades push for speed\n(dots: highest speed in that gear, set by the redline or by drag)")
    ax.set_ylim(0, None)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "stage0_wheel_force_by_gear.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_acceleration(car: CarParams, out: Path) -> Path:
    run = simulate_acceleration(car)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(run.t, run.speed * KMH, lw=2)
    for gear in range(2, car.n_gears + 1):
        idx = np.nonzero(run.gear == gear)[0]
        if idx.size:
            ax.axvline(run.t[idx[0]], color="grey", lw=0.8, ls=":")
            ax.text(run.t[idx[0]], 5, f"{gear}", fontsize=8, color="grey")
    t100 = time_to_speed(run, 100 / KMH)
    ax.set_title(f"Full throttle from standstill: 0-100 km/h in {t100:.1f} s (dotted lines = gear changes)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (km/h)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "stage0_acceleration_run.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summary(car: CarParams) -> str:
    lines = ["Gear | overall ratio | biggest push (N) | best accel (m/s^2) | top speed (km/h) | limited by"]
    rpm = np.linspace(car.idle_rpm, car.redline_rpm, 500)
    for gear in range(1, car.n_gears + 1):
        v = speed_from_rpm(car, rpm, gear)
        f = wheel_force(car, v, gear)
        best = float(np.max(f - resistance_force(car, v)))
        top, why = top_speed_in_gear(car, gear)
        lines.append(
            f"{gear} | {car.overall_ratio(gear):.2f} | {np.max(f):.0f} | {best / car.mass_kg:.2f}"
            f" | {top * KMH:.0f} | {why}"
        )
    run = simulate_acceleration(car)
    lines.append(f"0-100 km/h: {time_to_speed(run, 100 / KMH):.1f} s")
    lines.append(f"Peak power: {np.max(power_kw(car, rpm)):.1f} kW")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/figures")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    car = default_car()
    for p in (plot_engine(car, out), plot_gears(car, out), plot_acceleration(car, out)):
        print("wrote", p)
    print(summary(car))
    stronger = replace(car, torque_curve_nm=tuple(t * 1.3 for t in car.torque_curve_nm))
    print("\nWhat if the engine made 30% more torque?")
    print(summary(stronger))


if __name__ == "__main__":
    main()
