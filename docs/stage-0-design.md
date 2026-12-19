# Stage 0 design: car physics basics

## What this stage is for

Before reading a car's sensor data, I want to know where the numbers come from: why the engine
speed (rpm) jumps when the gear changes, why 1st gear pulls so hard, and what stops a car going
faster. Stage 0 is a tiny simulator in plain Python that answers those questions with plots.
Later stages reuse it: the synthetic driver generator (Stage 1) uses this gearbox to decide gear
and rpm, and the over-revving feature (Stage 3) uses the redline.

## The car

A made-up small petrol hatchback (`src/telematics/carsim/car.py`). The numbers are in the range of
a typical 1.2-litre car but are not any real model's specs.

| Part | Value |
|---|---|
| Peak torque | 113 N m at 4,200 rpm |
| Idle / redline | 800 / 6,000 rpm |
| Gear ratios | 3.545, 1.904, 1.233, 0.906, 0.719 |
| Final drive | 4.11 |
| Mass with driver | 1,075 kg |
| Wheel radius | 0.29 m |
| Drag | Cd 0.32, frontal area 2.1 m² |
| Rolling resistance | Crr 0.012 |

## The physics, one step at a time

1. **Engine torque** comes from a curve: a few measured points with straight lines in between
   (`engine.torque_nm`). Outside idle..redline the engine makes no torque.
2. **Power** = torque × angular speed. Torque peaks in the middle, but power keeps rising almost
   to the redline because the engine is turning faster.
3. **Gearbox.** The overall ratio in a gear = gear ratio × final drive. It **multiplies torque**
   and **divides speed** by the same number:
   - engine rpm = (road speed / wheel radius) × overall ratio × 60 / 2π
   - push at the wheels = engine torque × overall ratio × efficiency / wheel radius
4. **Forces against the car:** air drag (0.5 × ρ × Cd × A × v², grows with speed squared) plus
   rolling resistance (Crr × m × g, roughly constant).
5. **F = ma:** each 0.05 s step, a = (push − resistance) / mass and speed += a × dt. During a
   gear change (0.3 s) there is no push.

## Why 1st gear pulls hardest and the top gear goes fastest

- 1st gear's overall ratio is 14.57 against 2.96 in 5th, so it multiplies the engine's torque
  almost five times more: about 5,100 N of push against about 1,000 N.
- But the same ratio means the engine reaches 6,000 rpm at just 45 km/h in 1st. Past that the
  engine can't spin faster, so 1st gear is useless above 45 km/h.
- 5th gear divides speed the least, so at the redline it would be doing 222 km/h.

## What the plots actually showed (the honest part)

`python -m telematics.carsim.report` writes three plots to `reports/figures/`. With this car:

| Gear | Biggest push | Top speed | Limited by |
|---|---|---|---|
| 1 | 5,109 N | 45 km/h | redline |
| 2 | 2,744 N | 84 km/h | redline |
| 3 | 1,777 N | 129 km/h | redline |
| 4 | 1,306 N | 176 km/h | redline |
| 5 | 1,036 N | 169 km/h | drag |

0–100 km/h takes 12.5 s and peak power is 59.7 kW.

**5th is not the fastest gear for this car. 4th is.** In 5th, the push from the wheels falls
below drag + rolling resistance at 169 km/h, long before the engine reaches its redline. 5th is a
tall "cruising" gear: at 100 km/h the engine turns slowly and uses less fuel, but there isn't
enough power left over to keep accelerating. Many small cars really are like this.

With 30% more torque (`report.py` prints this too), 5th becomes the fastest gear at 191 km/h,
because the engine now has enough power to push past 176 km/h. So "5th is fastest" is true
*only when the engine has enough power to beat drag in 5th*.

## Tests

`tests/test_carsim.py` checks the things this note claims: torque matches the measured points,
power = torque × angular speed, rpm ↔ speed round-trips, 1st gear pushes hardest at the same speed,
each higher gear reaches a higher redline speed, drag grows with v², F = ma holds with no drag,
4th beats 5th for this engine, a 30% stronger engine makes 5th the fastest, and 0–100 km/h is in a
plausible range.

## Layout decision

The open question was `src/carsim` or a simple `stage0` folder. I went with one package,
`src/telematics/`, and one sub-package per stage (`carsim`, `collect`, `stream`, ...). The
imports stay the same in tests, scripts and the API (`from telematics.carsim import ...`), and
`pip install -e .` makes it importable from anywhere.
