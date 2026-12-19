# Stage 1 design: talk to the simulator

## Goal

Record labelled trips: the car's sensors 20 times a second, plus a label for how it was driven
(calm, normal, aggressive) and whether it crashed. Done when 50+ labelled trips are saved.

## One format for every trip (`collect/schema.py`)

Two Parquet tables:

- **telemetry**, one row per reading: trip, driver, vehicle, timestamp, seconds into the trip,
  speed, rpm, gear, throttle, brake, steering, forward and sideways acceleration (in g),
  position, road speed limit (empty when unknown) and cumulative damage.
- **trips**, one row per trip: who drove, the style label, start time, duration, distance,
  night or day, crashed or not, when.

Parquet stores columns with their types and compresses well (a 3-minute trip is about 150 KB).
Both sources write exactly this format, so later stages never need to know where a trip came
from.

## Source 1: BeamNG.tech (`collect/beamng_collector.py`)

Runs on the laptop. The licence came through on the IIT Madras student account, but the cloud
machine has no GPU or Windows, so the collector is written against the BeamNGpy 1.37 API and
tested with a fake simulator; it hasn't been run against the real thing yet. RUN_ON_LAPTOP.md
has the steps.

How it works:

1. Start BeamNG.tech, load West Coast USA, spawn an ETK800 at the spawn point from BeamNGpy's
   own example, and attach the Electrics, GForces and Damage sensors (State comes by default).
2. Turn on deterministic mode at 60 physics frames per second and pause. Each reading steps 3
   frames, so readings are exactly 0.05 s of *simulated* time apart even if the laptop is slow.
3. Each persona gets a style. The style sets BeamNG's AI: aggression (BeamNG's own 0..1 knob),
   a speed cap, and whether it must stay in its lane.
4. Forward and sideways acceleration are worked out from the car's velocity and heading
   (forward = change in speed along the nose; sideways = speed × turning rate). I don't know
   for sure which GForces axis is which or what units it uses, so `--check` prints both side by
   side to settle it with real data.
5. A crash is a damage jump above a threshold. The trip ends 5 seconds later.

## Source 2: synthetic drivers (`collect/synthetic.py`)

A stand-in so Stages 2-6 can be built and tested now, and a controlled test bed: because I
write the crash rule myself, I can check whether the model finds it.

- **Drivers** get hidden traits from their style: how far over the limit they cruise, how much
  sideways g they accept in corners, how hard they accelerate and brake, how close they follow,
  and when they change gear. Some traits have nothing to do with style: share of city driving,
  share of night driving, idling habit, and a hidden "distraction" factor no sensor can see.
- **Routes** are strings of 10 m road pieces: city (50 km/h, tight turns, traffic lights),
  highway (80-100 km/h, gentle curves) and hill roads (60 km/h, many bends).
- **Driving** uses the Stage 0 car: each 0.05 s the driver picks a target speed (limit plus
  their bias, slowed for the next bend or stop they can see coming), the engine's real limit
  in the chosen gear caps the acceleration, and F = ma moves the car.
- **Emergencies:** now and then the car ahead brakes suddenly. Drivers who follow closely need
  a harder stop; past about 0.8 g a crash becomes likely.
- **Crash rule:** a hazard per second that grows with speeding and with sideways g above
  0.30 g, ×1.5 at night, × the hidden distraction factor, plus the emergency-stop risk. The
  generator also stores each trip's true crash chance, which only a simulation can know; it is
  used to check pricing in Stage 5 and never as a feature.

**Crashes are far more common than in real life** (about 3% of trips instead of roughly one in
100,000), otherwise there would be nothing to learn from. Stage 5 rescales to an assumed real
claim rate.

## What this proves and what it doesn't

The synthetic data tests that the pipeline, features, model and pricing all work together. If
the model finds that aggressive driving is risky, it has found the rule I wrote. It says nothing
about real accident rates, and every result in this repo says so.

## Tests (`tests/test_collect.py`)

Schema, 20 Hz timing, plausible values, style ordering (aggressive drivers corner harder),
crashes end trips, reproducibility with a seed, gear parsing, persona spread, and the BeamNG
recording loop against a fake car driving in a circle (sideways g must equal v²/r).
