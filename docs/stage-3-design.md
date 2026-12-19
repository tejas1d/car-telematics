# Stage 3 design: trip features

## Goal

Turn 20 readings a second into a handful of numbers per trip that describe *how* it was driven.
Done when one chart clearly separates aggressive and calm drivers.

## The features (`features/trip_features.py`)

| Feature | Meaning | Why an insurer cares |
|---|---|---|
| Harsh braking per 100 km | Episodes below −0.30 g lasting ≥ 0.5 s | Late braking, following too close |
| Harsh acceleration per 100 km | Episodes above +0.25 g lasting ≥ 0.5 s | Impatient driving |
| Harsh cornering per 100 km | Sideways g beyond ±0.40 g for ≥ 0.5 s | Taking bends too fast |
| Harsh braking per hour | Same events per hour instead of per km | City driving covers few km per hour, so "per km" inflates city drivers' rates; this is the fairer comparison |
| Cornering g (99th percentile) | How hard the hardest 1% of moving time pushes sideways | Smooth measure of corner speed |
| Max braking g | The single hardest stop | Near misses |
| Over-revving share | Time above 90% of the redline (5,400 rpm) | Mechanical stress, aggressive gear use |
| Speeding share | Moving time more than 10% over the limit | Speed is the biggest crash factor; empty when the limit is unknown (BeamNG) |
| Idling share | Time stopped with the engine running | Fuel cost, not safety (a control: it should *not* separate styles) |
| Jerkiness | RMS of the change in forward acceleration (m/s³) | Smooth drivers change acceleration gently |

**The limits.** Commercial telematics apps use limits in roughly these ranges for cars:
braking −0.3 to −0.4 g, acceleration +0.25 to +0.3 g, cornering 0.35 to 0.45 g. I picked
values at the sensitive end so short synthetic trips still produce events. They are constants at
the top of the file, so changing them is one line. Requiring 0.5 s stops a single noisy reading
counting as an event.

**Crashes are cut out.** The last 2 seconds before a crash and everything after are dropped, so
the crash itself (up to 10 g) never counts as "harsh braking". Otherwise the features would be
predicting crashes by seeing them.

## Driver table (`features/drivers.py`)

Each driver's **first 6 trips** become one row of features (distance- or time-weighted), plus
night share, km observed and crashes in those trips. Their **next 6 trips** give the outcome:
did they crash? That's how an insurer works (last year's driving prices next year), and it keeps
each crash out of its own features.

## The same features in SQL (`features/sql/trip_features.sql`)

The core features also run inside TimescaleDB:

- `LAG(...) OVER (PARTITION BY trip_id ORDER BY ts)` asks "was the previous reading flagged?"
  A reading that is flagged when the previous one wasn't starts an event.
- A running `SUM` of those starts gives every run of flagged readings an id (the
  "gaps and islands" trick), then `GROUP BY run HAVING count(*) >= 10` keeps runs of 0.5 s+.
- `percentile_cont(0.99) WITHIN GROUP (...)` gives the cornering percentile.

An integration test loads synthetic trips into TimescaleDB and checks the SQL and Python
versions agree on every trip. On the 60-trip sample (3 of them crashed) the counts matched
exactly and distances agreed to 0.00001 km.

## Result (synthetic drivers, `python -m telematics.features.chart`)

`reports/figures/stage3_style_separation_synthetic.png`, 2,000 drivers, first 6 trips each.
AUC = chance that a random aggressive driver scores higher than a random calm one.

| Feature | Calm vs aggressive AUC |
|---|---|
| Jerkiness | 0.98 |
| Cornering g | 0.94 |
| Speeding share | 0.93 |
| Harsh accelerations / 100 km | 0.89 |
| Harsh braking / 100 km | 0.85 |
| Idling share (control) | 0.52 |

Jerkiness separates the styles almost perfectly, and idling, which the generator doesn't link to
style, barely separates them at all, as it should. These are synthetic drivers whose behaviour I
wrote, so this shows the features measure what they're meant to. Real BeamNG trips will be the
real test.
