# BUILD LOG

Every problem I hit, what I tried and what worked. Newest stage at the bottom.

## Setup

- Python 3.12 virtual environment with pip:
  `py -3.12 -m venv .venv` (Windows) or `python3.12 -m venv .venv`, then
  `pip install -r requirements.txt` and `pip install -e .`
- `pip install -e .` installs the `telematics` package in "editable" mode: Python imports it
  straight from `src/`, so a change to the code is used at once without reinstalling.
- pytest finds the code through `pythonpath = ["src"]` in `pyproject.toml`, so tests work even
  before the editable install.
- Tests that need Docker (Redpanda + TimescaleDB) are marked `integration` and skipped by default.
  Run them with `pytest -m integration` after `docker compose up -d`.

## Stage 0: car physics

- **Problem: the force-by-gear plot had overlapping labels.** I first wrote each gear's top
  speed as a text label on the curve; four of them landed on top of each other near 170 km/h.
  Fix: a dot at each gear's top speed and the numbers in the legend instead.
- **Surprise: 5th is not the fastest gear.** I expected the plot to show 5th as fastest. It
  showed 4th tops out at 176 km/h (redline) and 5th only 169 km/h (drag wins first). I checked the
  sums by hand at 176 km/h: drag ≈ 0.5 × 1.2 × 0.32 × 2.1 × 49² ≈ 968 N, rolling ≈ 127 N, total
  ≈ 1,095 N; push in 4th at 6,000 rpm ≈ 95 × 3.72 × 0.9 / 0.29 ≈ 1,098 N. So 4th only *just*
  reaches its redline, and 5th's push is lower at every speed above about 150 km/h. I kept the
  result and added a "30% more torque" comparison that shows when 5th does become fastest.
- **Pulling away from 0.** At 0 km/h the engine would be at 0 rpm in gear, which makes no torque.
  Real cars slip the clutch. I treat any speed below idle rpm as "engine at idle, clutch
  slipping", which gives the flat start of each curve in the plot.
- **Ruff complained about long lines** in plot titles; I allowed long lines (E501) in
  `pyproject.toml` rather than splitting titles awkwardly.

## Stage 1: recording trips

- **BeamNG licence.** The first application (with a personal email address) was refused because it wasn't an
  academic address; the second, on the IIT Madras student account, was approved. BeamNG.tech
  needs Windows and a GPU, so the collector was written and tested here against a fake
  simulator, and RUN_ON_LAPTOP.md covers the real run.
- **Synthetic stand-in, problem 1: cars took corners at over 1 g.** The driver aimed for the
  safe corner speed of the 10 m piece they were *on*, so they only started braking once they were
  already in the bend. Fix: look ahead about 1.2 seconds of road and aim for the slowest safe
  speed in that stretch. After the fix, each driver's 99th-percentile sideways g sits just
  above their own comfort limit (0.24 g calm, up to 0.57 g aggressive).
- **Problem 2: the simulation was slow in a plain Python loop.** One trip at a time meant about
  40 million loop steps. Fix: simulate a whole batch of trips together; every variable is a numpy
  array with one slot per trip, so one loop step moves all of them. 1,200 trips take about
  4 seconds.
- **Problem 3: timezone warning** when turning trip start times into numpy dates. Fixed by
  converting to UTC first and dropping the timezone only for the arithmetic.
- **BeamNGpy detail:** the State sensor (position, velocity, heading) is attached to every
  vehicle automatically; attaching it again raises an error, so the collector only adds
  Electrics, GForces and Damage.
- **Unknown I'll check on the laptop:** which GForces axis is forward and what unit it uses. To
  avoid guessing, accelerations are worked out from velocity and heading; `--check` prints the
  comparison.

## Stage 2: streaming pipeline

- **Image registry blocked.** The first `docker pull` used `docker.redpanda.com`, which the build
  machine's network didn't allow. The same official image is on Docker Hub as
  `redpandadata/redpanda`, so the compose file uses that.
- **Bug found by the restart check: the restarted processor stored nothing.** I killed the
  processor with SIGKILL (no goodbye to Redpanda), started a new one, and it sat idle and exited.
  Cause: Redpanda still thought the dead consumer owned the partitions and waits for its
  *session timeout* (45 s by default) before handing them on. The new processor gave up after
  6 s of silence. Fix: `session.timeout.ms=6000` with a heartbeat every 1.5 s, and the new
  processor waits 15 s. After the fix: 0 lost, 1,000 duplicates skipped.
- **Bug found by the delay check: 2,402 of 12,010 live readings missing.** Not a pipeline bug:
  the test picked 10 random trips, and some belonged to the same car. Played at the same time and
  stamped with the same "now", two trips of one car produced identical (vehicle, timestamp) keys,
  and the database correctly kept only one. Fix: live mode plays one trip per vehicle.
- **Docker build couldn't reach PyPI from inside the build container** on the cloud machine
  (its network proxy uses its own certificate). That's specific to that machine; I built a
  test copy with the certificate added (not committed) to check the image works, and the
  committed Dockerfile is the normal one for the laptop.
- `requirements-stream.txt` repeats a few pins from `requirements.txt` to keep the image small;
  a test fails if the two ever disagree.

## Stage 3: trip features

- **"Cornering g" first used the 95th percentile of sideways g over all moving time.** Calm and
  aggressive drivers looked the same, because most moving time is on straight roads, where
  everyone is near 0 g. The 99th percentile captures the corners. Renamed to `p99_lat_g`.
- **My own speeding test failed:** I set the first half of a test trip to 57.6 km/h in a 50 zone
  and expected 50% speeding, but the rest of the trip was at the default 72 km/h, which is also
  speeding. The code was right; the test trip was wrong.
- **SQL and Python agree.** Writing the same feature twice was a good check: I expected
  off-by-one differences in where an event starts, but the counts matched on all 60 sample
  trips, including the 3 that crashed.
- 12,000 trips (38 million readings) take about 10 seconds, one Parquet file at a time.

## Stage 4: risk score

- **First result: LightGBM lost to my hand-made score** (cross-validated AUC 0.741 vs 0.756), and
  logistic regression only just beat it. I tried smaller trees and slower learning on the
  training folds only (never the test drivers): LightGBM improved a little but stayed behind.
- **Was the test too small?** 600 test drivers had about 93 crashes, and the bootstrap interval
  for "logistic minus hand" was −0.013 to +0.023, so I couldn't tell. I doubled the main pool to
  2,000 drivers, then built a learning curve on a separate 8,000-driver population with 2,000
  test drivers. There, logistic regression beat the hand score by 0.037 AUC (interval 0.023 to
  0.051), and LightGBM caught up with it at about 4,000 training drivers. Lesson: with a few
  hundred positives, check the confidence interval before claiming a winner.
- **sklearn 1.10 deprecated `C`** in LogisticRegression in favour of `alpha = 1 / C`
  (regularisation strength). Switched to `alpha`.
- **SHAP changed its output for LightGBM** (list of arrays vs one array, with a warning). Using
  `explainer(X).values` and handling both shapes fixed it.
- **`get_feature_names_out` failed** on the logistic pipeline because `FunctionTransformer(np.log1p)`
  doesn't know its output names. `feature_names_out="one-to-one"` tells it they're unchanged.
- **Nonsense reasons.** A calm driver's top "reason" was "night driving: 0% of trips", because
  the logistic weight on night share came out slightly negative. A push that small isn't a
  reason, so pushes under 0.05 log-odds are now left out, and that driver gets "no feature pushes
  the risk above average".
- The 8,000-driver population's raw readings (11 GB) were deleted after building its features;
  `python -m telematics.collect.synthetic --drivers 8000 --seed 99 --out data/raw/synthetic_large`
  recreates them.

## Stage 5: pricing

- **Surprise: behaviour pricing collected less money than flat pricing** on the 100 drivers
  (₹491k vs ₹538k). Two reasons: 54 of 100 drivers hit the 0.7× floor (synthetic risk differences
  are huge, up to 6× the average), and this fleet happens to have fewer aggressive drivers than
  the training pool, so the flat price is a bit high for it. I added "rebalancing" (one factor
  so the book collects what the model expects) and kept the result: on a fixed group of
  customers behaviour pricing isn't a money-maker. Its value appears in the adverse-selection
  scenario, where the flat insurer's loss ratio goes from 62% to 124%.
- **Wider caps are fairer but jumpy.** With limits 0.3×-4×, swapping one trip for a very
  aggressive one raised the median driver's premium by 59%. Six trips is too little driving.
- **Probabilities vs rates.** I first divided probabilities to get "relative risk". A driver at
  p = 0.6 would then be only 4× one at p = 0.15, when as rates (−ln(1 − p)) it's 5.6×. Switched
  to rates.
- `scorer.quote` fills any missing feature with NaN, so the API also works for BeamNG drivers
  without speed limits.

## Stage 6: dashboard

- **The live pit wall crashed on a reading with no rpm.** The database still held the test
  message from the Stage 2 bad-message check (a valid reading with only speed). Formatting
  `None` as a number raised an error. Every gauge now shows a dash for a missing value, which is
  what a real car with a missing sensor needs anyway.
- **Streamlit warned that `use_container_width` is going away**; switched to `width="stretch"`.
- **End-to-end test.** Rather than test the dashboard with hand-made fixtures, the test builds a
  tiny synthetic world and runs the real training and pricing code on it first. It caught
  nothing new, but it's the one test that proves the stages fit together.
- Added `python -m telematics.pipeline` to run every offline step in order.
