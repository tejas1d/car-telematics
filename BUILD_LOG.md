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
