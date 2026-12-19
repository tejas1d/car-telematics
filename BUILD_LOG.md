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
