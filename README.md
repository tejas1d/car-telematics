# Car telematics and pay-how-you-drive insurance

A small end-to-end version of usage-based car insurance: a car streams its sensor data, the
system scores how it is being driven, and a pricing engine turns the score into a premium.

**Main question:** does pricing by driving behaviour work out better for an insurer than charging
everyone the same, and is it fair to drivers?

> **Every result below comes from synthetic drivers.** The BeamNG.tech collector is written and
> tested against a fake simulator but hasn't recorded real trips yet (see
> [RUN_ON_LAPTOP.md](RUN_ON_LAPTOP.md)). The synthetic generator's crash rule is one I wrote, so
> when a model "finds" that aggressive driving is risky, it is recovering that rule. That proves
> the pipeline, features, models and pricing work together. **It says nothing about real accident
> rates.** Claim costs are made up and every assumption is listed with its sensitivity.

## How it fits together

```
BeamNG.tech + BeamNGpy (laptop)        synthetic drivers on the Stage 0 car (stand-in)
        |   ~20 readings a second              |   same Parquet format
        v                                      v
   Parquet trips (labelled calm / normal / aggressive)
        |
        v
   Redpanda (Kafka-compatible) --> stream processor --> TimescaleDB      [Docker Compose]
                                    (checks, trips,      (hypertable,
                                     dead-letter topic)   SQL features)
        |
        v
   Trip features --> driver risk score --> pricing engine (FastAPI)
   (harsh events,    (hand-made / logistic  (expected loss, floor & cap,
    cornering g,      regression / LightGBM, 100-driver comparison,
    speeding, ...)    SHAP reasons)          fairness checks)
        |
        v
   Streamlit dashboard: live pit wall, driver report card, insurer view
```

## Results so far (all real runs, all synthetic data)

| Stage | What was built | Result |
|---|---|---|
| 0. Car physics | Engine torque curve, 5-speed gearbox, drag, rolling resistance, F = ma | 1st gear pushes 5,109 N vs 1,036 N in 5th. 0-100 km/h in 12.5 s. **4th, not 5th, is the fastest gear** for this ~60 kW car (176 vs 169 km/h): drag beats 5th first. With 30% more torque, 5th wins (191 km/h). |
| 1. Recording trips | BeamNGpy collector (deterministic 20 Hz, AI personas, crash detection) + synthetic drivers | 2,000-driver training pool (24,000 trips, 78 million readings) and a separate 100-driver pricing fleet. BeamNG: written and tested, not yet run. |
| 2. Streaming | Redpanda → processor → TimescaleDB, at-least-once + idempotent writes | Processor killed with SIGKILL mid-load: **0 of 123,355 readings lost**, 1,000 duplicates skipped. Live delay with 10 cars: **median 0.12 s, 95th percentile 0.21 s**. 4 of 4 bad messages sent to the dead-letter topic. |
| 3. Trip features | Harsh events per 100 km/hour, cornering g, over-revving, speeding, idling, jerkiness; Python and SQL (window functions) | Calm vs aggressive AUC: jerkiness 0.98, cornering g 0.94, speeding 0.93; idling (a control) 0.52. SQL matches Python on every test trip. |
| 4. Risk score | Hand-made score vs logistic regression vs LightGBM, SHAP reasons | On 2,000 unseen drivers, logistic regression beats the hand score by **+0.037 AUC (95% CI 0.023-0.051)**. On the smaller 600-driver split the gain (+0.005) was within noise. LightGBM only catches up at ~4,000 training drivers. |
| 5. Pricing | Expected loss, premium with floor 0.7× and cap 1.6×, 10,000 simulated years, fairness, FastAPI | Behaviour pricing didn't earn more on a fixed book (loss ratio 68% vs 62% flat), but if a competitor prices by behaviour, the flat insurer keeps the 33 riskiest drivers and its **loss ratio rises to 124%**. Calm drivers pay 2.4× their fair premium under flat pricing, 1.7× under behaviour pricing. See the [pricing memo](docs/pricing-memo.md). |
| 6. Dashboard | One Streamlit app: live pit wall, driver report card, insurer view | All three views render on project data (tested). |

<p>
<img src="reports/figures/stage0_wheel_force_by_gear.png" width="49%">
<img src="reports/figures/stage3_style_separation_synthetic.png" width="49%">
<img src="reports/figures/stage4_learning_curve.png" width="49%">
<img src="reports/figures/stage5_premium_vs_true_risk.png" width="49%">
</p>

Details, numbers and the reasoning behind each choice are in the design notes:
[stage 0](docs/stage-0-design.md) · [stage 1](docs/stage-1-design.md) ·
[stage 2](docs/stage-2-design.md) · [stage 3](docs/stage-3-design.md) ·
[stage 4](docs/stage-4-design.md) · [stage 5](docs/stage-5-design.md) ·
[stage 6](docs/stage-6-design.md). Everything that went wrong on the way is in
[BUILD_LOG.md](BUILD_LOG.md).

## Run it

Python 3.12. On Windows use `py -3.12` and `.venv\Scripts\Activate.ps1`.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env            # Windows: copy .env.example .env
```

**All offline stages on synthetic data** (about 5 minutes and 3 GB in `data/`, or `--quick`):

```
python -m telematics.pipeline
```

**Streaming pipeline** (needs Docker):

```
docker compose up -d --wait
python -m telematics.stream.producer --raw data/raw/synthetic_fleet --trips 20
python -m telematics.stream.processor --max-idle 10
python -m telematics.stream.check_pipeline --reset     # restart + delay + bad-message checks
python -m telematics.features.sql_features             # trip features computed in SQL
```

`docker compose --profile app up -d` also runs the processor in its own container.

**Pricing API:**

```
uvicorn telematics.pricing.api:app --reload            # then open http://localhost:8000/docs
```

**Dashboard:**

```
streamlit run src/telematics/dashboard/app.py
```

**Tests:**

```
pytest                     # 88 tests, under a minute
pytest -m integration      # 3 more, need docker compose up -d
ruff check src tests
```

**Real trips from BeamNG.tech:** see [RUN_ON_LAPTOP.md](RUN_ON_LAPTOP.md).

## Project layout

```
src/telematics/
  carsim/      Stage 0  engine, gearbox, forces, plots
  collect/     Stage 1  shared trip format, BeamNG collector, synthetic drivers
  stream/      Stage 2  messages, trip splitting, processor, producer, TimescaleDB schema
  features/    Stage 3  trip and driver features, SQL version, style chart
  risk/        Stage 4  three scores, training and evaluation, reasons, learning curve
  pricing/     Stage 5  pricing rules, fleet comparison, API
  dashboard/   Stage 6  Streamlit app
  pipeline.py           runs every offline step
tests/                  unit, integration and end-to-end tests
docs/                   one design note per stage + the pricing memo
reports/                result files (JSON, CSV) and figures from the runs above
```

## What's honest and what's not (yet)

- **Synthetic drivers aren't real people.** Their crash rule, risk spread and crash rate (about
  3% of trips, to have enough crashes to learn from) are mine. Real BeamNG trips will test the
  features; real claims would be needed to test the risk model.
- **Claim costs are made up:** 7 claims per 100 drivers a year, ₹50,000 average claim, 65% target
  loss ratio. The memo shows what changes when they're wrong.
- **BeamNG doesn't report speed limits**, so speeding is empty for real trips.
- **The 100-driver book is small**; group fairness numbers rest on 14-75 drivers per group.
- No age, gender or other personal data is used anywhere: only driving.

## Phase 2 (after February 2027)

- Stage 7, car doctor: fault detection (z-scores, then Isolation Forest, then a time-series model).
- Stage 8, used-car health report and an F1 lab comparing simulator laps with FastF1 telemetry.
