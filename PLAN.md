# PLAN: car telematics and pay-how-you-drive insurance

This is the file I keep updating. If it disagrees with any other note, trust this one.

## The goal

Most car insurance prices people by the car, its age and the city. Two people with the same car pay
the same even if one drives calmly and the other brakes hard at every signal. Pay-how-you-drive
insurance uses the driving itself to set the price.

This project is a small end-to-end version of that: a simulated car streams its sensor data, the
system scores how it is being driven, and a pricing engine turns the score into a premium.

**Main question:** does pricing by driving behaviour work out better for an insurer than charging
everyone the same, and is it fair to drivers?

## Architecture

```
BeamNG.tech (AI drivers: calm, normal, aggressive)     synthetic driver generator (stand-in)
        |  about 20 readings a second                         |  same Parquet schema
        v                                                     v
Collector (Python, BeamNGpy) -----> Parquet files (labelled trips) <-----+
        |
        v
Redpanda (Kafka-compatible message queue)
        |
        v
Stream processor (check the data, split it into trips)
        |
        v
TimescaleDB (time-series database)
        |
        v
Trip features ----> Risk score ----> Pricing engine (FastAPI)
        |                |                  |
        +----------------+------------------+
                         v
         Streamlit dashboard: live pit wall, driver report card, insurer view
```

## Phase 1: ready for interviews by February 2027

| Stage | What gets built | Done when | Status |
|---|---|---|---|
| 0. Car physics basics | Tiny car simulator: torque curve, gear ratios, drag, F = ma | My own plot shows why 1st gear pulls hardest and 5th is fastest | Built: plots + 17 tests. Finding: 4th, not 5th, is fastest for this engine |
| 1. Talk to the simulator | BeamNGpy collector + synthetic stand-in, Parquet trips | 50+ labelled trips saved | Synthetic: 60-trip sample + 12,000-trip pool + 100-driver fleet. BeamNG collector written and tested with a fake simulator; real run is on the laptop (RUN_ON_LAPTOP.md) |
| 2. Streaming pipeline | Redpanda, stream processor, TimescaleDB in Docker Compose | Live driving reaches the DB within a second, a restart loses nothing | Built and checked: p95 delay 0.21 s, 0 readings lost after a hard kill |
| 3. Trip features | Harsh events per 100 km, cornering g, over-revving, speeding, idling, smoothness | One chart separates aggressive and calm drivers | Built: jerkiness separates calm from aggressive with AUC 0.98 (synthetic); SQL version matches Python |
| 4. Driver risk score | Hand-made score, logistic regression, LightGBM, SHAP | Model beats the hand-made score on unseen drivers, every score has reasons | Built. Logistic regression beats the hand score by 0.037 AUC on 2,000 unseen drivers (95% CI 0.023-0.051); on the smaller main split the gain (0.005) is within noise. Synthetic. |
| 5. Pricing engine | Expected loss, premium with floor and cap, 100-driver comparison, fairness, API | One-page memo with real numbers | Built: docs/pricing-memo.md. Behaviour pricing is fairer and protects against adverse selection (flat insurer's loss ratio 62% -> 124%), but didn't earn more on a fixed book. Synthetic. |
| 6. Dashboard | One Streamlit app with three views | Works on project data | Built: one Streamlit app with pit wall, report card and insurer view; all three render in tests |

(Statuses are updated at the end of each stage. "Built" means code, tests and a design note are
committed. Every result so far comes from synthetic drivers; see the README.)

## Phase 2: after February

- Stage 7, car doctor: fault detection (z-scores, Isolation Forest, a time-series model).
- Stage 8, used-car health report and F1 lab (FastF1 comparison).

## Decisions

| Decision | Why |
|---|---|
| Car data from BeamNG.tech | No real car. Free for non-commercial use, controllable from Python. |
| Synthetic driver generator as a stand-in | Lets every later stage run before real BeamNG trips exist. Same Parquet schema, so real trips drop straight in. |
| venv and pip, not uv or conda | Common choice; moving to uv later is easy. |
| Add packages one stage at a time, exact versions | Anyone who clones gets the tested setup. |
| Simulator recordings stay out of git | They get big and can be recorded again. |
| Code in `src/telematics/`, one sub-package per stage | One installable package, imports stay the same from tests, scripts and the API. |
| Harsh-event limits: brake < -0.30 g, accel > 0.25 g, cornering > 0.40 g, held 0.5 s | Common telematics ranges; see docs/stage-3-design.md. |
| Streamlit, not Grafana | One Python app for all three views; Grafana can come later for the live view. |
| Risk target: crash in the driver's *next* trips, features from *earlier* trips | That's what an insurer actually does: price the future from the past. Also stops the crash itself leaking into the features. |

## Risks

- **Simulated drivers aren't real people.** If the generator makes aggressive drivers crash more
  and the model finds that, it only proves the pipeline works. It says nothing about real accident
  rates. Every result must say so.
- **Crashes may be rare or too easy to predict.** The model has to beat a simple hand-made score
  on drivers it never saw.
- **Claim costs are made up.** Every assumption is stated and the memo shows what happens when
  they change.
- **Not enough time.** If behind, the dashboard shrinks to one page first.

## Next

1. On the laptop: install BeamNG.tech, run the `--check` drive, then record 54+ labelled trips
   (RUN_ON_LAPTOP.md).
2. Run the Stage 3 chart on the real trips and compare with the synthetic one.
3. Create the GitHub repo, push, and watch the first GitHub Actions run.
4. Credibility weighting so one bad trip can't swing a price (pricing memo, recommendation 1).
