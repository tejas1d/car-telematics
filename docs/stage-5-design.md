# Stage 5 design: pricing engine

## Goal

Turn risk scores into premiums, compare behaviour pricing with flat pricing on 100 drivers,
check fairness, and serve prices from an API. Done when a one-page memo compares the two methods
with real numbers: see [pricing-memo.md](pricing-memo.md).

## The rules (`pricing/engine.py`)

```
relative risk  = driver's crash rate / average crash rate of the training drivers
                 (crash rate = -ln(1 - p), p = chance of a crash in the next 6 trips)
expected loss  = claim frequency x relative risk x average claim cost
premium        = base premium x relative risk, kept between floor and cap
base premium   = claim frequency x average claim cost / target loss ratio
loss ratio     = claims paid / premiums collected
```

Why `-ln(1 - p)`? The model predicts "at least one crash in 6 trips". If crashes happen at a
steady rate, that chance is 1 − e^(−rate), so rate = −ln(1 − p). Rates can be compared and
multiplied; probabilities can't (a driver at p = 0.6 isn't "twice" one at 0.3).

| Assumption | Value | Where it comes from |
|---|---|---|
| Claim frequency | 7% a year | Made up, a plausible order of magnitude for own-damage cover |
| Average claim | ₹50,000 | Made up |
| Claim cost spread (std/mean) | 1.0 | Made up, used for the simulation |
| Target loss ratio | 65% | Made up; the other 35% covers expenses and profit |
| Floor / cap | 0.7× / 1.6× the base | My choice; the memo shows wider limits |

Every one of these is in `Assumptions` and the API's `/assumptions` endpoint, and the memo
shows what happens when they change.

**Rebalancing.** The floor and cap cut some premiums down and some up, so the total no longer
matches expected losses. One "off-balance" factor (0.97 here) scales everyone so the book
collects what the *model* expects it needs. It never uses the true risk.

## The 100-driver comparison (`pricing/fleet.py`)

- 100 drivers from a separate generator run (seed 2027), never used in training.
- True risk comes from the generator; 10,000 years of claims are simulated from it (Poisson
  claim counts, log-normal claim costs).
- Methods compared: flat, behaviour (model), behaviour rebalanced, and behaviour with the
  hand-made score.
- **Fairness:** premium ÷ fair premium for each group (1.00 = the group pays for its own risk),
  by style, by city/highway driving and by night driving. No age, gender or other personal data
  is used anywhere; the risk model only sees driving.
- **Adverse selection:** drivers a behaviour-pricing competitor would charge at least ₹300 less
  leave; what happens to the flat insurer?
- **Stability:** replace each driver's smoothest trip with one very aggressive trip and
  re-price.
- **Sensitivity:** real claim frequency/cost different from assumed; real drivers less different
  from each other than synthetic ones; three floor/cap settings.

Results are in the memo, `reports/stage5_pricing.json`, `reports/stage5_fleet_premiums.csv` and
`reports/figures/stage5_premium_vs_true_risk.png`. The model ranks the 100 drivers' true risk
with Spearman correlation 0.67 (hand-made score: 0.60).

## API (`pricing/api.py`)

`uvicorn telematics.pricing.api:app --reload`, then http://localhost:8000/docs.

- `POST /quote` with driver features → risk, relative risk, expected claims, expected loss,
  premium, flat premium, floor/cap flags, top reasons, and a note that it's synthetic.
- `POST /quote/trips` with a list of trip features → the same (summarises the trips first).
- `GET /assumptions`, `GET /health`.

Checked by hand on the trained model: a jerky, fast-cornering speeder got relative risk 3.6
(capped at ₹8,615) with reasons "jerky driving 3.00 m/s³ (typical 1.76)", "cornering force
0.48 g (typical 0.31)", "hardest stop 0.90 g (typical 0.56)"; a smooth driver got 0.25 (floor,
₹3,769) and "no feature pushes the risk above average".
