# Stage 4 design: driver risk score

## Goal

Give every driver a risk score with reasons. Done when a model beats a simple hand-made score
on drivers it never saw, and every score comes with reasons.

## What is predicted

From each driver's **first 6 trips** (features, Stage 3): did they crash in their **next 6
trips**? 15.6% of the 2,000 synthetic drivers did (33% of aggressive, 15% of normal, 7% of calm). A crash is
rare and noisy: a careful driver can be unlucky and a reckless one lucky, so no score can be
close to perfect.

**The ceiling.** The synthetic generator knows each driver's true crash chance. Ranking drivers
by that true chance gives ROC AUC 0.83 on the test drivers. No model can expect to beat that;
it's the yardstick for "how much signal is there at all".

## The three scores (`risk/models.py`)

1. **Hand-made score.** Standardise five features and add them with weights I fixed *before*
   seeing any results: harsh braking 0.30, speeding 0.25, harsh cornering 0.20, harsh
   acceleration 0.15, over-revving 0.10. A one-variable logistic regression turns the score into a
   probability (changes the scale, not the order).
2. **Logistic regression.** One weight per feature, learned. Skewed counts get `log1p` first,
   everything is standardised, missing values (speeding for BeamNG) are filled with the median
   plus a "was missing" flag. Regularisation strength picked by cross-validation.
3. **LightGBM.** Small trees (depth 2, 4 leaves, at least 50 drivers per leaf) added together.
   Can learn curves and interactions. Number of trees picked by cross-validation. Handles
   missing values itself.

## Honest evaluation (`risk/train.py`)

- Drivers split 70/30 (1,400 / 600, same crash rate in both). The 600 test drivers are only
  scored once, at the end.
- All choices (regularisation, tree count, which model prices) use 5-fold cross-validation on
  the 1,400 training drivers. The lowest cross-validated log loss picked **logistic
  regression** for pricing.
- Test results get bootstrap confidence intervals: resample the 600 test drivers 2,000 times
  and see how often the model beats the hand score.

### Results on the 600 test drivers (synthetic)

| Score | ROC AUC | PR AUC | Brier | Log loss |
|---|---|---|---|---|
| Hand-made | 0.738 | 0.288 | 0.126 | 0.403 |
| Logistic regression | 0.743 | 0.302 | 0.122 | 0.389 |
| LightGBM | 0.733 | 0.299 | 0.122 | 0.391 |
| *Ceiling (true risk)* | *0.832* | | | |

Logistic regression's AUC gain over the hand score is +0.005, 95% CI −0.013 to +0.023: it was
ahead in 71% of the bootstrap resamples, which is **not enough to say it's better**. Its
probabilities are better (lower Brier and log loss), because it's calibrated on more features.

### More drivers settle it (`risk/learning_curve.py`)

600 test drivers with ~93 crashes is a small test. So I generated a separate population of
8,000 synthetic drivers (different seed), kept 2,000 for testing and trained on 500 to 6,000:

| Training drivers | Hand-made | Logistic regression | LightGBM |
|---|---|---|---|
| 500 | 0.676 | 0.702 | 0.663 |
| 1,000 | 0.676 | 0.705 | 0.678 |
| 2,000 | 0.676 | 0.710 | 0.702 |
| 4,000 | 0.676 | 0.713 | 0.710 |
| 6,000 | 0.676 | 0.713 | 0.708 |

(Test AUC, mean of 3 random training samples; ceiling 0.794 on this test set.)

- With 6,000 training drivers, logistic regression beats the hand score by **+0.037 AUC (95% CI
  +0.023 to +0.051)** and LightGBM by +0.031 (+0.018 to +0.045). Both were ahead in every
  bootstrap resample. **This meets the "done when", on synthetic drivers.**
- LightGBM is *worse* than the hand score with 500 drivers and only catches up with logistic
  regression around 4,000. Trees need more data; with a signal this close to a straight line,
  logistic regression is the better choice at this size.
- The hand score is the same at every size because it learns nothing.
- The two populations give different absolute AUCs (0.74 vs 0.68 for the hand score) with the
  same generator. That's what test-set noise looks like at a few hundred crashes.

## Class imbalance

Only 15.6% of drivers crash in their next 6 trips. Two common fixes are "balanced" class weights and resampling. I
tried balanced weights on the logistic regression: AUC was unchanged (0.741 vs 0.743), but the
average predicted crash chance jumped from 16% to 44% when the real rate is 15.5%, and Brier
got much worse (0.208 vs 0.122). Pricing needs honest probabilities, so the plain model is
used, and PR AUC is reported alongside ROC AUC because it pays attention to the rare class.

## Reasons for every score (`risk/explain.py`)

- **LightGBM:** SHAP values. For each driver, each feature gets a push up or down on the
  log-odds, and the pushes add up to the prediction. `reports/figures/stage4_shap_beeswarm.png`
  shows jerkiness, harsh cornering, harsh braking and cornering g push hardest.
- **Logistic regression:** weight × standardised value, which is exactly its own version of
  the same idea.
- **Hand score:** weight × z-score.

The top three upward pushes become sentences, compared with the typical training driver, e.g.
for the riskiest test driver: "jerky driving: 3.32 m/s³ (typical driver: 1.76 m/s³)",
"over-revving: 13.4% of the time (typical driver: 0.0%)", "cornering force: 0.49 g in the
hardest corners (typical driver: 0.31 g)". Pushes under 0.05 log-odds aren't mentioned, so a
low-risk driver gets "no feature pushes the risk above average" rather than made-up reasons.

## What this does and doesn't show

The generator's crash rule depends on speeding, cornering, following distance and night
driving, so models that find those are finding the rule I wrote. This shows the evaluation is
honest and the models work; it says nothing about which real drivers crash.
