"""Stage 4 tests on a small made-up driver table with a known risk rule."""

import numpy as np
import pandas as pd
import pytest

from telematics.features.drivers import DRIVER_FEATURES
from telematics.risk.explain import reasons
from telematics.risk.models import HAND_WEIGHTS, HandScore, lightgbm_model, logistic_model
from telematics.risk.train import bootstrap_auc_gain, metrics


@pytest.fixture(scope="module")
def drivers():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame({c: rng.gamma(2.0, 1.0, n) for c in DRIVER_FEATURES})
    df["speeding_share"] = rng.uniform(0, 0.6, n)
    df["night_share"] = rng.uniform(0, 1, n)
    # Known rule: speeding matters a lot, and harsh braking matters only at night.
    logit = -2.5 + 5.0 * df["speeding_share"] + 0.8 * df["harsh_brake_per_100km"] * (df["night_share"] > 0.5)
    df["crash_next"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_weights_sum_to_one():
    assert sum(HAND_WEIGHTS.values()) == pytest.approx(1.0)


def test_hand_score_probabilities_and_ranking(drivers):
    hand = HandScore.fit(drivers, drivers["crash_next"])
    p = hand.predict_proba(drivers)[:, 1]
    assert ((p > 0) & (p < 1)).all()
    # Calibrating changes the scale, not the order.
    assert np.array_equal(np.argsort(p), np.argsort(hand.score(drivers)))
    assert hand.contributions(drivers).shape == (len(drivers), len(HAND_WEIGHTS))


def test_hand_score_treats_missing_speeding_as_average(drivers):
    hand = HandScore.fit(drivers, drivers["crash_next"])
    row = drivers.iloc[[0]].copy()
    row["speeding_share"] = np.nan
    assert hand.contributions(row)["speeding_share"].iloc[0] == 0.0


def test_models_learn_the_rule(drivers):
    train, test = drivers.iloc[:1000], drivers.iloc[1000:]
    y = train["crash_next"]
    lr = logistic_model().fit(train[DRIVER_FEATURES], y)
    gbm = lightgbm_model(n_estimators=300).fit(train[DRIVER_FEATURES], y)
    hand = HandScore.fit(train, y)
    auc = {name: metrics(test["crash_next"], p)["roc_auc"] for name, p in {
        "lr": lr.predict_proba(test[DRIVER_FEATURES])[:, 1],
        "gbm": gbm.predict_proba(test[DRIVER_FEATURES])[:, 1],
        "hand": hand.predict_proba(test)[:, 1]}.items()}
    assert auc["gbm"] > auc["hand"]
    assert auc["lr"] > auc["hand"]
    assert auc["gbm"] > 0.7


def test_lightgbm_handles_missing_values(drivers):
    X = drivers[DRIVER_FEATURES].copy()
    X.loc[:100, "speeding_share"] = np.nan
    gbm = lightgbm_model(n_estimators=20).fit(X, drivers["crash_next"])
    assert np.isfinite(gbm.predict_proba(X)[:, 1]).all()


def test_reasons_name_the_biggest_upward_pushes():
    contrib = pd.Series({"speeding_share": 0.9, "night_share": 0.2, "jerk_rms": -0.5})
    values = pd.Series({"speeding_share": 0.4, "night_share": 0.6, "jerk_rms": 1.0})
    ref = pd.Series({"speeding_share": 0.05, "night_share": 0.1, "jerk_rms": 2.0})
    out = reasons(contrib, values, ref, top=3)
    assert len(out) == 2
    assert out[0].startswith("speeding: 40% of moving time over the limit (typical driver: 5%")
    assert reasons(-contrib.abs(), values, ref) == ["no feature pushes the risk above average"]


def test_bootstrap_gain_is_positive_for_a_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    good = y + rng.normal(0, 0.5, 400)
    noise = rng.normal(0, 1, 400)
    gain = bootstrap_auc_gain(y, good, noise, n=300)
    assert gain["ci95"][0] > 0
    assert gain["share_of_resamples_model_better"] > 0.95
