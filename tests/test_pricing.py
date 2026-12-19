"""Stage 5 tests: pricing rules, the claim simulation and the API."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from telematics.features.drivers import DRIVER_FEATURES
from telematics.pricing.engine import (
    Assumptions,
    behaviour_premium,
    crash_rate,
    expected_loss,
    flat_premium,
    relative_risk,
    simulate_claims,
)
from telematics.pricing.fleet import rebalance
from telematics.risk.models import HandScore, lightgbm_model, logistic_model

A = Assumptions()


def test_base_premium():
    assert A.base_premium == pytest.approx(0.07 * 50_000 / 0.65)


def test_premium_respects_floor_and_cap():
    p = behaviour_premium([0.1, 1.0, 9.0], A)
    np.testing.assert_allclose(p, A.base_premium * np.array([0.7, 1.0, 1.6]))


def test_average_driver_pays_the_flat_premium():
    assert behaviour_premium([1.0], A)[0] == pytest.approx(flat_premium(1, A)[0])


def test_relative_risk_of_the_average_rate_is_one():
    p = np.array([0.1, 0.2, 0.3])
    mean_rate = crash_rate(p).mean()
    assert relative_risk(p, mean_rate).mean() == pytest.approx(1.0)
    assert crash_rate([0.0])[0] == 0.0


def test_expected_loss_scales_with_risk():
    assert expected_loss([2.0], A)[0] == pytest.approx(2 * 0.07 * 50_000)


def test_simulated_claims_match_the_assumptions_on_average():
    claims = simulate_claims(np.ones(200), A, years=2000, seed=3)
    assert claims.mean() == pytest.approx(A.expected_loss_avg, rel=0.05)
    assert (claims >= 0).all()


def test_rebalance_hits_the_model_expected_need():
    rel = np.array([0.2, 1.0, 3.0])
    prem, factor = rebalance(behaviour_premium(rel, A), rel, A)
    needed = expected_loss(rel, A).sum() / A.target_loss_ratio
    assert prem.sum() == pytest.approx(needed)
    assert factor > 0


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({c: rng.gamma(2.0, 1.0, n) for c in DRIVER_FEATURES})
    X["speeding_share"] = rng.uniform(0, 0.5, n)
    y = pd.Series((rng.random(n) < 0.1 + 0.6 * X["speeding_share"]).astype(int))
    models = {"hand": HandScore.fit(X, y), "logistic": logistic_model().fit(X[DRIVER_FEATURES], y),
              "lightgbm": lightgbm_model(n_estimators=30).fit(X[DRIVER_FEATURES], y)}
    rates = {k: float(crash_rate(m.predict_proba(X if k == "hand" else X[DRIVER_FEATURES])[:, 1]).mean())
             for k, m in models.items()}
    path = tmp_path_factory.mktemp("model") / "risk_model.joblib"
    joblib.dump({"chosen": "logistic", "models": models, "features": DRIVER_FEATURES,
                 "reference": X.median(), "train_mean_rate": rates}, path)
    import os

    os.environ["MODEL_PATH"] = str(path)
    from telematics.pricing import api

    api.get_scorer.cache_clear()
    yield TestClient(api.app)
    api.get_scorer.cache_clear()
    del os.environ["MODEL_PATH"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_assumptions_are_public(client):
    body = client.get("/assumptions").json()
    assert body["cap"] == 1.6 and "synthetic" in body["note"]


def test_a_speeder_pays_more_than_a_careful_driver(client):
    careful = client.post("/quote", json={"speeding_share": 0.0}).json()
    speeder = client.post("/quote", json={"speeding_share": 0.45}).json()
    assert speeder["premium_inr"] > careful["premium_inr"]
    assert A.base_premium * A.floor - 0.01 <= careful["premium_inr"] <= A.base_premium * A.cap + 0.01
    assert isinstance(speeder["reasons"], list) and speeder["reasons"]


def test_quote_from_trips(client):
    trip = {"duration_s": 600, "distance_km": 8.0, "harsh_brake_count": 2, "harsh_accel_count": 0,
            "harsh_corner_count": 1, "p99_lat_g": 0.3, "max_brake_g": 0.4, "overrev_share": 0.0,
            "speeding_share": None, "idle_share": 0.1, "jerk_rms": 1.5}
    r = client.post("/quote/trips", json=[trip, trip])
    assert r.status_code == 200
    assert r.json()["premium_inr"] > 0


def test_empty_trip_list_is_rejected(client):
    assert client.post("/quote/trips", json=[]).status_code == 422
