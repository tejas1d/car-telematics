"""The whole pipeline on a tiny synthetic world: generate -> features -> train -> price -> dashboard.

Slower than the unit tests (about half a minute), but it's the test that proves the stages fit
together.
"""

import json
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from telematics.collect.synthetic import GeneratorConfig, generate
from telematics.features.build import build
from telematics.pricing import fleet
from telematics.risk import train


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    generate(GeneratorConfig(n_drivers=150, trips_per_driver=12, seed=21, min_trip_s=60,
                             max_trip_s=90, style_mix=(0.3, 0.3, 0.4)), root / "pool", verbose=False)
    generate(GeneratorConfig(n_drivers=20, trips_per_driver=12, seed=22, min_trip_s=60,
                             max_trip_s=90, driver_prefix="F"), root / "fleet", verbose=False)
    for name in ("pool", "fleet"):
        build(root / name, verbose=False).to_parquet(root / f"{name}_features.parquet", index=False)
    (root / "reports" / "figures").mkdir(parents=True)
    train.main(["--features", str(root / "pool_features.parquet"), "--model-out", str(root / "model.joblib"),
                "--reports", str(root / "reports")])
    fleet.main(["--fleet-features", str(root / "fleet_features.parquet"),
                "--fleet-hidden", str(root / "fleet" / "drivers_hidden.parquet"),
                "--pool-features", str(root / "pool_features.parquet"),
                "--model", str(root / "model.joblib"), "--reports", str(root / "reports")])
    return root


def test_training_report(world):
    report = json.loads((world / "reports" / "stage4_metrics.json").read_text())
    assert report["n_drivers"] == 150
    assert report["chosen"] in ("logistic", "lightgbm")
    for name in ("hand", "logistic", "lightgbm"):
        assert 0 <= report["test"][name]["roc_auc"] <= 1


def test_pricing_report(world):
    report = json.loads((world / "reports" / "stage5_pricing.json").read_text())
    assert report["fleet_drivers"] == 20
    flat = report["portfolio"]["flat"]
    assert flat["revenue_inr"] == pytest.approx(20 * report["base_premium_inr"])
    premiums = pd.read_csv(world / "reports" / "stage5_fleet_premiums.csv")
    a = report["assumptions"]
    assert premiums["premium_behaviour"].between(report["base_premium_inr"] * a["floor"] - 0.01,
                                                 report["base_premium_inr"] * a["cap"] + 0.01).all()


@pytest.mark.parametrize("view", ["Live pit wall", "Driver report card", "Insurer view"])
def test_dashboard_views_render(world, view, monkeypatch):
    monkeypatch.setenv("DASH_RAW", str(world / "fleet"))
    monkeypatch.setenv("DASH_TRIP_FEATURES", str(world / "fleet_features.parquet"))
    monkeypatch.setenv("DASH_PRICING", str(world / "reports" / "stage5_pricing.json"))
    monkeypatch.setenv("DASH_PREMIUMS", str(world / "reports" / "stage5_fleet_premiums.csv"))
    monkeypatch.setenv("MODEL_PATH", str(world / "model.joblib"))
    monkeypatch.setenv("PGPORT", "1")  # no database: the pit wall replays a recorded trip
    app = os.path.join(os.path.dirname(__file__), "..", "src", "telematics", "dashboard", "app.py")
    at = AppTest.from_file(app, default_timeout=120)
    at.run()
    at.radio[0].set_value(view).run()
    assert not at.exception, [e.value for e in at.exception]
    if view != "Insurer view":
        assert len(at.metric) >= 4
