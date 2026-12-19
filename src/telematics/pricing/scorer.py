"""Load the trained risk model and quote premiums for drivers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..risk.explain import reasons
from ..risk.models import HandScore, logistic_contributions
from .engine import Assumptions, behaviour_premium, expected_loss, relative_risk

DEFAULT_MODEL = "models/risk_model.joblib"


@dataclass
class Scorer:
    bundle: dict
    assumptions: Assumptions

    @classmethod
    def load(cls, path: str | Path | None = None, assumptions: Assumptions | None = None) -> Scorer:
        path = path or os.environ.get("MODEL_PATH", DEFAULT_MODEL)
        return cls(joblib.load(path), assumptions or Assumptions())

    @property
    def features(self) -> list[str]:
        return self.bundle["features"]

    def risk(self, drivers: pd.DataFrame, model: str | None = None) -> np.ndarray:
        name = model or self.bundle["chosen"]
        m = self.bundle["models"][name]
        if isinstance(m, HandScore):
            return m.predict_proba(drivers)[:, 1]
        return m.predict_proba(drivers[self.features])[:, 1]

    def relative(self, drivers: pd.DataFrame, model: str | None = None) -> np.ndarray:
        name = model or self.bundle["chosen"]
        return relative_risk(self.risk(drivers, name), self.bundle["train_mean_rate"][name])

    def contributions(self, drivers: pd.DataFrame) -> pd.DataFrame:
        name = self.bundle["chosen"]
        m = self.bundle["models"][name]
        if name == "logistic":
            return logistic_contributions(m, drivers)
        if name == "hand":
            return m.contributions(drivers)
        import shap

        values = shap.TreeExplainer(m)(drivers[self.features]).values
        if values.ndim == 3:
            values = values[:, :, 1]
        return pd.DataFrame(values, columns=self.features, index=drivers.index)

    def quote(self, drivers: pd.DataFrame) -> pd.DataFrame:
        """One row per driver: risk, relative risk, expected loss, premium and reasons."""
        drivers = drivers.copy()
        for col in self.features:
            if col not in drivers:
                drivers[col] = np.nan
        a = self.assumptions
        p = self.risk(drivers)
        rel = relative_risk(p, self.bundle["train_mean_rate"][self.bundle["chosen"]])
        premium = behaviour_premium(rel, a)
        contrib = self.contributions(drivers)
        out = pd.DataFrame(
            {
                "risk_next_6_trips": p,
                "relative_risk": rel,
                "expected_claims_per_year": a.claim_frequency * rel,
                "expected_loss_inr": expected_loss(rel, a),
                "premium_inr": premium,
                "flat_premium_inr": a.base_premium,
                "at_floor": rel <= a.floor,
                "at_cap": rel >= a.cap,
            },
            index=drivers.index,
        )
        ref = self.bundle["reference"]
        out["reasons"] = [reasons(contrib.loc[i], drivers.loc[i], ref) for i in drivers.index]
        return out
