"""Three ways to score a driver's risk of crashing in their next trips.

1. Hand-made score: a weighted sum of a few standardised features. The weights were written
   down before looking at any results (docs/stage-4-design.md) - this is the "what would a
   sensible person guess" baseline the models have to beat.
2. Logistic regression: learns one weight per feature. Easy to explain.
3. LightGBM: many small decision trees added together. Can learn curves and interactions
   (e.g. speeding matters more at night) that a straight weighted sum can't.

All three output a probability. For the hand-made score that's done by fitting a one-variable
logistic regression on the training drivers (it changes the scale, not the ranking).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ..features.drivers import DRIVER_FEATURES

TARGET = "crash_next"

# Hand-made score: weights fixed in advance (sum to 1). Speeding share is missing for BeamNG
# trips; it then counts as average (z = 0).
HAND_WEIGHTS = {
    "harsh_brake_per_100km": 0.30,
    "harsh_accel_per_100km": 0.15,
    "harsh_corner_per_100km": 0.20,
    "speeding_share": 0.25,
    "overrev_share": 0.10,
}

# Count- and share-type features are very skewed; log1p squashes the long tail for the
# logistic regression (LightGBM doesn't care about scale).
SKEWED = ["harsh_brake_per_100km", "harsh_accel_per_100km", "harsh_corner_per_100km",
          "harsh_brake_per_hour", "prior_crashes", "km_observed"]


@dataclass
class HandScore:
    means: pd.Series
    stds: pd.Series
    calibration: LogisticRegression

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series) -> HandScore:
        cols = list(HAND_WEIGHTS)
        means, stds = X[cols].mean(), X[cols].std().replace(0, 1)
        score = cls._raw(X, means, stds)
        cal = LogisticRegression().fit(score.reshape(-1, 1), y)
        return cls(means, stds, cal)

    @staticmethod
    def _raw(X: pd.DataFrame, means: pd.Series, stds: pd.Series) -> np.ndarray:
        z = ((X[list(HAND_WEIGHTS)] - means) / stds).fillna(0.0)
        return z.to_numpy() @ np.array(list(HAND_WEIGHTS.values()))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self._raw(X, self.means, self.stds)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.calibration.predict_proba(self.score(X).reshape(-1, 1))[:, 1]
        return np.column_stack([1 - p, p])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        z = ((X[list(HAND_WEIGHTS)] - self.means) / self.stds).fillna(0.0)
        return z * pd.Series(HAND_WEIGHTS)


def logistic_model(alpha: float = 3.0, class_weight=None) -> Pipeline:
    """alpha = regularisation strength (bigger = smaller weights, less overfitting)."""
    other = [c for c in DRIVER_FEATURES if c not in SKEWED]
    prep = ColumnTransformer(
        [
            ("skewed", make_pipeline(SimpleImputer(strategy="median"),
                                     FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                     StandardScaler()), SKEWED),
            ("plain", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                    StandardScaler()), other),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", prep),
                     ("model", LogisticRegression(alpha=alpha, class_weight=class_weight, max_iter=2000))])


def lightgbm_model(n_estimators: int = 300, **overrides) -> lgb.LGBMClassifier:
    params = dict(
        n_estimators=n_estimators, learning_rate=0.02, num_leaves=4, max_depth=2,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=0, verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def logistic_contributions(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Each feature's push on the log-odds for each driver (weight x standardised value)."""
    prep, lr = model.named_steps["prep"], model.named_steps["model"]
    Z = prep.transform(X[DRIVER_FEATURES])
    names = prep.get_feature_names_out()
    contrib = pd.DataFrame(Z * lr.coef_[0], columns=names, index=X.index)
    return contrib[[c for c in names if c in DRIVER_FEATURES]]
