"""Pricing API.

Run:   uvicorn telematics.pricing.api:app --reload
Docs:  http://localhost:8000/docs  (FastAPI writes interactive docs from the code)

POST /quote        driver features (as made by features/drivers.py) -> premium with reasons
POST /quote/trips  a driver's trip features (one dict per trip) -> premium with reasons
GET  /assumptions  every made-up number the prices depend on
"""

from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..features.drivers import summarise
from .engine import Assumptions
from .scorer import Scorer

NOTE = ("Trained on synthetic drivers with made-up claim costs: shows how the method works, "
        "not a real price.")

app = FastAPI(title="Pay-how-you-drive pricing", version="0.1.0",
              description="Learning project. " + NOTE)


class DriverFeatures(BaseModel):
    harsh_brake_per_100km: float | None = None
    harsh_accel_per_100km: float | None = None
    harsh_corner_per_100km: float | None = None
    harsh_brake_per_hour: float | None = None
    p99_lat_g: float | None = None
    max_brake_g: float | None = None
    overrev_share: float | None = None
    speeding_share: float | None = Field(None, description="Leave empty if the speed limit is unknown")
    idle_share: float | None = None
    jerk_rms: float | None = None
    avg_speed_kph: float | None = None
    night_share: float | None = None
    km_observed: float | None = None
    prior_crashes: float | None = 0


class TripFeatures(BaseModel):
    duration_s: float
    distance_km: float
    harsh_brake_count: int
    harsh_accel_count: int
    harsh_corner_count: int
    p99_lat_g: float
    max_brake_g: float
    overrev_share: float
    speeding_share: float | None = None
    idle_share: float
    jerk_rms: float
    night: bool = False
    crashed: bool = False


class Quote(BaseModel):
    risk_next_6_trips: float
    relative_risk: float
    expected_claims_per_year: float
    expected_loss_inr: float
    premium_inr: float
    flat_premium_inr: float
    at_floor: bool
    at_cap: bool
    reasons: list[str]
    model: str
    note: str = NOTE


@lru_cache(maxsize=1)
def get_scorer() -> Scorer:
    try:
        return Scorer.load()
    except FileNotFoundError as exc:
        raise HTTPException(503, "No trained model. Run: python -m telematics.risk.train") from exc


def _quote(row: dict) -> Quote:
    scorer = get_scorer()
    df = pd.DataFrame([{k: (math.nan if v is None else v) for k, v in row.items()}])
    q = scorer.quote(df).iloc[0]
    return Quote(**{k: (bool(v) if k.startswith("at_") else v) for k, v in q.items()},
                 model=scorer.bundle["chosen"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/assumptions")
def assumptions() -> dict:
    a = Assumptions()
    return a.as_dict() | {"base_premium_inr": a.base_premium, "note": NOTE}


@app.post("/quote", response_model=Quote)
def quote(features: DriverFeatures) -> Quote:
    return _quote(features.model_dump())


@app.post("/quote/trips", response_model=Quote)
def quote_from_trips(trips: list[TripFeatures]) -> Quote:
    if not trips:
        raise HTTPException(422, "Send at least one trip.")
    summary = summarise(pd.DataFrame([t.model_dump() for t in trips]))
    return _quote(summary.drop(labels=["n_trips"]).to_dict())
