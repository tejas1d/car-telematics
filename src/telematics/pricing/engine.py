"""The pricing rules. Every number here is an ASSUMPTION, written down so it can be changed.

    expected claims per year = portfolio claim frequency x driver's relative risk
    expected loss            = expected claims per year x average claim cost
    premium                  = base premium x relative risk, kept between a floor and a cap
    base premium             = portfolio expected loss / target loss ratio
    loss ratio               = claims paid / premiums collected

Relative risk: the model gives the chance of at least one crash in the next 6 trips, p. As a
rate that's -ln(1 - p). Dividing by the average rate over the training drivers gives "how many
times riskier than average" (1.0 = average).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Assumptions:
    claim_frequency: float = 0.07  # 7 claims per 100 policies a year: MADE UP, see memo
    avg_claim_inr: float = 50_000.0  # average claim cost in rupees: MADE UP
    claim_cost_cv: float = 1.0  # spread of claim costs (std / mean) for simulations: MADE UP
    target_loss_ratio: float = 0.65  # the rest of each rupee pays expenses and profit
    floor: float = 0.70  # nobody pays less than 70% of the base premium
    cap: float = 1.60  # nobody pays more than 160% of the base premium

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def expected_loss_avg(self) -> float:
        return self.claim_frequency * self.avg_claim_inr

    @property
    def base_premium(self) -> float:
        return self.expected_loss_avg / self.target_loss_ratio


def crash_rate(p) -> np.ndarray:
    """Chance of at least one crash -> expected number of crashes (Poisson)."""
    return -np.log1p(-np.clip(np.asarray(p, dtype=float), 0.0, 0.999999))


def relative_risk(p, mean_rate: float) -> np.ndarray:
    return crash_rate(p) / mean_rate


def behaviour_premium(rel_risk, a: Assumptions) -> np.ndarray:
    return a.base_premium * np.clip(np.asarray(rel_risk, dtype=float), a.floor, a.cap)


def flat_premium(n: int, a: Assumptions) -> np.ndarray:
    return np.full(n, a.base_premium)


def expected_loss(rel_risk, a: Assumptions) -> np.ndarray:
    return a.claim_frequency * np.asarray(rel_risk, dtype=float) * a.avg_claim_inr


def simulate_claims(true_rel_risk, a: Assumptions, years: int = 10_000, seed: int = 0) -> np.ndarray:
    """Claims paid per driver per simulated year, shape (years, drivers).

    Claim counts are Poisson; each claim's cost is log-normal with the assumed mean and spread.
    """
    rng = np.random.default_rng(seed)
    lam = a.claim_frequency * np.asarray(true_rel_risk, dtype=float)
    counts = rng.poisson(lam, size=(years, lam.size))
    sigma2 = np.log1p(a.claim_cost_cv**2)
    mu = np.log(a.avg_claim_inr) - sigma2 / 2
    total = np.zeros(counts.shape)
    for k in range(1, counts.max() + 1):  # add the k-th claim for every driver-year that has one
        has = counts >= k
        total[has] += rng.lognormal(mu, np.sqrt(sigma2), has.sum())
    return total
