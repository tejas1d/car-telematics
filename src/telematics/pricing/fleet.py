"""Price the same 100 drivers two ways and see which works out better for the insurer.

Run:  python -m telematics.pricing.fleet

The 100 drivers come from a separate run of the synthetic generator (never used in training).
Each is priced from their first 6 trips, by
  - flat pricing: everyone pays the base premium
  - behaviour pricing: base premium x relative risk from the risk model, floor 0.7, cap 1.6
  - (for comparison) behaviour pricing with the hand-made score

The generator knows each driver's true crash chance, so we can simulate 10,000 years of claims
from the *truth* and see what each method collects and pays out. Every result here is from
synthetic drivers and made-up claim costs; it shows the method, not real-world numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..features.drivers import PROFILE_TRIPS, driver_table  # noqa: E402
from .engine import Assumptions, behaviour_premium, crash_rate, flat_premium, simulate_claims  # noqa: E402
from .scorer import Scorer  # noqa: E402

YEARS = 10_000


def true_relative_risk(trip_feats: pd.DataFrame, pool_mean_rate: float) -> pd.Series:
    """Each driver's true crash rate per trip (from the generator), relative to the pool."""
    rate = crash_rate(trip_feats["true_crash_prob"])
    return pd.Series(rate, index=trip_feats.index).groupby(trip_feats["driver_id"]).mean() / pool_mean_rate


def pool_mean_rate(pool_trip_feats: pd.DataFrame) -> float:
    rate = pd.Series(crash_rate(pool_trip_feats["true_crash_prob"]), index=pool_trip_feats.index)
    return float(rate.groupby(pool_trip_feats["driver_id"]).mean().mean())


def loss_ratio_summary(premium: np.ndarray, claims: np.ndarray) -> dict:
    """Loss ratio = claims / premiums, per simulated year."""
    lr = claims.sum(axis=1) / premium.sum()
    return {"revenue_inr": float(premium.sum()), "mean_claims_inr": float(claims.sum(axis=1).mean()),
            "loss_ratio_mean": float(lr.mean()), "loss_ratio_p5": float(np.quantile(lr, 0.05)),
            "loss_ratio_p95": float(np.quantile(lr, 0.95)),
            "chance_loss_ratio_over_100pct": float((lr > 1).mean())}


def group_fairness(df: pd.DataFrame, group: pd.Series, methods: list[str]) -> pd.DataFrame:
    """Average premium / fair premium per group (1.00 = each group pays for its own risk).

    Fair premium = the driver's true expected loss / target loss ratio.
    """
    rows = {}
    for name, members in df.groupby(group):
        rows[name] = {"drivers": len(members)} | {
            m: float(members[f"premium_{m}"].sum() / members["fair_premium"].sum()) for m in methods
        }
    return pd.DataFrame(rows).T


def rebalance(premium: np.ndarray, model_rel: np.ndarray, a: Assumptions) -> tuple[np.ndarray, float]:
    """Scale behaviour premiums so the book collects what the model expects it needs.

    The floor and cap cut some premiums up and some down, so the total no longer matches the
    expected losses. Insurers fix this with one "off-balance" factor for everyone. It uses only
    the model's own predictions, never the true risk.
    """
    needed = (a.claim_frequency * model_rel * a.avg_claim_inr).sum() / a.target_loss_ratio
    factor = float(needed / premium.sum())
    return premium * factor, factor


def bad_trip_relative_risk(scorer: Scorer, fleet_trips: pd.DataFrame, pool_trips: pd.DataFrame) -> pd.Series:
    """Swap each driver's smoothest profile trip for one very aggressive trip; new relative risk."""
    aggressive = pool_trips[pool_trips["style"] == "aggressive"]
    worst = aggressive.loc[aggressive["jerk_rms"].idxmax()]
    profile = fleet_trips[fleet_trips["trip_index"] < PROFILE_TRIPS].copy()
    swap_idx = profile.groupby("driver_id")["jerk_rms"].idxmin()
    for col in worst.index.intersection(profile.columns):
        if col not in ("trip_id", "driver_id", "trip_index", "style", "source", "start_ts"):
            profile.loc[swap_idx, col] = worst[col]
    changed = driver_table(profile, profile_trips=PROFILE_TRIPS).set_index("driver_id")
    return pd.Series(scorer.relative(changed), index=changed.index)


def bad_trip_effect(rel_before: pd.Series, rel_after: pd.Series, a: Assumptions) -> dict:
    before = behaviour_premium(rel_before.to_numpy(), a)
    after = behaviour_premium(rel_after.loc[rel_before.index].to_numpy(), a)
    change = (after / before - 1) * 100
    return {"median_change_pct": float(np.median(change)), "max_change_pct": float(change.max()),
            "drivers_at_cap_after": int((after >= a.base_premium * a.cap - 0.01).sum())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fleet-features", default="data/processed/fleet_trip_features.parquet")
    parser.add_argument("--fleet-hidden", default="data/raw/synthetic_fleet/drivers_hidden.parquet")
    parser.add_argument("--pool-features", default="data/processed/trip_features.parquet")
    parser.add_argument("--model", default="models/risk_model.joblib")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args(argv)
    a = Assumptions()
    scorer = Scorer.load(args.model, a)
    fleet_trips = pd.read_parquet(args.fleet_features)
    pool_trips = pd.read_parquet(args.pool_features)
    hidden = pd.read_parquet(args.fleet_hidden).set_index("driver_id")

    drivers = driver_table(fleet_trips).set_index("driver_id")
    quote = scorer.quote(drivers)
    df = drivers[["style"]].copy()
    df["true_rel_risk"] = true_relative_risk(fleet_trips, pool_mean_rate(pool_trips))
    df["model_rel_risk"] = quote["relative_risk"]
    df["hand_rel_risk"] = scorer.relative(drivers, "hand")
    df["premium_flat"] = flat_premium(len(df), a)
    df["premium_behaviour"] = quote["premium_inr"]
    df["premium_hand"] = behaviour_premium(df["hand_rel_risk"], a)
    df["premium_rebalanced"], off_balance = rebalance(df["premium_behaviour"].to_numpy(),
                                                      df["model_rel_risk"].to_numpy(), a)
    df["fair_premium"] = a.claim_frequency * df["true_rel_risk"] * a.avg_claim_inr / a.target_loss_ratio
    df["urban"] = np.where(hidden.loc[df.index, "urban_share"] > 0.5, "mostly city", "mostly highway/hill")
    df["night"] = np.where(hidden.loc[df.index, "night_share"] > 0.25, "night driver (>25% of trips)", "mostly daytime")
    methods = ["flat", "behaviour", "rebalanced", "hand"]

    claims = simulate_claims(df["true_rel_risk"].to_numpy(), a, years=YEARS, seed=1)
    results = {m: loss_ratio_summary(df[f"premium_{m}"].to_numpy(), claims) for m in methods}

    # By style: what does each group pay vs what it costs?
    by_style = {}
    for style, idx in df.groupby("style").groups.items():
        pos = df.index.get_indexer(idx)
        by_style[style] = {"drivers": len(idx)} | {
            m: {"avg_premium_inr": float(df.loc[idx, f"premium_{m}"].mean()),
                "loss_ratio": float(claims[:, pos].sum(axis=1).mean() / df.loc[idx, f"premium_{m}"].sum())}
            for m in methods} | {"avg_fair_premium_inr": float(df.loc[idx, "fair_premium"].mean())}

    # Fairness: does each group pay for its own risk?
    fairness = {g: group_fairness(df, df[g], methods).round(3).to_dict(orient="index")
                for g in ("style", "urban", "night")}

    # Ranking quality on these 100 drivers
    rank = {m: float(pd.Series(df[f"{m}_rel_risk"]).corr(df["true_rel_risk"], method="spearman"))
            for m in ("model", "hand")}

    # Adverse selection: a competitor prices by behaviour. Drivers it would charge at least
    # Rs 300 less leave the flat-pricing insurer.
    leave = df["premium_behaviour"] < df["premium_flat"] - 300
    stay_pos = np.flatnonzero(~leave.to_numpy())
    flat_after = loss_ratio_summary(df["premium_flat"].to_numpy()[stay_pos], claims[:, stay_pos])
    adverse = {"drivers_leaving": int(leave.sum()), "drivers_staying": int((~leave).sum()),
               "flat_insurer_loss_ratio_after": flat_after["loss_ratio_mean"],
               "flat_insurer_chance_over_100pct_after": flat_after["chance_loss_ratio_over_100pct"]}

    # Sensitivity 1: priced with the assumptions, but the real world differs.
    sens_assumptions = []
    for freq in (0.04, 0.07, 0.10):
        for cost in (30_000, 50_000, 80_000):
            truth = Assumptions(claim_frequency=freq, avg_claim_inr=cost)
            expected = truth.claim_frequency * df["true_rel_risk"] * truth.avg_claim_inr
            sens_assumptions.append({"true_frequency": freq, "true_avg_claim_inr": cost} | {
                f"loss_ratio_{m}": float(expected.sum() / df[f"premium_{m}"].sum()) for m in ("flat", "behaviour")})

    # Sensitivity 2: real drivers may differ from each other less than synthetic ones.
    sens_spread = []
    for shrink in (1.0, 0.5, 0.25):
        rel = 1 + shrink * (df["true_rel_risk"] - 1)
        fair = a.claim_frequency * rel * a.avg_claim_inr / a.target_loss_ratio
        sens_spread.append({"true_differences_kept": shrink} | {
            f"overcharge_calm_{m}": float(df.loc[df["style"] == "calm", f"premium_{m}"].sum()
                                          / fair[df["style"] == "calm"].sum())
            for m in ("flat", "behaviour")} | {
            f"overcharge_aggressive_{m}": float(df.loc[df["style"] == "aggressive", f"premium_{m}"].sum()
                                                / fair[df["style"] == "aggressive"].sum())
            for m in ("flat", "behaviour")})

    rel_after = bad_trip_relative_risk(scorer, fleet_trips, pool_trips)
    stability = bad_trip_effect(df["model_rel_risk"], rel_after, a)

    # Sensitivity 3: the floor and cap are business choices. Wider = fairer, but jumpier prices.
    sens_cap = []
    for floor, cap in ((0.7, 1.6), (0.5, 2.5), (0.3, 4.0)):
        b = Assumptions(floor=floor, cap=cap)
        prem, factor = rebalance(behaviour_premium(df["model_rel_risk"], b), df["model_rel_risk"].to_numpy(), b)
        calm, aggr = df["style"] == "calm", df["style"] == "aggressive"
        sens_cap.append({"floor": floor, "cap": cap, "off_balance_factor": factor,
                         "loss_ratio_mean": float(claims.sum(axis=1).mean() / prem.sum()),
                         "calm_pay_vs_fair": float(prem[calm].sum() / df.loc[calm, "fair_premium"].sum()),
                         "aggressive_pay_vs_fair": float(prem[aggr].sum() / df.loc[aggr, "fair_premium"].sum()),
                         "one_bad_trip": bad_trip_effect(df["model_rel_risk"], rel_after, b)})

    report = {"data": "synthetic drivers, made-up claim costs", "assumptions": a.as_dict(),
              "base_premium_inr": a.base_premium, "fleet_drivers": len(df),
              "fleet_styles": df["style"].value_counts().to_dict(), "model": scorer.bundle["chosen"],
              "simulated_years": YEARS, "portfolio": results, "by_style": by_style,
              "fairness_premium_over_fair": fairness, "rank_correlation_with_truth": rank,
              "drivers_at_floor": int(quote["at_floor"].sum()), "drivers_at_cap": int(quote["at_cap"].sum()),
              "adverse_selection": adverse, "sensitivity_assumptions": sens_assumptions,
              "sensitivity_spread": sens_spread, "sensitivity_floor_cap": sens_cap,
              "off_balance_factor": off_balance, "one_bad_trip": stability}
    out = Path(args.reports)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "stage5_pricing.json").write_text(json.dumps(report, indent=2, default=float))
    df.reset_index().to_csv(out / "stage5_fleet_premiums.csv", index=False, float_format="%.4f")
    plot(df, a, out / "figures" / "stage5_premium_vs_true_risk.png")
    print(json.dumps({k: report[k] for k in ("portfolio", "rank_correlation_with_truth", "off_balance_factor",
                                             "adverse_selection", "one_bad_trip", "drivers_at_floor",
                                             "drivers_at_cap", "sensitivity_floor_cap")}, indent=1, default=float))
    print(json.dumps(fairness, indent=1))


def plot(df: pd.DataFrame, a: Assumptions, path: Path) -> None:
    colors = {"calm": "#2da44e", "normal": "#bf8700", "aggressive": "#cf222e"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, method, title in ((axes[0], "flat", "Flat pricing"),
                              (axes[1], "rebalanced", "Behaviour pricing (rebalanced)")):
        for style, color in colors.items():
            sub = df[df["style"] == style]
            ax.scatter(sub["fair_premium"], sub[f"premium_{method}"], s=22, color=color, alpha=0.8, label=style)
        lim = [0, max(df["fair_premium"].max(), df["premium_rebalanced"].max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1, label="pays exactly for own risk")
        ax.set_xlim(lim)
        ax.set_title(title)
        ax.set_xlabel("Fair premium from true risk (Rs)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Premium charged (Rs)")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"100 synthetic drivers: base premium Rs {a.base_premium:,.0f}, floor {a.floor}x, cap {a.cap}x")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
