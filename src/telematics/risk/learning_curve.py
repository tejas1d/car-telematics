"""Does the winner change with more drivers? A learning curve on a larger synthetic pool.

Run (after generating 8,000 extra drivers and their features, see docs/stage-4-design.md):
    python -m telematics.risk.learning_curve --features data/processed/large_trip_features.parquet

A fixed set of 2,000 test drivers; models trained on growing samples of the rest. Each point
is averaged over 3 different random training samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from ..features.drivers import driver_table  # noqa: E402
from .models import TARGET  # noqa: E402
from .train import bootstrap_auc_gain, fit_model, predict  # noqa: E402

SIZES = (500, 1000, 2000, 4000, 6000)
MODELS = {"hand": {}, "logistic": {"alpha": 100.0}, "lightgbm": {"n_estimators": 300}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/large_trip_features.parquet")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    drivers = driver_table(pd.read_parquet(args.features))
    drivers[TARGET] = drivers[TARGET].astype(int)
    pool, test = train_test_split(drivers, test_size=2000, stratify=drivers[TARGET], random_state=1)
    rows, last_preds = [], {}
    for size in SIZES:
        for rep in range(args.repeats):
            train = pool.sample(size, random_state=rep)
            for name, params in MODELS.items():
                model = fit_model(name, train, train[TARGET], **params)
                p = predict(model, test)
                last_preds[name] = p
                auc = roc_auc_score(test[TARGET], p)
                rows.append({"train_drivers": size, "repeat": rep, "model": name, "test_auc": auc})
            print(size, rep, {r["model"]: round(r["test_auc"], 3) for r in rows[-3:]}, flush=True)
    curve = pd.DataFrame(rows).groupby(["train_drivers", "model"])["test_auc"].agg(["mean", "std"]).reset_index()
    ceiling = roc_auc_score(test[TARGET], test["true_risk_per_trip"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in curve.groupby("model"):
        ax.errorbar(group["train_drivers"], group["mean"], yerr=group["std"], marker="o", capsize=3, label=name)
    ax.axhline(ceiling, color="k", ls="--", lw=1, label=f"ceiling: true risk ({ceiling:.3f})")
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{s:,}" for s in SIZES])
    ax.set_xlabel("Drivers used for training")
    ax.set_ylabel("ROC AUC on 2,000 unseen drivers")
    ax.set_title("Score quality on unseen drivers vs training drivers (synthetic)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(args.reports)
    fig.savefig(out / "figures" / "stage4_learning_curve.png", dpi=110)
    plt.close(fig)
    gains = {name: bootstrap_auc_gain(test[TARGET], last_preds[name], last_preds["hand"])
             for name in ("logistic", "lightgbm")}
    print("AUC gain over the hand-made score at the largest size:", gains)
    result = {"test_drivers": len(test), "ceiling_auc": ceiling, "auc_gain_vs_hand_largest": gains,
              "curve": curve.round(4).to_dict(orient="records"), "data": "synthetic drivers"}
    (out / "stage4_learning_curve.json").write_text(json.dumps(result, indent=2))
    print(curve.round(3).to_string(index=False))
    print("ceiling", round(ceiling, 3))


if __name__ == "__main__":
    main()
