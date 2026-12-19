"""Train and compare the three risk scores on drivers the models never saw.

Run:  python -m telematics.risk.train

Steps:
1. Build the driver table (first 6 trips -> features, next 6 -> did they crash?).
2. Split drivers 70/30. The 30% test drivers are untouched until the very end.
3. On the 70%, 5-fold cross-validation picks the logistic regression's regularisation and
   LightGBM's number of trees, and picks the model used for pricing (lowest log loss).
4. Score the test drivers once with all three; bootstrap the test set for confidence intervals.
5. SHAP values explain LightGBM; save the model, metrics and charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from ..features.drivers import DRIVER_FEATURES, driver_table  # noqa: E402
from .explain import reasons  # noqa: E402
from .models import TARGET, HandScore, lightgbm_model, logistic_contributions, logistic_model  # noqa: E402

SEED = 0


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p)}


def fit_model(name: str, X: pd.DataFrame, y: pd.Series, **params):
    if name == "hand":
        return HandScore.fit(X, y)
    if name == "logistic":
        return logistic_model(**params).fit(X[DRIVER_FEATURES], y)
    return lightgbm_model(**params).fit(X[DRIVER_FEATURES], y)


def predict(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, HandScore):
        return model.predict_proba(X)[:, 1]
    return model.predict_proba(X[DRIVER_FEATURES])[:, 1]


def cross_validate(train: pd.DataFrame, name: str, folds: int = 5, **params) -> dict:
    y = train[TARGET].astype(int)
    oof = np.zeros(len(train))
    for fit_idx, val_idx in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(train, y):
        model = fit_model(name, train.iloc[fit_idx], y.iloc[fit_idx], **params)
        oof[val_idx] = predict(model, train.iloc[val_idx])
    return metrics(y, oof)


def bootstrap_auc_gain(y, p_model, p_base, n: int = 2000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    y, p_model, p_base = map(np.asarray, (y, p_model, p_base))
    gains = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        gains.append(roc_auc_score(y[idx], p_model[idx]) - roc_auc_score(y[idx], p_base[idx]))
    gains = np.array(gains)
    return {"mean": float(gains.mean()), "ci95": [float(np.quantile(gains, 0.025)),
                                                   float(np.quantile(gains, 0.975))],
            "share_of_resamples_model_better": float((gains > 0).mean())}


def calibration_plot(y, preds: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in preds.items():
        bins = pd.qcut(p, 10, duplicates="drop")
        table = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
        ax.plot(table["p"], table["y"], "o-", label=name)
    lim = max(0.6, float(np.max([np.max(p) for p in preds.values()])))
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted chance of a crash in the next 6 trips")
    ax.set_ylabel("Share that actually crashed")
    ax.set_title("Calibration on test drivers (deciles)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def shap_plots(model, X: pd.DataFrame, out: Path) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    values = explainer(X[DRIVER_FEATURES]).values  # log-odds contributions, one column per feature
    if values.ndim == 3:  # some versions return one slice per class
        values = values[:, :, 1]
    sv = pd.DataFrame(values, columns=DRIVER_FEATURES, index=X.index)
    plt.figure()
    shap.summary_plot(values, X[DRIVER_FEATURES], show=False, max_display=14)
    plt.title("LightGBM: what pushes risk up (red = high feature value)")
    plt.tight_layout()
    plt.savefig(out / "stage4_shap_beeswarm.png", dpi=110)
    plt.close("all")
    return sv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/trip_features.parquet")
    parser.add_argument("--model-out", default="models/risk_model.joblib")
    parser.add_argument("--reports", default="reports")
    args = parser.parse_args(argv)
    figs = Path(args.reports) / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    drivers = driver_table(pd.read_parquet(args.features))
    drivers[TARGET] = drivers[TARGET].astype(int)
    train, test = train_test_split(drivers, test_size=0.3, stratify=drivers[TARGET], random_state=SEED)
    print(f"{len(drivers)} drivers, {drivers[TARGET].mean():.1%} crashed in their next 6 trips; "
          f"train {len(train)}, test {len(test)}")

    # --- model selection on training drivers only
    cv = {"hand": cross_validate(train, "hand")}
    best_alpha = min((1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
                     key=lambda a: cross_validate(train, "logistic", alpha=a)["log_loss"])
    cv["logistic"] = cross_validate(train, "logistic", alpha=best_alpha)
    best_trees = min((50, 100, 200, 400, 800),
                     key=lambda n: cross_validate(train, "lightgbm", n_estimators=n)["log_loss"])
    cv["lightgbm"] = cross_validate(train, "lightgbm", n_estimators=best_trees)
    chosen = min(("logistic", "lightgbm"), key=lambda m: cv[m]["log_loss"])
    print("cross-validation on training drivers:", json.dumps(cv, indent=1))
    print(f"chosen for pricing: {chosen} (alpha={best_alpha}, trees={best_trees})")

    # --- final fit on all training drivers, one look at the test drivers
    y_train, y_test = train[TARGET], test[TARGET]
    models = {"hand": fit_model("hand", train, y_train),
              "logistic": fit_model("logistic", train, y_train, alpha=best_alpha),
              "lightgbm": fit_model("lightgbm", train, y_train, n_estimators=best_trees)}
    preds = {name: predict(m, test) for name, m in models.items()}
    results = {name: metrics(y_test, p) for name, p in preds.items()}
    if "true_risk_per_trip" in test:
        results["ceiling_true_risk"] = {"roc_auc": roc_auc_score(y_test, test["true_risk_per_trip"])}
    gains = {name: bootstrap_auc_gain(y_test, preds[name], preds["hand"]) for name in ("logistic", "lightgbm")}
    balanced = logistic_model(alpha=best_alpha, class_weight="balanced").fit(train[DRIVER_FEATURES], y_train)
    p_bal = balanced.predict_proba(test[DRIVER_FEATURES])[:, 1]
    imbalance = {"logistic_plain": results["logistic"], "logistic_balanced_weights": metrics(y_test, p_bal),
                 "mean_predicted_plain": float(preds["logistic"].mean()),
                 "mean_predicted_balanced": float(p_bal.mean()), "actual_rate": float(y_test.mean())}

    print("test drivers:", json.dumps(results, indent=1))
    print("AUC gain over hand-made score (bootstrap):", json.dumps(gains, indent=1))

    # --- explanations
    calibration_plot(y_test.to_numpy(), preds, figs / "stage4_calibration.png")
    sv = shap_plots(models["lightgbm"], test, figs)
    importance = sv.abs().mean().sort_values(ascending=False)
    reference = train[DRIVER_FEATURES].median()
    contrib = {"lightgbm": sv,
               "logistic": logistic_contributions(models["logistic"], test),
               "hand": models["hand"].contributions(test)}
    riskiest = test.assign(p=preds[chosen]).sort_values("p", ascending=False)
    examples = []
    for idx in [riskiest.index[0], riskiest.index[len(riskiest) // 2], riskiest.index[-1]]:
        row = test.loc[idx]
        examples.append({"driver_id": row["driver_id"], "style_label": row["style"],
                         "risk": float(riskiest.loc[idx, "p"]),
                         "reasons": reasons(contrib[chosen].loc[idx], row, reference)})

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"chosen": chosen, "models": models, "features": DRIVER_FEATURES,
                 "reference": reference, "train_mean_risk": float(predict(models[chosen], train).mean()),
                 "train_mean_rate": {name: float(np.mean(-np.log1p(-np.clip(predict(m, train), 0, 0.999999))))
                                     for name, m in models.items()},
                 "train_crash_rate": float(y_train.mean()), "params": {"alpha": best_alpha, "trees": best_trees}},
                args.model_out)
    report = {"n_drivers": len(drivers), "n_train": len(train), "n_test": len(test),
              "crash_rate": float(drivers[TARGET].mean()), "test_positives": int(y_test.sum()),
              "cv_train": cv, "chosen": chosen, "params": {"alpha": best_alpha, "trees": best_trees},
              "test": results, "auc_gain_vs_hand": gains, "imbalance_experiment": imbalance,
              "shap_mean_abs": importance.round(4).to_dict(), "example_reasons": examples,
              "data": "synthetic drivers"}
    Path(args.reports, "stage4_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    print("examples:", json.dumps(examples, indent=1))
    print("wrote", args.model_out, "and", Path(args.reports, "stage4_metrics.json"))


if __name__ == "__main__":
    main()
