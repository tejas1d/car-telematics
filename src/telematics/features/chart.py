"""The Stage 3 "done when" chart: do the features separate calm from aggressive drivers?

Run:
    python -m telematics.features.chart                                 # synthetic drivers
    python -m telematics.features.chart --features data/processed/beamng_trip_features.parquet \
        --level trip --tag beamng                                       # real BeamNG trips
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .drivers import driver_table  # noqa: E402

COLORS = {"calm": "#2da44e", "normal": "#bf8700", "aggressive": "#cf222e"}
SHOW = [("harsh_accel_per_100km", "Harsh accelerations per 100 km"),
        ("harsh_brake_per_100km", "Harsh braking per 100 km"),
        ("p99_lat_g", "Cornering g (99th percentile)"),
        ("speeding_share", "Share of moving time >10% over the limit"),
        ("jerk_rms", "Jerkiness (RMS jerk, m/s³)"),
        ("idle_share", "Share of time idling")]


def separation_auc(values: pd.Series, is_aggressive: pd.Series) -> float:
    """Chance that a random aggressive driver scores higher than a random calm one (0.5 = no help)."""
    ok = values.notna()
    v, y = values[ok].to_numpy(), is_aggressive[ok].to_numpy()
    pos, neg = v[y], v[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + 0.5 * ties)


def make_chart(table: pd.DataFrame, title_suffix: str, out: Path) -> tuple[Path, pd.Series]:
    calm_aggr = table[table["style"].isin(["calm", "aggressive"])]
    aucs = pd.Series({col: separation_auc(calm_aggr[col], calm_aggr["style"] == "aggressive")
                      for col, _ in SHOW})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (col, label) in zip(axes.ravel(), SHOW, strict=True):
        data = [table.loc[table["style"] == s, col].dropna() for s in COLORS]
        if all(len(d) == 0 for d in data):
            ax.text(0.5, 0.5, "not available\nfor this source", ha="center", va="center")
            ax.set_title(label, fontsize=10)
            continue
        parts = ax.boxplot(data, tick_labels=list(COLORS), patch_artist=True, showfliers=False)
        for patch, color in zip(parts["boxes"], COLORS.values(), strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.set_title(f"{label}\ncalm vs aggressive AUC = {aucs[col]:.2f}", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Do the trip features tell calm and aggressive drivers apart? ({title_suffix})")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, aucs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/trip_features.parquet")
    parser.add_argument("--level", choices=["driver", "trip"], default="driver")
    parser.add_argument("--tag", default="synthetic")
    parser.add_argument("--out-dir", default="reports/figures")
    args = parser.parse_args(argv)
    trips = pd.read_parquet(args.features)
    if args.level == "driver":
        table = driver_table(trips)
        suffix = f"{args.tag}, {len(table):,} drivers, first 6 trips each"
    else:
        table = trips
        suffix = f"{args.tag}, {len(table):,} trips"
    path, aucs = make_chart(table, suffix, Path(args.out_dir) / f"stage3_style_separation_{args.tag}.png")
    print("wrote", path)
    print("Calm vs aggressive separation (AUC, 1.0 = perfect, 0.5 = none):")
    print(aucs.round(3).to_string())


if __name__ == "__main__":
    main()
