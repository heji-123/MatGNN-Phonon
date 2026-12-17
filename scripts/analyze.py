from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    predictions = pd.read_csv(ROOT / "results" / "predictions.csv")
    predictions["residual"] = predictions["prediction"] - predictions["target"]
    predictions["abs_error"] = predictions["residual"].abs()

    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(predictions["target"], predictions["prediction"], s=10, alpha=0.5)
    low = min(predictions["target"].min(), predictions["prediction"].min())
    high = max(predictions["target"].max(), predictions["prediction"].max())
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set_xlabel("Actual last phonon peak (cm$^{-1}$)")
    ax.set_ylabel("Predicted (cm$^{-1}$)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(predictions["residual"], bins=40)
    ax.set_xlabel("Residual (prediction - actual, cm$^{-1}$)")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "residuals.png", dpi=160)
    plt.close(fig)

    bins = pd.qcut(predictions["target"], q=4, duplicates="drop")
    summary = (
        predictions.groupby(bins, observed=True)["abs_error"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    summary.to_csv(ROOT / "results" / "error_by_target_quartile.csv", index=False)
    worst = predictions.sort_values("abs_error", ascending=False).head(20)
    worst.to_csv(ROOT / "results" / "worst_predictions.csv", index=False)

    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    print(
        {
            "mean_mae": metrics["mean_mae"],
            "mean_r2": metrics["mean_r2"],
            "baseline_mae": metrics["mean_baseline_mae"],
            "worst_abs_error": float(predictions["abs_error"].max()),
        }
    )


if __name__ == "__main__":
    main()
