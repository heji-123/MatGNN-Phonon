from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    folds = pd.read_csv(ROOT / "results" / "benchmark_folds.csv")
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = folds.groupby("model")["mae"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        summary["model"],
        summary["mean"],
        yerr=summary["std"],
        capsize=5,
    )
    ax.set_ylabel("MAE (cm$^{-1}$)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    ensemble = pd.read_csv(ROOT / "results" / "ensemble_transformer.csv")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(ensemble["target"], ensemble["mean_prediction"], s=10, alpha=0.5)
    low = min(ensemble["target"].min(), ensemble["mean_prediction"].min())
    high = max(ensemble["target"].max(), ensemble["mean_prediction"].max())
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set_xlabel("Actual (cm$^{-1}$)")
    ax.set_ylabel("3-seed ensemble prediction (cm$^{-1}$)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "ensemble_transformer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
