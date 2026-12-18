from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from torch_geometric.loader import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matgnn.data import build_dataset, load_structures
from matgnn.model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, loader, mean: float, std: float, device: torch.device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            predictions.append((model(batch) * std + mean).cpu().numpy())
            targets.append(batch.y.view(-1).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(targets)


def train_one(
    model_name,
    graphs,
    targets,
    train_indices,
    val_indices,
    args,
    device,
    seed,
):
    torch.manual_seed(seed)
    train_loader = DataLoader(
        [graphs[index] for index in train_indices],
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        [graphs[index] for index in val_indices],
        batch_size=args.batch_size,
        shuffle=False,
    )
    mean = float(targets[train_indices].mean())
    std = float(targets[train_indices].std())
    model = build_model(
        model_name,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()
    best_val = float("inf")
    best_state = None
    patience = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = loss_fn(output, (batch.y.view(-1) - mean) / std)
            loss.backward()
            optimizer.step()
        validation, target = predict(model, val_loader, mean, std, device)
        val_mae = mean_absolute_error(target, validation)
        if val_mae < best_val:
            best_val = val_mae
            best_state = {
                key: value.cpu() for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, mean, std, best_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=["cgcnn", "transformer"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.split_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    structures, targets = load_structures()
    graphs = build_dataset(structures, targets)
    print("graphs", len(graphs), "device", device, flush=True)

    splits = list(
        KFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.split_seed,
        ).split(graphs)
    )
    fold_rows = []
    prediction_rows = []
    for model_name in args.models:
        for seed in args.seeds:
            seed_everything(seed)
            for fold, (train_indices, test_indices) in enumerate(splits):
                train_indices, val_indices = train_test_split(
                    train_indices,
                    test_size=0.1,
                    random_state=args.split_seed + fold,
                )
                model, mean, std, best_val = train_one(
                    model_name,
                    graphs,
                    targets,
                    train_indices,
                    val_indices,
                    args,
                    device,
                    seed,
                )
                test_loader = DataLoader(
                    [graphs[index] for index in test_indices],
                    batch_size=args.batch_size,
                    shuffle=False,
                )
                prediction, target = predict(model, test_loader, mean, std, device)
                fold_rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "fold": fold,
                        "mae": float(mean_absolute_error(target, prediction)),
                        "rmse": float(root_mean_squared_error(target, prediction)),
                        "r2": float(r2_score(target, prediction)),
                        "baseline_mae": float(
                            np.mean(np.abs(target - targets[train_indices].mean()))
                        ),
                        "best_val_mae": float(best_val),
                        "mean": mean,
                        "std": std,
                    }
                )
                for index, actual, predicted in zip(test_indices, target, prediction):
                    prediction_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "fold": fold,
                            "index": int(index),
                            "target": float(actual),
                            "prediction": float(predicted),
                            "abs_error": float(abs(actual - predicted)),
                        }
                    )
                print(
                    f"{model_name} seed={seed} fold={fold} "
                    f"MAE={fold_rows[-1]['mae']:.2f} "
                    f"R2={fold_rows[-1]['r2']:.3f}",
                    flush=True,
                )

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(results_dir / "benchmark_folds.csv", index=False)
    prediction_frame = pd.DataFrame(prediction_rows)
    prediction_frame.to_csv(
        results_dir / "benchmark_predictions.csv", index=False
    )

    model_metrics = {}
    for model_name, group in prediction_frame.groupby("model"):
        ensemble = (
            group.groupby("index")["prediction"]
            .agg(["mean", "std", "count"])
            .rename(columns={"mean": "mean_prediction", "std": "std_prediction"})
            .join(group.groupby("index")["target"].first())
        )
        ensemble["abs_error"] = (
            ensemble["mean_prediction"] - ensemble["target"]
        ).abs()
        ensemble["covered_95"] = (
            (ensemble["target"] - ensemble["mean_prediction"]).abs()
            <= 1.96 * ensemble["std_prediction"]
        )
        ensemble.to_csv(results_dir / f"ensemble_{model_name}.csv")
        model_metrics[model_name] = {
            "mean_mae": float(
                fold_frame[fold_frame["model"] == model_name]["mae"].mean()
            ),
            "std_mae": float(
                fold_frame[fold_frame["model"] == model_name]["mae"].std()
            ),
            "mean_r2": float(
                fold_frame[fold_frame["model"] == model_name]["r2"].mean()
            ),
            "std_r2": float(
                fold_frame[fold_frame["model"] == model_name]["r2"].std()
            ),
            "ensemble_mae": float(ensemble["abs_error"].mean()),
            "ensemble_r2": float(
                r2_score(ensemble["target"], ensemble["mean_prediction"])
            ),
            "coverage_95": float(ensemble["covered_95"].mean()),
            "mean_std_prediction": float(ensemble["std_prediction"].mean()),
        }
    payload = {
        "dataset": "MatBench matbench_phonons",
        "target": "last phonon DOS peak",
        "n_samples": len(graphs),
        "cv": f"{args.folds}-fold fixed split, split_seed={args.split_seed}",
        "seeds": args.seeds,
        "epochs": args.epochs,
        "models": model_metrics,
    }
    (results_dir / "benchmark_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
