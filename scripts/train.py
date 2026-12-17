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
from matgnn.model import CrystalGNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, mean: float, std: float, device: torch.device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch) * std + mean
            predictions.append(output.cpu().numpy())
            targets.append(batch.y.view(-1).cpu().numpy())
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    return {
        "mae": float(mean_absolute_error(target, prediction)),
        "rmse": float(root_mean_squared_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
        "prediction": prediction,
        "target": target,
    }


def train_fold(
    graphs,
    targets,
    train_indices,
    test_indices,
    args,
    device,
    fold: int,
):
    train_indices, val_indices = train_test_split(
        train_indices, test_size=0.1, random_state=args.seed + fold
    )
    mean = float(targets[train_indices].mean())
    std = float(targets[train_indices].std())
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
    test_loader = DataLoader(
        [graphs[index] for index in test_indices],
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = CrystalGNN(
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
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            prediction = model(batch)
            loss = loss_fn(prediction, (batch.y.view(-1) - mean) / std)
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * batch.num_graphs

        validation = evaluate(model, val_loader, mean, std, device)
        if validation["mae"] < best_val:
            best_val = validation["mae"]
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % args.log_every == 0:
            print(
                f"fold {fold} epoch {epoch:02d} "
                f"train_loss={total_loss / len(train_indices):.5f} "
                f"val_mae={validation['mae']:.5f}",
                flush=True,
            )
        if patience >= args.patience:
            break

    model.load_state_dict(best_state)
    test_result = evaluate(model, test_loader, mean, std, device)
    baseline_mae = float(
        np.mean(np.abs(targets[test_indices] - targets[train_indices].mean()))
    )
    return {
        "fold": fold,
        "mae": test_result["mae"],
        "rmse": test_result["rmse"],
        "r2": test_result["r2"],
        "baseline_mae": baseline_mae,
        "best_val_mae": best_val,
        "mean": mean,
        "std": std,
        "prediction": test_result["prediction"],
        "target": test_result["target"],
        "model": model,
        "test_indices": test_indices,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    structures, targets = load_structures()
    graphs = build_dataset(structures, targets)
    print("graphs", len(graphs), "device", device, flush=True)

    kfold = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_results = []
    all_predictions = []
    for fold, (train_indices, test_indices) in enumerate(kfold.split(graphs)):
        result = train_fold(
            graphs, targets, train_indices, test_indices, args, device, fold
        )
        fold_results.append(result)
        print(
            f"fold {fold}: MAE={result['mae']:.4f} RMSE={result['rmse']:.4f} "
            f"R2={result['r2']:.4f} baseline={result['baseline_mae']:.4f}",
            flush=True,
        )
        for index, target, prediction in zip(
            result["test_indices"], result["target"], result["prediction"]
        ):
            all_predictions.append(
                {
                    "index": int(index),
                    "fold": fold,
                    "target": float(target),
                    "prediction": float(prediction),
                }
            )
        if fold == 0:
            checkpoint = {
                "state_dict": result["model"].state_dict(),
                "mean": result["mean"],
                "std": result["std"],
                "config": {
                    "hidden_dim": args.hidden_dim,
                    "layers": args.layers,
                    "edge_dim": 40,
                },
            }
            (ROOT / "models").mkdir(exist_ok=True)
            torch.save(checkpoint, ROOT / "models" / "fold0.pt")

    metrics = {
        "dataset": "MatBench matbench_phonons",
        "target": "last phonon DOS peak",
        "n_samples": len(graphs),
        "cv": f"{args.folds}-fold random KFold, seed={args.seed}",
        "model": f"CGCNN-style CGConv, {args.layers} layers, hidden={args.hidden_dim}",
        "folds": [
            {
                key: result[key]
                for key in ("fold", "mae", "rmse", "r2", "baseline_mae", "best_val_mae")
            }
            for result in fold_results
        ],
    }
    for key in ("mae", "rmse", "r2", "baseline_mae"):
        values = [result[key] for result in fold_results]
        metrics[f"mean_{key}"] = float(np.mean(values))
        metrics[f"std_{key}"] = float(np.std(values))

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(all_predictions).to_csv(
        results_dir / "predictions.csv", index=False
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
