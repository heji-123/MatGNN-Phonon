from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matgnn.data import build_dataset, load_structures
from matgnn.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="transformer")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    structures, targets = load_structures()
    graphs = build_dataset(structures, targets)
    mean = float(targets.mean())
    std = float(targets.std())
    loader = DataLoader(graphs, batch_size=args.batch_size, shuffle=True)
    model = build_model(
        args.model,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()
    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), (batch.y.view(-1) - mean) / std)
            loss.backward()
            optimizer.step()
            total += float(loss) * batch.num_graphs
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch {epoch:02d} loss={total / len(graphs):.5f}",
                flush=True,
            )
    checkpoint = {
        "state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "model_name": args.model,
        "config": {
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "edge_dim": 40,
        },
    }
    output = ROOT / "models" / "deploy.pt"
    output.parent.mkdir(exist_ok=True)
    torch.save(checkpoint, output)
    print("saved", output)


if __name__ == "__main__":
    main()
