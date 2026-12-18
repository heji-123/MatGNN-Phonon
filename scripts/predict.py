from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from pymatgen.core import Structure


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matgnn.data import build_graph
from matgnn.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif", required=True)
    parser.add_argument("--checkpoint", default=str(ROOT / "models" / "deploy.pt"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    model = build_model(
        checkpoint.get("model_name", "cgcnn"),
        hidden_dim=config["hidden_dim"],
        num_layers=config["layers"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    structure = Structure.from_file(args.cif)
    graph = build_graph(structure, target=0.0).to("cpu")
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    with torch.no_grad():
        prediction = float(model(graph) * checkpoint["std"] + checkpoint["mean"])
    print({"cif": args.cif, "predicted_last_phonon_frequency_cm-1": prediction})


if __name__ == "__main__":
    main()
