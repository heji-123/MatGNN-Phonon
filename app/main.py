from __future__ import annotations

import os
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymatgen.core import Structure

from matgnn.data import build_graph
from matgnn.model import build_model


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = Path(
    os.environ.get("MATGNN_CHECKPOINT", ROOT / "models" / "deploy.pt")
)

app = FastAPI(title="MatGNN", version="0.1.0")
_model = None
_mean = None
_std = None


class PredictRequest(BaseModel):
    cif: str


def load_model():
    global _model, _mean, _std
    if _model is None:
        if not CHECKPOINT_PATH.exists():
            raise RuntimeError(f"checkpoint not found: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
        config = checkpoint.get("config", {})
        model = build_model(
            checkpoint.get("model_name", "cgcnn"),
            hidden_dim=config.get("hidden_dim", 64),
            num_layers=config.get("layers", 3),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _model = model
        _mean = checkpoint["mean"]
        _std = checkpoint["std"]
    return _model, _mean, _std


@app.get("/health")
def health():
    return {"status": "ok", "checkpoint": str(CHECKPOINT_PATH)}


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        structure = Structure.from_str(request.cif, fmt="cif")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid CIF: {exc}") from exc
    try:
        model, mean, std = load_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    graph = build_graph(structure, target=0.0)
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    with torch.no_grad():
        value = float(model(graph) * std + mean)
    return {
        "formula": structure.composition.reduced_formula,
        "predicted_last_phonon_frequency_cm-1": value,
    }
