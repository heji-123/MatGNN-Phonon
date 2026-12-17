from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import requests
import torch
from monty.json import MontyDecoder
from pymatgen.core import Structure
from torch_geometric.data import Data


DATA_URL = "https://ml.materialsproject.org/projects/matbench_phonons.json.gz"
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "matbench_phonons.json.gz"


def download_data(path: Path = DATA_PATH) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def load_structures(path: Path = DATA_PATH) -> tuple[list[Structure], np.ndarray]:
    path = download_data(path)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    decoder = MontyDecoder()
    structures = []
    targets = []
    for structure_dict, target in raw["data"]:
        structures.append(decoder.process_decoded(structure_dict))
        targets.append(float(target))
    return structures, np.asarray(targets, dtype=np.float32)


def _element_features(structure: Structure, max_z: int = 100) -> np.ndarray:
    one_hot = np.zeros((len(structure), max_z), dtype=np.float32)
    scalars = []
    for index, site in enumerate(structure):
        element = site.specie
        one_hot[index, element.Z - 1] = 1.0
        radius = element.atomic_radius or 1.0
        scalars.append(
            [
                element.Z / 100.0,
                element.group / 18.0,
                element.row / 7.0,
                element.X / 4.0,
                radius / 2.0,
                element.atomic_mass / 200.0,
            ]
        )
    return np.concatenate([one_hot, np.asarray(scalars, dtype=np.float32)], axis=1)


def build_graph(
    structure: Structure,
    target: float,
    cutoff: float = 5.0,
    rbf_size: int = 40,
    max_z: int = 100,
) -> Data:
    x = torch.tensor(_element_features(structure, max_z=max_z), dtype=torch.float32)
    center, neighbor, _, distances = structure.get_neighbor_list(r=cutoff)
    distances = np.asarray(distances, dtype=np.float32)
    centers = np.linspace(0.0, cutoff, rbf_size, dtype=np.float32)
    width = centers[1] - centers[0]
    edge_attr = torch.tensor(
        np.exp(-((distances[:, None] - centers[None, :]) / width) ** 2),
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        np.vstack([center, neighbor]), dtype=torch.long
    )
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([target], dtype=torch.float32),
    )


def build_dataset(
    structures: list[Structure],
    targets: np.ndarray,
    cutoff: float = 5.0,
    rbf_size: int = 40,
) -> list[Data]:
    return [
        build_graph(structure, float(target), cutoff=cutoff, rbf_size=rbf_size)
        for structure, target in zip(structures, targets)
    ]
