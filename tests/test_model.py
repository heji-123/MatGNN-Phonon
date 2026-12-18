from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Lattice, Structure


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matgnn.data import build_graph
from matgnn.model import CrystalGNN, CrystalTransformer


def test_graph_features():
    structure = Structure(
        Lattice.cubic(5.64),
        ["Na", "Cl"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    graph = build_graph(structure, 1.5)
    assert graph.x.shape == (2, 106)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape[1] == 40
    assert graph.y.item() == 1.5


def test_model_forward():
    structure = Structure(
        Lattice.cubic(5.64),
        ["Na", "Cl"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    graph = build_graph(structure, 1.5)
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    model = CrystalGNN()
    output = model(graph)
    assert output.shape == (1,)
    assert np.isfinite(output.item())


def test_transformer_forward():
    structure = Structure(
        Lattice.cubic(5.64),
        ["Na", "Cl"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    graph = build_graph(structure, 1.5)
    graph.batch = torch.zeros(graph.num_nodes, dtype=torch.long)
    model = CrystalTransformer()
    output = model(graph)
    assert output.shape == (1,)
    assert np.isfinite(output.item())
