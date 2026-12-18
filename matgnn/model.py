from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import (
    BatchNorm,
    CGConv,
    TransformerConv,
    global_max_pool,
    global_mean_pool,
)


class CrystalGNN(nn.Module):
    def __init__(
        self,
        node_dim: int = 106,
        edge_dim: int = 40,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.node_norm = BatchNorm(hidden_dim)
        self.convs = nn.ModuleList(
            [
                CGConv(hidden_dim, dim=edge_dim, aggr="mean")
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data) -> torch.Tensor:
        hidden = torch.relu(self.node_norm(self.node_encoder(data.x)))
        for conv in self.convs:
            hidden = torch.relu(conv(hidden, data.edge_index, data.edge_attr))
        pooled = torch.cat(
            [
                global_mean_pool(hidden, data.batch),
                global_max_pool(hidden, data.batch),
            ],
            dim=1,
        )
        return self.head(pooled).view(-1)


class CrystalTransformer(nn.Module):
    """Graph transformer with edge-conditioned attention."""

    def __init__(
        self,
        node_dim: int = 106,
        edge_dim: int = 40,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.node_norm = BatchNorm(hidden_dim)
        self.convs = nn.ModuleList(
            [
                TransformerConv(
                    hidden_dim,
                    hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=edge_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data) -> torch.Tensor:
        hidden = torch.relu(self.node_norm(self.node_encoder(data.x)))
        for conv in self.convs:
            hidden = torch.relu(conv(hidden, data.edge_index, data.edge_attr))
        pooled = torch.cat(
            [
                global_mean_pool(hidden, data.batch),
                global_max_pool(hidden, data.batch),
            ],
            dim=1,
        )
        return self.head(pooled).view(-1)


def build_model(
    name: str,
    hidden_dim: int = 64,
    num_layers: int = 3,
    heads: int = 4,
) -> nn.Module:
    if name in {"cgcnn", "cgconv", "crystalgnn"}:
        return CrystalGNN(hidden_dim=hidden_dim, num_layers=num_layers)
    if name in {"transformer", "graph_transformer"}:
        return CrystalTransformer(
            hidden_dim=hidden_dim, num_layers=num_layers, heads=heads
        )
    raise ValueError(f"unknown model: {name}")
