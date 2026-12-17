from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import CGConv, BatchNorm, global_max_pool, global_mean_pool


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
