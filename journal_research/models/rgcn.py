"""Clean reconstruction of the 2-layer Relational Graph Convolutional Network (RGCN).

Reuses the exact core RGCNConv + dual pooling (Mean + Max) + MLP structure of
src/model.py while supporting both 6h (42-node) and 12h (84-node) lookback horizons
and strict physiological-only mode (zero demographic/ICULOS leakage by default).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv, global_max_pool, global_mean_pool


class JournalXVitalRGCN(nn.Module):
    """2-Layer Relational Graph Convolutional Network for early ICU sepsis prediction."""

    def __init__(
        self,
        in_channels: int = 11,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_relations: int = 2,
        dropout: float = 0.30,
        demo_dim: int = 0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.demo_dim = int(demo_dim)
        self.convs = nn.ModuleList()
        self.relus = nn.ModuleList()
        self.drops = nn.ModuleList()

        self.convs.append(RGCNConv(in_channels, hidden_dim, num_relations=num_relations))
        self.relus.append(nn.ReLU())
        self.drops.append(nn.Dropout(dropout))

        for _ in range(num_layers - 1):
            self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations))
            self.relus.append(nn.ReLU())
            self.drops.append(nn.Dropout(dropout))

        fusion_in = hidden_dim * 2 + self.demo_dim
        self.fc1 = nn.Linear(fusion_in, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        demo_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logit [B], graph_embedding [B, 2*hidden_dim])."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index, edge_type)
            h = self.drops[i](self.relus[i](h))

        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1)

        if self.demo_dim > 0:
            if demo_feats is None:
                raise ValueError(f"demo_feats required when demo_dim={self.demo_dim}")
            fused = torch.cat([graph_embedding, demo_feats], dim=1)
        else:
            fused = graph_embedding

        out = self.drop_fc(self.relu_fc(self.fc1(fused)))
        logit = self.fc2(out).view(-1)
        return logit, graph_embedding
