"""Causal GRU / LSTM temporal baseline architecture operating on comparable vital sequences."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class VitalTemporalRNN(nn.Module):
    """Causal multi-layer GRU or LSTM sequence baseline over (B, W, C_seq) vital tensors.

    Produces both raw classification logits and a 128-d sequence embedding (last_step + mean_pool)
    aligned structurally with the RGCN dual-pooled representation.
    """

    def __init__(
        self,
        in_channels: int = 21,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.30,
        rnn_type: str = "gru",
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if self.rnn_type == "gru":
            self.rnn: nn.Module = nn.GRU(
                input_size=in_channels,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=False,
            )
        elif self.rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=in_channels,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
                bidirectional=False,
            )
        else:
            raise ValueError(f"Unsupported rnn_type={rnn_type}; expected 'gru' or 'lstm'")

        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on shape [B, W, in_channels] -> (logit [B], embedding [B, 2*hidden_dim])."""
        out, _ = self.rnn(x_seq)  # [B, W, hidden_dim]
        last_h = out[:, -1, :]
        mean_h = out.mean(dim=1)
        emb = torch.cat([last_h, mean_h], dim=1)
        h = self.drop(self.relu(self.fc1(emb)))
        logit = self.fc2(h).view(-1)
        return logit, emb
