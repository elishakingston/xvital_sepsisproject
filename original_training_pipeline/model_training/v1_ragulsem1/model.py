"""
X-VitalGNN PyTorch Geometric Model Architecture.

This module implements the XVitalGNN graph neural network architecture using
Graph Attention Networks (GATv2Conv) for early sepsis prediction:
- Multi-head Graph Attention Layers (GATv2)
- Batch Normalization & Non-linear Activation (ReLU)
- Dropout Regularization
- Residual Skip Connections
- Global Mean Pooling
- Fully Connected Binary Classification Output
"""

import sys
from pathlib import Path
from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, global_mean_pool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def get_device() -> torch.device:
    """
    Automatically detect and return available device (CUDA GPU, Apple MPS, or CPU).

    Returns:
        torch.device object corresponding to optimal hardware accelerator.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class XVitalGNN(nn.Module):
    """
    XVitalGNN Model Architecture.

    Graph Neural Network for Vital-Sign graphs using GATv2 layers, batch normalization,
    residual connections, and global pooling.

    Architecture Flow:
        Input Graph -> GATv2 Layer 1 -> BatchNorm -> ReLU -> Dropout -> Residual Add
        -> GATv2 Layer 2 -> BatchNorm -> ReLU -> Global Mean Pooling
        -> Fully Connected Layer -> Output Logit
    """

    def __init__(
        self,
        in_channels: int = 11,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
        out_channels: int = 1,
    ) -> None:
        """
        Initialize the XVitalGNN model.

        Args:
            in_channels: Dimension of input node features (default: 11).
            hidden_dim: Number of hidden channels per attention head (default: 64).
            heads: Number of attention heads for GATv2 layers (default: 4).
            dropout: Dropout probability for regularization (default: 0.2).
            out_channels: Dimension of output prediction (default: 1 for binary classification).
        """
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout_prob = dropout
        self.out_channels = out_channels

        # GATv2 Layer 1 (Multi-head attention with concatenation)
        # Output dimension = hidden_dim * heads
        gat1_out_dim = hidden_dim * heads
        self.gat1 = GATv2Conv(
            in_channels=in_channels,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
        )
        self.bn1 = nn.BatchNorm1d(gat1_out_dim)

        # Residual projection for GAT Layer 1
        if in_channels != gat1_out_dim:
            self.res_proj1 = nn.Linear(in_channels, gat1_out_dim)
        else:
            self.res_proj1 = nn.Identity()

        # GATv2 Layer 2 (Averaging / Single-head reduction)
        # Input dimension = gat1_out_dim, Output dimension = hidden_dim
        self.gat2 = GATv2Conv(
            in_channels=gat1_out_dim,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
        )
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        # Fully Connected Classification Layer
        self.fc = nn.Linear(hidden_dim, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass of the XVitalGNN model.

        Args:
            x: Node feature matrix of shape [total_nodes, in_channels].
            edge_index: Graph edge indices of shape [2, total_edges].
            batch: Graph batch assignment vector of shape [total_nodes].
                   If None, assumes a single graph (all zeros).

        Returns:
            Output logits tensor of shape [batch_size, out_channels].
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # -------------------------------------------------------------
        # Stage 1: GATv2 Layer 1 + BatchNorm + ReLU + Dropout + Residual
        # -------------------------------------------------------------
        identity1 = self.res_proj1(x)

        h1 = self.gat1(x, edge_index)
        h1 = self.bn1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=self.dropout_prob, training=self.training)

        # Residual connection
        h1 = h1 + identity1

        # -------------------------------------------------------------
        # Stage 2: GATv2 Layer 2 + BatchNorm + ReLU
        # -------------------------------------------------------------
        h2 = self.gat2(h1, edge_index)
        h2 = self.bn2(h2)
        h2 = F.relu(h2)

        # -------------------------------------------------------------
        # Stage 3: Global Mean Pooling & Final Classifier
        # -------------------------------------------------------------
        graph_embed = global_mean_pool(h2, batch)
        out = self.fc(graph_embed)

        return out

    def forward_data(self, data: Union[Data, Batch]) -> torch.Tensor:
        """
        Convenience wrapper to pass PyTorch Geometric Data or Batch objects directly.

        Args:
            data: PyTorch Geometric Data or Batch object.

        Returns:
            Output logits tensor of shape [batch_size, out_channels].
        """
        return self.forward(x=data.x, edge_index=data.edge_index, batch=getattr(data, "batch", None))


if __name__ == "__main__":
    device = get_device()
    print(f"Executing XVitalGNN model test on device: {device}")

    # Instantiate model
    model = XVitalGNN(
        in_channels=11,
        hidden_dim=64,
        heads=4,
        dropout=0.2,
        out_channels=1,
    ).to(device)

    print("\n" + "=" * 60)
    print("X-VitalGNN MODEL ARCHITECTURE SUMMARY")
    print("=" * 60)
    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal Trainable Parameters: {total_params:,}")
    print("=" * 60)

    # Test forward pass with dummy graph batch (batch size = 2, 40 nodes each)
    dummy_x = torch.randn(80, 11, device=device)
    dummy_edge_index = torch.randint(0, 40, (2, 240), device=device)
    dummy_batch = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(40, dtype=torch.long)]).to(device)

    model.eval()
    with torch.no_grad():
        out_logits = model(dummy_x, dummy_edge_index, dummy_batch)
        probs = torch.sigmoid(out_logits)

    print(f"\nDummy Forward Pass Output (Logits): {out_logits.shape}")
    print(f"Dummy Forward Pass Output (Probs):  {probs.squeeze().tolist()}")
    print("XVitalGNN Model class verification completed successfully!")
