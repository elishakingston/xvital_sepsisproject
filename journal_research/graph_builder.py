"""Comparable 6h (42-node) and 12h (84-node) spatio-temporal graph builders."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from .config import NUM_VITALS

NODE_FEATURE_DIM = 11  # [norm_val, mask, time_norm, delta, vital_one_hot(7)]


def expected_edge_counts(lookback_hours: int, num_vitals: int = NUM_VITALS) -> Dict[str, int]:
    """Return exact undirected and directed edge counts for a (lookback_hours x num_vitals) grid."""
    if lookback_hours < 2:
        raise ValueError(f"lookback_hours must be >= 2, got {lookback_hours}")
    temporal_undirected = (lookback_hours - 1) * num_vitals
    cross_vital_undirected = lookback_hours * (num_vitals * (num_vitals - 1) // 2)
    total_undirected = temporal_undirected + cross_vital_undirected
    return {
        "num_nodes": lookback_hours * num_vitals,
        "temporal_undirected": temporal_undirected,
        "temporal_directed": temporal_undirected * 2,
        "cross_vital_undirected": cross_vital_undirected,
        "cross_vital_directed": cross_vital_undirected * 2,
        "total_undirected": total_undirected,
        "total_directed": total_undirected * 2,
    }


@lru_cache(maxsize=8)
def build_spatiotemporal_topology(
    lookback_hours: int,
    num_vitals: int = NUM_VITALS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct static bidirectional multi-relational topology for a W-hour vital graph.

    Relation 0 (Temporal): (t, v) <-> (t+1, v)
    Relation 1 (Cross-Vital): (t, v1) <-> (t, v2)
    """
    counts = expected_edge_counts(lookback_hours, num_vitals)
    edge_list = []
    edge_types = []

    for v in range(num_vitals):
        for t in range(lookback_hours - 1):
            u = t * num_vitals + v
            w = (t + 1) * num_vitals + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])

    for t in range(lookback_hours):
        for v1 in range(num_vitals):
            for v2 in range(v1 + 1, num_vitals):
                u = t * num_vitals + v1
                w = t * num_vitals + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)

    assert edge_index.shape == (2, counts["total_directed"])
    assert int((edge_type == 0).sum().item()) == counts["temporal_directed"]
    assert int((edge_type == 1).sum().item()) == counts["cross_vital_directed"]
    return edge_index, edge_type


def build_comparable_graph(
    preprocessed_dict: Dict[str, np.ndarray],
    lookback_hours: int,
    label: int = 0,
    num_vitals: int = NUM_VITALS,
) -> Data:
    """Build a PyTorch Geometric Data graph for either W=6 (42 nodes) or W=12 (84 nodes).

    Preserves exact 11-dimensional node features [val, mask, time_norm, delta, one_hot(7)]
    with zero leakage of patient identifiers, ICULOS, or future labels.
    """
    norm_vals = preprocessed_dict["normalized"]
    masks = preprocessed_dict["mask"]
    deltas = preprocessed_dict["delta"]

    expected_shape = (lookback_hours, num_vitals)
    if norm_vals.shape != expected_shape or masks.shape != expected_shape or deltas.shape != expected_shape:
        raise ValueError(
            f"Preprocessed matrices must have shape {expected_shape}, got "
            f"norm={norm_vals.shape}, mask={masks.shape}, delta={deltas.shape}"
        )

    edge_index, edge_type = build_spatiotemporal_topology(lookback_hours, num_vitals)
    node_features = np.zeros((lookback_hours * num_vitals, 4 + num_vitals), dtype=np.float32)

    idx = 0
    for t in range(lookback_hours):
        time_norm = float(t) / float(lookback_hours - 1)
        for v in range(num_vitals):
            node_features[idx, 0] = norm_vals[t, v]
            node_features[idx, 1] = masks[t, v]
            node_features[idx, 2] = time_norm
            node_features[idx, 3] = deltas[t, v]
            node_features[idx, 4 + v] = 1.0
            idx += 1

    x = torch.from_numpy(node_features)
    if torch.isnan(x).any() or torch.isinf(x).any():
        raise ValueError("Graph node feature tensor contains NaN or Inf")

    return Data(
        x=x,
        edge_index=edge_index.clone(),
        edge_type=edge_type.clone(),
        y=torch.tensor([int(label)], dtype=torch.long),
        num_nodes=lookback_hours * num_vitals,
    )
