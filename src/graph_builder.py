"""
84-Node Spatio-Temporal Graph Construction for X-VitalGNN.
"""

import numpy as np
import torch
from torch_geometric.data import Data
from src.config import (
    LOOKBACK_HOURS, NUM_VITALS, NUM_NODES, VITAL_SIGNS,
    TIME_LABELS_12H, TOTAL_UNDIRECTED_EDGES, TOTAL_DIRECTED_EDGES
)

def build_84node_graph_topology(lookback_hours=LOOKBACK_HOURS):
    """
    Constructs the static multi-relational edge index and relation types for the 84-node graph:
    - Relation 0 (Temporal): 77 undirected edges (154 directed pairs) connecting (t, v) <-> (t+1, v)
    - Relation 1 (Cross-Vital): 252 undirected edges (504 directed pairs) connecting (t, v1) <-> (t, v2)
    Total: 329 undirected edges (658 directed pairs).
    """
    edge_list = []
    edge_types = []
    
    # 1. Temporal Edges (Relation 0)
    for v in range(NUM_VITALS):
        for t in range(lookback_hours - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
            
    # 2. Cross-Vital Edges (Relation 1)
    for t in range(lookback_hours):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
                
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    
    # Assertions
    assert edge_index.size(1) == TOTAL_DIRECTED_EDGES, f"Expected {TOTAL_DIRECTED_EDGES} directed edges, got {edge_index.size(1)}"
    assert (edge_type == 0).sum().item() == 77 * 2, "Temporal edge count mismatch"
    assert (edge_type == 1).sum().item() == 252 * 2, "Cross-vital edge count mismatch"
    
    return edge_index, edge_type

STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N = build_84node_graph_topology(LOOKBACK_HOURS)

def build_graph_from_preprocessed_window(preprocessed_dict, sample_metadata=None):
    """
    Constructs a PyTorch Geometric Data object with 84 nodes and 11 features per node.
    """
    norm_vals = preprocessed_dict['normalized']  # (12, 7)
    masks = preprocessed_dict['mask']            # (12, 7)
    deltas = preprocessed_dict['delta']          # (12, 7)
    
    node_features = []
    node_metadata = []
    
    for t in range(LOOKBACK_HOURS):
        time_norm = t / (LOOKBACK_HOURS - 1.0)
        for v in range(NUM_VITALS):
            node_idx = t * NUM_VITALS + v
            val = norm_vals[t, v]
            mask = masks[t, v]
            delta = deltas[t, v]
            
            one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
            one_hot[v] = 1.0
            
            # 11-dimensional feature vector: [val, mask, time_norm, delta, one_hot(7)]
            feat = np.concatenate([[val], [mask], [time_norm], [delta], one_hot]).astype(np.float32)
            node_features.append(feat)
            
            node_metadata.append({
                'node_idx': node_idx,
                'vital': VITAL_SIGNS[v],
                'vital_idx': v,
                'time_step': t,
                'time_label': TIME_LABELS_12H[t],
                'is_observed': bool(mask == 1.0),
                'norm_value': float(val),
                'delta': float(delta)
            })
            
    x = torch.tensor(np.array(node_features), dtype=torch.float32)
    
    y_val = sample_metadata.get('label', 0) if sample_metadata else 0
    y = torch.tensor([y_val], dtype=torch.long)
    
    data = Data(
        x=x,
        edge_index=STATIC_EDGE_INDEX_84N.clone(),
        edge_type=STATIC_EDGE_TYPE_84N.clone(),
        y=y
    )
    
    if sample_metadata:
        raw_pid = sample_metadata.get('patient_id', -1)
        try:
            data.patient_id = int(raw_pid)
        except (ValueError, TypeError):
            data.patient_id = str(raw_pid)
        data.prediction_hour = float(sample_metadata.get('prediction_hour', -1.0))
        data.onset_hour = float(sample_metadata.get('onset_hour', -1.0))
        data.split = sample_metadata.get('split', 'unassigned')
        
    data.node_metadata = node_metadata
    return data
