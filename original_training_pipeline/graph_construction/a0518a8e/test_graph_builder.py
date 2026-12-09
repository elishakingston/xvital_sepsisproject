import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
import networkx as nx
import matplotlib.pyplot as plt

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LOOKBACK_HOURS = 6
NUM_VITALS = len(VITAL_SIGNS)
NUM_NODES = LOOKBACK_HOURS * NUM_VITALS

def build_temporal_vital_graph(sample):
    """
    Constructs a 42-node spatio-temporal vital sign graph from a 6-hour temporal sample.
    """
    vitals_norm = sample['vitals_normalized'] # (6, 7)
    missing_mask = sample['missing_mask']     # (6, 7)
    timestamps = sample['historical_timestamps'] # list of 6 hours
    
    # 1. Build Node Features (42 nodes, 10 feature dims)
    # [val (1), mask (1), time_norm (1), vital_onehot (7)]
    node_features = []
    node_metadata = []
    
    for t in range(LOOKBACK_HOURS):
        time_norm = t / (LOOKBACK_HOURS - 1.0) # 0.0 to 1.0
        for v in range(NUM_VITALS):
            node_idx = t * NUM_VITALS + v
            val = vitals_norm[t, v]
            mask = missing_mask[t, v]
            
            one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
            one_hot[v] = 1.0
            
            feat = np.concatenate([[val], [mask], [time_norm], one_hot]).astype(np.float32)
            node_features.append(feat)
            
            node_metadata.append({
                'node_idx': node_idx,
                'vital': VITAL_SIGNS[v],
                'vital_idx': v,
                'time_step': t,
                'time_label': f"t-{LOOKBACK_HOURS - t}h",
                'iculos': timestamps[t],
                'is_observed': bool(mask == 1.0)
            })
            
    x = torch.tensor(np.array(node_features), dtype=torch.float32)
    
    # 2. Build Deterministic Edges and Edge Types
    # Edge Type 0: Temporal Edges (adjacent hours for same vital)
    # Edge Type 1: Same-Time Cross-Vital Edges (all vitals at same hour)
    edge_list = []
    edge_types = []
    
    # Temporal edges: connect (t, v) <-> (t+1, v)
    for v in range(NUM_VITALS):
        for t in range(LOOKBACK_HOURS - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            # Add undirected edges as directed pairs
            edge_list.append([u, w])
            edge_list.append([w, u])
            edge_types.append(0)
            edge_types.append(0)
            
    # Same-time cross-vital edges: connect (t, v1) <-> (t, v2) for all v1 < v2
    for t in range(LOOKBACK_HOURS):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.append([u, w])
                edge_list.append([w, u])
                edge_types.append(1)
                edge_types.append(1)
                
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    y = torch.tensor([sample['label']], dtype=torch.long)
    
    # 3. Create PyTorch Geometric Data object
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        patient_id=int(sample['patient_id']),
        prediction_hour=float(sample['prediction_hour']),
        onset_hour=float(sample['onset_hour']) if not np.isnan(sample['onset_hour']) else -1.0,
        split=sample.get('split', 'train')
    )
    data.node_metadata = node_metadata
    return data

# Test with a mock sample
mock_sample = {
    'patient_id': 17072,
    'prediction_hour': 25.0,
    'onset_hour': 31.0,
    'label': 1,
    'split': 'train',
    'historical_timestamps': [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
    'vitals_normalized': np.random.randn(6, 7).astype(np.float32),
    'missing_mask': np.ones((6, 7), dtype=np.float32)
}

g = build_temporal_vital_graph(mock_sample)
print("Graph constructed successfully:")
print(f"  Nodes: {g.num_nodes}")
print(f"  Node feature shape: {g.x.shape}")
print(f"  Edge index shape: {g.edge_index.shape}")
print(f"  Edge type shape: {g.edge_type.shape}")
print(f"  Temporal edges (directed): {(g.edge_type == 0).sum().item()}")
print(f"  Same-time edges (directed): {(g.edge_type == 1).sum().item()}")
print(f"  Label: {g.y.item()}")
print(f"  Patient ID: {g.patient_id}")
print(f"  Prediction hour: {g.prediction_hour}")

# Compute NetworkX stats
G = nx.Graph()
for i in range(42):
    G.add_node(i)
for i in range(0, g.edge_index.shape[1], 2):
    u = g.edge_index[0, i].item()
    v = g.edge_index[1, i].item()
    etype = g.edge_type[i].item()
    G.add_edge(u, v, edge_type=etype)

print(f"\nNetworkX Undirected Stats:")
print(f"  Nodes: {G.number_of_nodes()}")
print(f"  Undirected Edges: {G.number_of_edges()}")
print(f"  Graph Density: {nx.density(G):.4f}")
print(f"  Is Connected: {nx.is_connected(G)}")
degrees = [d for n, d in G.degree()]
print(f"  Degree Min/Max/Mean: {min(degrees)} / {max(degrees)} / {np.mean(degrees):.2f}")
