"""
Ablation Study Graph Topologies and Models for X-VitalGNN (Phase Q)
Evaluates specific components:
- Topologies: Full vs. No-Temporal-Edges vs. No-Cross-Vital-Edges vs. Single-Relation
- Feature Sets: Full (11-dim) vs. No-Delta (10-dim) vs. No-Mask (10-dim)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

def build_ablation_graph_topology(lookback_hours=12, num_vitals=7, topology="full"):
    """
    Builds static edge indices and edge types for ablation experiments:
    - 'full': 77 temporal (rel 0) + 252 cross-vital (rel 1) = 329 undirected edges (658 directed)
    - 'no_temporal': 252 cross-vital edges only (rel 0, num_relations=1) = 252 undirected (504 directed)
    - 'no_cross_vital': 77 temporal edges only (rel 0, num_relations=1) = 77 undirected (154 directed)
    - 'single_relation': 329 edges with edge_type = 0 for all (num_relations=1)
    """
    edge_list = []
    edge_types = []
    
    if topology in ["full", "no_cross_vital", "single_relation"]:
        # Temporal Edges
        for v in range(num_vitals):
            for t in range(lookback_hours - 1):
                u = t * num_vitals + v
                w = (t + 1) * num_vitals + v
                edge_list.extend([[u, w], [w, u]])
                rel = 0
                edge_types.extend([rel, rel])
                
    if topology in ["full", "no_temporal", "single_relation"]:
        # Cross-Vital Edges
        for t in range(lookback_hours):
            for v1 in range(num_vitals):
                for v2 in range(v1 + 1, num_vitals):
                    u = t * num_vitals + v1
                    w = t * num_vitals + v2
                    edge_list.extend([[u, w], [w, u]])
                    rel = 1 if topology == "full" else 0
                    edge_types.extend([rel, rel])
                    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    num_relations = 2 if topology == "full" else 1
    
    return edge_index, edge_type, num_relations

class AblationXVitalGNN(nn.Module):
    """
    Parametric X-VitalGNN model for ablation testing across arbitrary in_channels and num_relations.
    Matches TemporalDynamicsXVitalGNN layer naming exactly.
    """
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.30):
        super(AblationXVitalGNN, self).__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.relus = nn.ModuleList()
        self.drops = nn.ModuleList()
        
        # Layer 1
        self.convs.append(RGCNConv(in_channels, hidden_dim, num_relations=num_relations))
        self.relus.append(nn.ReLU())
        self.drops.append(nn.Dropout(dropout))
        
        # Subsequent layers
        for _ in range(num_layers - 1):
            self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations))
            self.relus.append(nn.ReLU())
            self.drops.append(nn.Dropout(dropout))
            
        # MLP Classifier: 128 (Mean + Max Pool) -> hidden_dim -> 1
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index, edge_type)
            h = self.relus[i](h)
            h = self.drops[i](h)
            
        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        emb = torch.cat([mean_pool, max_pool], dim=1)
        
        h_fc = self.fc1(emb)
        h_fc = self.relu_fc(h_fc)
        h_fc = self.drop_fc(h_fc)
        logit = self.fc2(h_fc)
        
        return logit.squeeze(-1), emb
