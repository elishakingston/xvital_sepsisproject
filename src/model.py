"""
Temporal-Dynamics X-VitalGNN Architecture for Early Sepsis Prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool
from src.config import NODE_FEATURE_DIM, HIDDEN_DIM, NUM_RGCN_LAYERS, NUM_RELATIONS, DROPOUT

class TemporalDynamicsXVitalGNN(nn.Module):
    """
    2-Layer Relational Graph Convolutional Network (RGCN) with dual pooling (Mean + Max)
    and an MLP classifier for 6-hour-ahead sepsis risk prediction.
    """
    def __init__(
        self,
        in_channels=NODE_FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_RGCN_LAYERS,
        num_relations=NUM_RELATIONS,
        dropout=DROPOUT
    ):
        super(TemporalDynamicsXVitalGNN, self).__init__()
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
            
        # Graph-Level Classifier MLP: 128 (Mean + Max Pool) -> hidden_dim -> 1
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch=None, return_representations=False):
        """
        Forward message passing computation.
        Returns:
            - logit: Raw classification logit
            - (optional) prob: Sigmoid risk probability
            - (optional) graph_embedding: 128-dim graph-level representation
            - (optional) node_reprs: Node-level hidden representations [N, hidden_dim]
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        h = x
        node_layer_outputs = []
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index, edge_type)
            h = self.relus[i](h)
            h = self.drops[i](h)
            node_layer_outputs.append(h)
            
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1)  # [batch_size, hidden_dim * 2]
        
        out = self.fc1(graph_embedding)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logit = self.fc2(out).view(-1)
        
        if return_representations:
            prob = torch.sigmoid(logit)
            return {
                'logit': logit,
                'prob': prob,
                'graph_embedding': graph_embedding,
                'node_representations': h
            }
            
        return logit, graph_embedding
