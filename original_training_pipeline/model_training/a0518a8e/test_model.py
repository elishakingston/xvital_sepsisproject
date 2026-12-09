import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
import copy
import time

# Verify device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Define XVitalGNN Architecture
class XVitalGNN(nn.Module):
    def __init__(self, in_channels=10, hidden_dim=64, num_relations=2, dropout=0.30):
        super(XVitalGNN, self).__init__()
        self.conv1 = RGCNConv(in_channels, hidden_dim, num_relations=num_relations)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        
        # MLP classifier: 128 (mean_pool + max_pool) -> 64 -> 1
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch):
        # Layer 1: Edge-aware Relational Graph Convolution
        h = self.conv1(x, edge_index, edge_type)
        h = self.relu1(h)
        h = self.drop1(h)
        
        # Layer 2: Edge-aware Relational Graph Convolution
        h = self.conv2(h, edge_index, edge_type)
        h = self.relu2(h)
        h = self.drop2(h)
        
        # Dual Graph-Level Pooling: Mean + Max
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1) # [batch_size, 128]
        
        # Classifier MLP
        out = self.fc1(graph_embedding)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logits = self.fc2(out).squeeze(-1) # [batch_size]
        
        return logits, graph_embedding

# Quick test with mock batch
mock_model = XVitalGNN().to(device)
print(mock_model)
num_params = sum(p.numel() for p in mock_model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {num_params:,}")
