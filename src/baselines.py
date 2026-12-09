"""
Baseline Model Architectures for X-VitalGNN Comparative Benchmarking (Phase Q)
Includes:
1. Clinical Summary Feature Extraction & Logistic Regression
2. Bi-directional / Sequential LSTM Sepsis Predictor
3. Sequential GRU Sepsis Predictor
4. Homogeneous Graph Convolutional Network (GCN)
5. Single-Relation Relational Graph Convolutional Network (RGCN)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, RGCNConv, global_mean_pool, global_max_pool
from sklearn.linear_model import LogisticRegression

# 1. Clinical Feature Extraction
def extract_clinical_temporal_summary_features(vitals_raw):
    """
    Extracts 49 transparent clinical features from 12 hourly observations x 7 vitals:
    - Last measured value (7)
    - Mean (7)
    - Std dev (7)
    - Min (7)
    - Max (7)
    - Delta (first observed to last observed) (7)
    - Missingness percentage (7)
    Total: 7 vitals * 7 summary metrics = 49 features.
    """
    W, num_vitals = vitals_raw.shape
    features = []
    
    for v in range(num_vitals):
        series = vitals_raw[:, v]
        observed = series[~np.isnan(series)]
        
        miss_rate = np.isnan(series).mean()
        if len(observed) > 0:
            last_val = observed[-1]
            first_val = observed[0]
            mean_val = observed.mean()
            std_val = observed.std() if len(observed) > 1 else 0.0
            min_val = observed.min()
            max_val = observed.max()
            delta_val = last_val - first_val
        else:
            last_val = 0.0
            first_val = 0.0
            mean_val = 0.0
            std_val = 0.0
            min_val = 0.0
            max_val = 0.0
            delta_val = 0.0
            
        features.extend([last_val, mean_val, std_val, min_val, max_val, delta_val, miss_rate])
        
    return np.array(features, dtype=np.float32)

# 2. LSTM Sequential Baseline
class LSTMSequenceModel(nn.Module):
    """
    2-Layer LSTM with 64 hidden units for 12-hour vital sequences (12 x 14: vitals + mask).
    """
    def __init__(self, input_dim=14, hidden_dim=64, num_layers=2, dropout=0.30):
        super(LSTMSequenceModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: (B, 12, 14)
        out, (hn, cn) = self.lstm(x)
        # Use final hidden state from top LSTM layer
        last_hidden = hn[-1]  # (B, 64)
        last_hidden = self.dropout(last_hidden)
        logit = self.fc(last_hidden)
        return logit.squeeze(-1)

# 3. GRU Sequential Baseline
class GRUSequenceModel(nn.Module):
    """
    2-Layer GRU with 64 hidden units for 12-hour vital sequences (12 x 14: vitals + mask).
    """
    def __init__(self, input_dim=14, hidden_dim=64, num_layers=2, dropout=0.30):
        super(GRUSequenceModel, self).__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: (B, 12, 14)
        out, hn = self.gru(x)
        last_hidden = hn[-1]  # (B, 64)
        last_hidden = self.dropout(last_hidden)
        logit = self.fc(last_hidden)
        return logit.squeeze(-1)

# 4. Standard Homogeneous GCN Baseline (No Relational Distinction)
class HomogeneousGCN(nn.Module):
    """
    2-Layer Graph Convolutional Network (GCNConv) operating over the 84-node spatio-temporal lattice
    with 329 undirected edges, treating all edges as homogeneous.
    """
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30):
        super(HomogeneousGCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Dual Pooling Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        h = F.relu(self.conv1(x, edge_index))
        h = self.dropout(h)
        h = F.relu(self.conv2(h, edge_index))
        h = self.dropout(h)
        
        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        emb = torch.cat([mean_pool, max_pool], dim=1)
        
        logit = self.classifier(emb)
        return logit.squeeze(-1), emb

# 5. Single-Relation RGCN Baseline (All edge types set to 0)
class SingleRelationRGCN(nn.Module):
    """
    2-Layer RGCN with num_relations=1, assessing performance when edge types are not distinguished.
    """
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30):
        super(SingleRelationRGCN, self).__init__()
        self.conv1 = RGCNConv(in_channels, hidden_dim, num_relations=1)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=1)
        self.dropout = nn.Dropout(dropout)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x, edge_index, edge_type=None, batch=None):
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        h = F.relu(self.conv1(x, edge_index, edge_type))
        h = self.dropout(h)
        h = F.relu(self.conv2(h, edge_index, edge_type))
        h = self.dropout(h)
        
        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        emb = torch.cat([mean_pool, max_pool], dim=1)
        
        logit = self.classifier(emb)
        return logit.squeeze(-1), emb
