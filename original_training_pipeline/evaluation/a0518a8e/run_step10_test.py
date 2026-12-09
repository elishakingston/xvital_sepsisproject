import os
import sys
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

# Set seeds
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data_path = r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv"
df_raw = pd.read_csv(data_path)

trailing_boundary_mask = (
    df_raw['Patient_ID'].isna() &
    df_raw['ICULOS'].isna() &
    df_raw['Age'].isna() &
    df_raw['Gender'].isna() &
    df_raw['SepsisLabel'].isna()
)
df_clean = df_raw[~trailing_boundary_mask].copy()
df_clean['Patient_ID'] = df_clean['Patient_ID'].astype(int)
df_clean['SepsisLabel'] = df_clean['SepsisLabel'].astype(int)

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
REQUIRED_COLS = ["Patient_ID", "ICULOS", "SepsisLabel"] + VITAL_SIGNS
df_vitals = df_clean[REQUIRED_COLS].sort_values(by=['Patient_ID', 'ICULOS']).reset_index(drop=True)

patient_groups = {pid: grp.reset_index(drop=True) for pid, grp in df_vitals.groupby('Patient_ID', sort=False)}
patient_onset_hours = {}
patient_septic_status = {}

for pid, grp in patient_groups.items():
    pos_indices = np.where(grp['SepsisLabel'].values == 1)[0]
    if len(pos_indices) > 0:
        first_idx = pos_indices[0]
        patient_onset_hours[pid] = float(grp['ICULOS'].values[first_idx])
        patient_septic_status[pid] = 1
    else:
        patient_onset_hours[pid] = np.nan
        patient_septic_status[pid] = 0

LOOKBACK_12H = 12
PREDICTION_HORIZON = 6

raw_samples_12h = []
for pid, grp in patient_groups.items():
    iculos = grp['ICULOS'].values
    labels = grp['SepsisLabel'].values
    vitals_matrix = grp[VITAL_SIGNS].values
    N = len(grp)
    
    if patient_septic_status[pid] == 1:
        onset_row = np.where(labels == 1)[0][0]
        pred_row = onset_row - PREDICTION_HORIZON
        start_row = pred_row - LOOKBACK_12H + 1
        
        if start_row >= 0:
            sample = {
                'patient_id': int(pid),
                'prediction_hour': float(iculos[pred_row]),
                'onset_hour': float(patient_onset_hours[pid]),
                'label': 1,
                'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
            }
            raw_samples_12h.append(sample)
    else:
        for start_row in range(0, N - LOOKBACK_12H + 1, LOOKBACK_12H):
            pred_row = start_row + LOOKBACK_12H - 1
            sample = {
                'patient_id': int(pid),
                'prediction_hour': float(iculos[pred_row]),
                'onset_hour': np.nan,
                'label': 0,
                'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
            }
            raw_samples_12h.append(sample)

sample_pids = np.array(list(set(s['patient_id'] for s in raw_samples_12h)))
sample_pid_labels = np.array([patient_septic_status[pid] for pid in sample_pids])

train_pids, temp_pids, _, temp_labels = train_test_split(
    sample_pids, sample_pid_labels, test_size=0.30, random_state=42, stratify=sample_pid_labels
)
val_pids, test_pids, _, _ = train_test_split(
    temp_pids, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
)

train_pid_set = set(train_pids)
val_pid_set = set(val_pids)
test_pid_set = set(test_pids)

train_matrices = [s['vitals_raw'] for s in raw_samples_12h if s['patient_id'] in train_pid_set]
train_concat = np.concatenate(train_matrices, axis=0)

train_means = np.nanmean(train_concat, axis=0)
train_stds = np.nanstd(train_concat, axis=0)
train_medians = np.nanmedian(train_concat, axis=0)
train_stds = np.where(train_stds == 0, 1.0, train_stds)

NUM_VITALS = len(VITAL_SIGNS)

def build_topology(lookback):
    edge_list = []
    edge_types = []
    for v in range(NUM_VITALS):
        for t in range(lookback - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
    for t in range(lookback):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type

STATIC_EDGE_INDEX_12H, STATIC_EDGE_TYPE_12H = build_topology(12)

def preprocess_and_build_graphs(samples, lookback, edge_index, edge_type):
    processed_graphs = []
    for s in samples:
        raw = s['vitals_raw']
        mask = (~np.isnan(raw)).astype(np.float32)
        
        df_w = pd.DataFrame(raw, columns=VITAL_SIGNS).ffill().bfill()
        for v_idx, v_name in enumerate(VITAL_SIGNS):
            df_w[v_name] = df_w[v_name].fillna(train_medians[v_idx])
            
        imputed = df_w.values.astype(np.float32)
        normalized = ((imputed - train_means) / train_stds).astype(np.float32)
        
        deltas = np.zeros_like(normalized, dtype=np.float32)
        for t in range(1, lookback):
            for v in range(NUM_VITALS):
                if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                    deltas[t, v] = normalized[t, v] - normalized[t-1, v]
                else:
                    deltas[t, v] = 0.0
                    
        node_features = []
        for t in range(lookback):
            time_norm = t / (lookback - 1.0)
            for v in range(NUM_VITALS):
                val = normalized[t, v]
                m = mask[t, v]
                d = deltas[t, v]
                one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
                one_hot[v] = 1.0
                feat = np.concatenate([[val], [m], [time_norm], [d], one_hot]).astype(np.float32)
                node_features.append(feat)
                
        x = torch.tensor(np.array(node_features), dtype=torch.float32)
        y = torch.tensor([s['label']], dtype=torch.long)
        
        pid = s['patient_id']
        split_name = 'train' if pid in train_pid_set else ('val' if pid in val_pid_set else 'test')
        
        g = Data(
            x=x,
            edge_index=edge_index.clone(),
            edge_type=edge_type.clone(),
            y=y,
            patient_id=int(pid),
            split=split_name
        )
        processed_graphs.append(g)
    return processed_graphs

graphs_12h = preprocess_and_build_graphs(raw_samples_12h, 12, STATIC_EDGE_INDEX_12H, STATIC_EDGE_TYPE_12H)
train_graphs = [g for g in graphs_12h if g.split == 'train']
val_graphs = [g for g in graphs_12h if g.split == 'val']
test_graphs = [g for g in graphs_12h if g.split == 'test']

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.90, gamma=1.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * torch.pow((1.0 - p_t), self.gamma)
        loss = focal_weight * bce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

class GenericXVitalGNN(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.30):
        super(GenericXVitalGNN, self).__init__()
        self.num_layers = num_layers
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
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1)
        out = self.fc1(graph_embedding)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logits = self.fc2(out).squeeze(-1)
        return logits, graph_embedding

train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

model = GenericXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
criterion = FocalLoss(alpha=0.90, gamma=1.0)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

best_val_auroc = 0.0
best_state = None

for epoch in range(1, 30):
    model.train()
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        loss = criterion(logits, batch.y.float())
        loss.backward()
        optimizer.step()
        
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    auroc = roc_auc_score(all_labels, all_probs)
    if auroc > best_val_auroc:
        best_val_auroc = auroc
        best_state = copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
model.eval()

# Evaluate on Held-out Test Cohort using Threshold = 0.36
test_probs = []
test_labels = []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        test_probs.extend(torch.sigmoid(logits).cpu().numpy())
        test_labels.extend(batch.y.cpu().numpy())

test_probs = np.array(test_probs)
test_labels = np.array(test_labels)

THRESHOLD = 0.36
test_preds = (test_probs >= THRESHOLD).astype(int)

acc = accuracy_score(test_labels, test_preds)
prec = precision_score(test_labels, test_preds, zero_division=0)
rec = recall_score(test_labels, test_preds, zero_division=0)
f1 = f1_score(test_labels, test_preds, zero_division=0)
cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
auroc = roc_auc_score(test_labels, test_probs)
auprc = average_precision_score(test_labels, test_probs)

print("\n==================================================")
print("FINAL HELD-OUT TEST EVALUATION (EXACT SINGLE PASS)")
print("==================================================")
print("Model:")
print("12-hour Temporal-Dynamics X-VitalGNN")
print("\nThreshold:")
print(f"{THRESHOLD:.2f}")
print("\nAccuracy:")
print(f"{acc*100:.2f}%")
print("\nPrecision:")
print(f"{prec*100:.2f}% ({prec:.4f})")
print("\nSensitivity:")
print(f"{rec*100:.2f}% ({rec:.4f})")
print("\nSpecificity:")
print(f"{spec*100:.2f}% ({spec:.4f})")
print("\nF1:")
print(f"{f1:.4f}")
print("\nAUROC:")
print(f"{auroc:.4f}")
print("\nAUPRC:")
print(f"{auprc:.4f}")
print("\nTP:")
print(f"{tp}")
print("TN:")
print(f"{tn}")
print("FP:")
print(f"{fp}")
print("FN:")
print(f"{fn}")
print("==================================================")
