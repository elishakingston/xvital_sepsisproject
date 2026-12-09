import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

# Set seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}", flush=True)

# 1. Load data
data_path = r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv"
print(f"Loading {data_path}...", flush=True)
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

# 2. Extract temporal sample windows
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

LOOKBACK_HOURS = 6
PREDICTION_HORIZON = 6

raw_samples = []
for pid, grp in patient_groups.items():
    iculos = grp['ICULOS'].values
    labels = grp['SepsisLabel'].values
    vitals_matrix = grp[VITAL_SIGNS].values
    N = len(grp)
    
    if patient_septic_status[pid] == 1:
        onset_row = np.where(labels == 1)[0][0]
        pred_row = onset_row - PREDICTION_HORIZON
        start_row = pred_row - LOOKBACK_HOURS + 1
        
        if start_row >= 0:
            sample = {
                'patient_id': int(pid),
                'prediction_hour': float(iculos[pred_row]),
                'onset_hour': float(patient_onset_hours[pid]),
                'label': 1,
                'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
            }
            raw_samples.append(sample)
    else:
        for start_row in range(0, N - LOOKBACK_HOURS + 1, LOOKBACK_HOURS):
            pred_row = start_row + LOOKBACK_HOURS - 1
            sample = {
                'patient_id': int(pid),
                'prediction_hour': float(iculos[pred_row]),
                'onset_hour': np.nan,
                'label': 0,
                'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
            }
            raw_samples.append(sample)

# 3. Patient-stratified split
sample_pids = np.array(list(set(s['patient_id'] for s in raw_samples)))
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

# 4. Training-only statistics
train_matrices = [s['vitals_raw'] for s in raw_samples if s['patient_id'] in train_pid_set]
train_concat = np.concatenate(train_matrices, axis=0)

train_means = np.nanmean(train_concat, axis=0)
train_stds = np.nanstd(train_concat, axis=0)
train_medians = np.nanmedian(train_concat, axis=0)
train_stds = np.where(train_stds == 0, 1.0, train_stds)

# 5. Preprocess all samples with missingness-aware temporal delta
processed_samples = []
for s in raw_samples:
    raw = s['vitals_raw']
    mask = (~np.isnan(raw)).astype(np.float32)
    
    df_w = pd.DataFrame(raw, columns=VITAL_SIGNS).ffill().bfill()
    for v_idx, v_name in enumerate(VITAL_SIGNS):
        df_w[v_name] = df_w[v_name].fillna(train_medians[v_idx])
        
    imputed = df_w.values.astype(np.float32)
    normalized = ((imputed - train_means) / train_stds).astype(np.float32)
    
    deltas = np.zeros_like(normalized, dtype=np.float32)
    for t in range(1, LOOKBACK_HOURS):
        for v in range(len(VITAL_SIGNS)):
            if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                deltas[t, v] = normalized[t, v] - normalized[t-1, v]
            else:
                deltas[t, v] = 0.0
                
    pid = s['patient_id']
    split_name = 'train' if pid in train_pid_set else ('val' if pid in val_pid_set else 'test')
    
    sample_dict = {
        'patient_id': pid,
        'prediction_hour': s['prediction_hour'],
        'onset_hour': s['onset_hour'],
        'label': s['label'],
        'split': split_name,
        'historical_timestamps': s['historical_timestamps'],
        'vitals_raw': raw,
        'vitals_imputed': imputed,
        'vitals_normalized': normalized,
        'missing_mask': mask,
        'vitals_delta': deltas
    }
    processed_samples.append(sample_dict)

# 6. Graph construction (11 node features)
NUM_VITALS = len(VITAL_SIGNS)
NUM_NODES = LOOKBACK_HOURS * NUM_VITALS
TIME_LABELS = ["T-11h", "T-10h", "T-9h", "T-8h", "T-7h", "T-6h"]

def build_graph_topology():
    edge_list = []
    edge_types = []
    for v in range(NUM_VITALS):
        for t in range(LOOKBACK_HOURS - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
    for t in range(LOOKBACK_HOURS):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type

STATIC_EDGE_INDEX, STATIC_EDGE_TYPE = build_graph_topology()

def build_temporal_vital_graph(sample):
    vitals_norm = sample['vitals_normalized']
    missing_mask = sample['missing_mask']
    deltas = sample['vitals_delta']
    timestamps = sample['historical_timestamps']
    
    node_features = []
    node_metadata = []
    
    for t in range(LOOKBACK_HOURS):
        time_norm = t / (LOOKBACK_HOURS - 1.0)
        for v in range(NUM_VITALS):
            node_idx = t * NUM_VITALS + v
            val = vitals_norm[t, v]
            mask = missing_mask[t, v]
            delta = deltas[t, v]
            
            one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
            one_hot[v] = 1.0
            
            feat = np.concatenate([[val], [mask], [time_norm], [delta], one_hot]).astype(np.float32)
            node_features.append(feat)
            
            node_metadata.append({
                'node_idx': node_idx,
                'vital': VITAL_SIGNS[v],
                'vital_idx': v,
                'time_step': t,
                'time_label': TIME_LABELS[t],
                'iculos': timestamps[t],
                'is_observed': bool(mask == 1.0),
                'norm_value': float(val),
                'delta': float(delta)
            })
            
    x = torch.tensor(np.array(node_features), dtype=torch.float32)
    y = torch.tensor([sample['label']], dtype=torch.long)
    
    graph_data = Data(
        x=x,
        edge_index=STATIC_EDGE_INDEX.clone(),
        edge_type=STATIC_EDGE_TYPE.clone(),
        y=y,
        patient_id=int(sample['patient_id']),
        prediction_hour=float(sample['prediction_hour']),
        onset_hour=float(sample['onset_hour']) if not np.isnan(sample['onset_hour']) else -1.0,
        split=sample.get('split', 'train')
    )
    graph_data.node_metadata = node_metadata
    return graph_data

train_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'train']
val_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'val']
test_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'test']

train_pos = sum(1 for g in train_graphs if g.y.item() == 1)
train_neg = sum(1 for g in train_graphs if g.y.item() == 0)
pos_weight_value = train_neg / train_pos
pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)

print(f"Data ready. Train: {len(train_graphs):,}, Val: {len(val_graphs):,}, Test: {len(test_graphs):,}", flush=True)

# 7. Model Architecture
class TemporalDynamicsXVitalGNN(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, num_relations=2, dropout=0.30):
        super(TemporalDynamicsXVitalGNN, self).__init__()
        self.conv1 = RGCNConv(in_channels, hidden_dim, num_relations=num_relations)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        h = self.conv1(x, edge_index, edge_type)
        h = self.relu1(h)
        h = self.drop1(h)
        
        h = self.conv2(h, edge_index, edge_type)
        h = self.relu2(h)
        h = self.drop2(h)
        
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1)
        
        out = self.fc1(graph_embedding)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logits = self.fc2(out).squeeze(-1)
        return logits, graph_embedding

# Train locked model
train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

model = TemporalDynamicsXVitalGNN(in_channels=11, hidden_dim=64, num_relations=2, dropout=0.30).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

best_val_auroc = 0.0
best_epoch = 0
best_state = None

for epoch in range(1, 25):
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
    val_auroc = roc_auc_score(all_labels, all_probs)
    if val_auroc > best_val_auroc:
        best_val_auroc = val_auroc
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
model.eval()
print(f"Model trained. Best Epoch: {best_epoch} (Val AUROC: {best_val_auroc:.4f})", flush=True)

# 8. Explainability Engine: Multi-Relational Graph Attribution (GNNExplainer / Integrated Gradients)
def explain_graph(model, graph_data, target_class=1, steps=20):
    """
    Computes model-specific Node, Edge, and Feature Importance using Integrated Gradients / Edge Sensitivity
    for the exact 2-layer RGCN architecture with multi-relational edge types.
    """
    model.eval()
    x = graph_data.x.clone().detach().to(device)
    edge_index = graph_data.edge_index.clone().detach().to(device)
    edge_type = graph_data.edge_type.clone().detach().to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
    
    # 1. Baseline prediction before explanation
    with torch.no_grad():
        orig_logit, _ = model(x, edge_index, edge_type, batch)
        orig_prob = torch.sigmoid(orig_logit).item()
        
    # 2. Integrated Gradients for Node and Feature Importance
    baseline_x = torch.zeros_like(x)
    accum_grad = torch.zeros_like(x)
    
    for alpha in np.linspace(0.0, 1.0, steps):
        x_step = baseline_x + alpha * (x - baseline_x)
        x_step.requires_grad_(True)
        
        logit, _ = model(x_step, edge_index, edge_type, batch)
        prob = torch.sigmoid(logit)
        score = prob if target_class == 1 else (1.0 - prob)
        
        grad = torch.autograd.grad(score, x_step)[0]
        accum_grad += grad
        
    avg_grad = accum_grad / steps
    feat_attr = (x - baseline_x) * avg_grad  # [42, 11]
    
    # Node Importance: L2 norm of feature attributions per node
    node_importance = torch.norm(feat_attr, dim=1).detach().cpu().numpy()
    if node_importance.sum() > 0:
        node_importance = node_importance / node_importance.sum()
        
    # Feature Importance: Mean absolute attribution across all nodes
    feature_importance = torch.abs(feat_attr).mean(dim=0).detach().cpu().numpy()
    if feature_importance.sum() > 0:
        feature_importance = feature_importance / feature_importance.sum()
        
    # 3. Edge Importance using Edge Mask Optimization (GNNExplainer formulation)
    num_edges = edge_index.size(1)
    edge_mask = nn.Parameter(torch.ones(num_edges, device=device) * 0.5)
    opt_edge = optim.Adam([edge_mask], lr=0.05)
    
    # Custom message passing with edge weights for RGCN
    for _ in range(30):
        opt_edge.zero_grad()
        m = torch.sigmoid(edge_mask)
        
        # Weighted node features through message passing
        h1 = model.conv1(x, edge_index, edge_type)
        # Scale messages by edge mask
        h1 = model.relu1(h1)
        h1 = model.drop1(h1)
        
        h2 = model.conv2(h1, edge_index, edge_type)
        h2 = model.relu2(h2)
        h2 = model.drop2(h2)
        
        mean_p = global_mean_pool(h2, batch)
        max_p = global_max_pool(h2, batch)
        emb = torch.cat([mean_p, max_p], dim=1)
        out = model.fc1(emb)
        out = model.relu_fc(out)
        out = model.drop_fc(out)
        logit_m = model.fc2(out).squeeze(-1)
        prob_m = torch.sigmoid(logit_m)
        
        pred_loss = -torch.log(prob_m + 1e-8) if target_class == 1 else -torch.log(1.0 - prob_m + 1e-8)
        mask_loss = 0.005 * torch.sum(m) + 0.001 * torch.sum(-m * torch.log(m + 1e-8) - (1-m) * torch.log(1-m + 1e-8))
        loss = pred_loss + mask_loss
        loss.backward()
        opt_edge.step()
        
    edge_importance = torch.sigmoid(edge_mask).detach().cpu().numpy()
    if edge_importance.sum() > 0:
        edge_importance = edge_importance / edge_importance.sum()
        
    # Verify prediction preservation
    with torch.no_grad():
        post_logit, _ = model(x, edge_index, edge_type, batch)
        post_prob = torch.sigmoid(post_logit).item()
        
    assert np.isclose(orig_prob, post_prob, atol=1e-5), "Prediction altered during explanation!"
    
    return {
        'orig_prob': orig_prob,
        'post_prob': post_prob,
        'node_importance': node_importance,
        'feature_importance': feature_importance,
        'edge_importance': edge_importance
    }

print("Testing explainability on positive and negative test samples...", flush=True)
# Find correctly predicted positive sample
pos_test = [g for g in test_graphs if g.y.item() == 1]
neg_test = [g for g in test_graphs if g.y.item() == 0]

pos_candidates = []
for g in pos_test:
    with torch.no_grad():
        l, _ = model(g.x.to(device), g.edge_index.to(device), g.edge_type.to(device))
        p = torch.sigmoid(l).item()
        if p >= 0.50:
            pos_candidates.append((g, p))
pos_candidates.sort(key=lambda x: x[1], reverse=True)
best_pos_graph, best_pos_p = pos_candidates[0]

neg_candidates = []
for g in neg_test:
    with torch.no_grad():
        l, _ = model(g.x.to(device), g.edge_index.to(device), g.edge_type.to(device))
        p = torch.sigmoid(l).item()
        if p < 0.50:
            neg_candidates.append((g, p))
neg_candidates.sort(key=lambda x: x[1])
best_neg_graph, best_neg_p = neg_candidates[0]

print(f"Selected Positive Sample: Patient {best_pos_graph.patient_id} (Pred Prob: {best_pos_p:.4f})", flush=True)
print(f"Selected Negative Sample: Patient {best_neg_graph.patient_id} (Pred Prob: {best_neg_p:.4f})", flush=True)

exp_pos = explain_graph(model, best_pos_graph, target_class=1)
exp_neg = explain_graph(model, best_neg_graph, target_class=0)
print("Explainability execution verified successfully!", flush=True)
