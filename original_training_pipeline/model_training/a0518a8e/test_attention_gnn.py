import os
import sys
import copy
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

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

# 6. Graph construction (11 node features + 2-dim edge_attr)
NUM_VITALS = len(VITAL_SIGNS)
NUM_NODES = LOOKBACK_HOURS * NUM_VITALS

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
    # One-hot edge_attr of shape [num_edges, 2]
    edge_attr = F.one_hot(edge_type, num_classes=2).float()
    return edge_index, edge_type, edge_attr

STATIC_EDGE_INDEX, STATIC_EDGE_TYPE, STATIC_EDGE_ATTR = build_graph_topology()

def build_attention_graph(sample):
    vitals_norm = sample['vitals_normalized']
    missing_mask = sample['missing_mask']
    deltas = sample['vitals_delta']
    
    node_features = []
    for t in range(LOOKBACK_HOURS):
        time_norm = t / (LOOKBACK_HOURS - 1.0)
        for v in range(NUM_VITALS):
            val = vitals_norm[t, v]
            mask = missing_mask[t, v]
            delta = deltas[t, v]
            one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
            one_hot[v] = 1.0
            
            feat = np.concatenate([[val], [mask], [time_norm], [delta], one_hot]).astype(np.float32)
            node_features.append(feat)
            
    x = torch.tensor(np.array(node_features), dtype=torch.float32)
    y = torch.tensor([sample['label']], dtype=torch.long)
    
    return Data(
        x=x,
        edge_index=STATIC_EDGE_INDEX.clone(),
        edge_type=STATIC_EDGE_TYPE.clone(),
        edge_attr=STATIC_EDGE_ATTR.clone(),
        y=y,
        patient_id=int(sample['patient_id']),
        prediction_hour=float(sample['prediction_hour']),
        onset_hour=float(sample['onset_hour']) if not np.isnan(sample['onset_hour']) else -1.0,
        split=sample.get('split', 'train')
    )

print("Building attention graph datasets...", flush=True)
train_graphs = [build_attention_graph(s) for s in processed_samples if s['split'] == 'train']
val_graphs = [build_attention_graph(s) for s in processed_samples if s['split'] == 'val']
test_graphs = [build_attention_graph(s) for s in processed_samples if s['split'] == 'test']

train_pos = sum(1 for g in train_graphs if g.y.item() == 1)
train_neg = sum(1 for g in train_graphs if g.y.item() == 0)
pos_weight_value = train_neg / train_pos
pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)

print(f"Train: {len(train_graphs):,} | Pos Weight: {pos_weight_value:.2f}", flush=True)

# 7. Model Architecture: Attention-Enhanced X-VitalGNN
class AttentionXVitalGNN(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, heads=4, edge_dim=2, dropout=0.30):
        super(AttentionXVitalGNN, self).__init__()
        # Layer 1: GATv2 Multi-Head Attention (4 heads x 16 = 64 dims)
        self.conv1 = GATv2Conv(in_channels, hidden_dim // heads, heads=heads, edge_dim=edge_dim, concat=True)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        
        # Layer 2: Relation-Aware GATv2 Multi-Head Attention (4 heads x 16 = 64 dims)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, concat=True)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        
        # Classifier MLP: 128 (Mean Pool + Max Pool) -> 64 -> 1
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_attr, batch):
        # Layer 1: Edge-aware Multi-Head Graph Attention
        h = self.conv1(x, edge_index, edge_attr=edge_attr)
        h = self.relu1(h)
        h = self.drop1(h)
        
        # Layer 2: Edge-aware Multi-Head Graph Attention
        h = self.conv2(h, edge_index, edge_attr=edge_attr)
        h = self.relu2(h)
        h = self.drop2(h)
        
        # Dual Pooling
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_p, max_p], dim=1) # [batch_size, 128]
        
        # Classifier
        out = self.fc1(graph_embedding)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logits = self.fc2(out).squeeze(-1)
        
        return logits, graph_embedding

# Fast training setup
train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

def evaluate_loader(model, loader, threshold=0.50):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch.y.cpu().numpy())
            
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = (all_probs >= threshold).astype(int)
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    try:
        auroc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auroc = 0.50
        
    try:
        auprc = average_precision_score(all_labels, all_probs)
    except ValueError:
        auprc = 0.0
        
    return {
        'acc': acc, 'prec': prec, 'rec': rec,
        'spec': spec, 'f1': f1, 'auroc': auroc, 'auprc': auprc,
        'probs': all_probs, 'labels': all_labels, 'preds': all_preds,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

print("\n--- TRAINING ATTENTION-ENHANCED X-VITALGNN ---", flush=True)
model_att = AttentionXVitalGNN(in_channels=11, hidden_dim=64, heads=4, edge_dim=2, dropout=0.30).to(device)
optimizer = optim.AdamW(model_att.parameters(), lr=0.001, weight_decay=1e-4)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

best_val_auroc = 0.0
best_epoch = 0
best_state = None
patience = 8
epochs_no_imp = 0

t_start = time.time()
for epoch in range(1, 25):
    model_att.train()
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, _ = model_att(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = criterion(logits, batch.y.float())
        loss.backward()
        optimizer.step()
        
    val_res = evaluate_loader(model_att, val_loader, threshold=0.50)
    print(f"Epoch {epoch:02d} | Val AUROC: {val_res['auroc']:.4f}, Sens: {val_res['rec']:.4f}, Spec: {val_res['spec']:.4f}, F1: {val_res['f1']:.4f}", flush=True)
    
    if val_res['auroc'] > best_val_auroc:
        best_val_auroc = val_res['auroc']
        best_epoch = epoch
        best_state = copy.deepcopy(model_att.state_dict())
        epochs_no_imp = 0
    else:
        epochs_no_imp += 1
        
    if epochs_no_imp >= patience:
        print(f"Early stopping at epoch {epoch}. Best Val AUROC: {best_val_auroc:.4f} (Epoch {best_epoch})", flush=True)
        break

model_att.load_state_dict(best_state)
att_test_res = evaluate_loader(model_att, test_loader, threshold=0.50)
elapsed = time.time() - t_start

print("\n" + "=" * 65, flush=True)
print("ATTENTION-ENHANCED X-VITALGNN TEST RESULTS", flush=True)
print("=" * 65, flush=True)
print(f"Training Time:             {elapsed:.1f}s", flush=True)
print(f"Best Validation Epoch:     {best_epoch} (Val AUROC = {best_val_auroc:.4f})", flush=True)
print(f"Test Accuracy:             {att_test_res['acc'] * 100:.2f}%", flush=True)
print(f"Test Precision:            {att_test_res['prec']:.4f}", flush=True)
print(f"Test Sensitivity / Recall: {att_test_res['rec']:.4f} ({att_test_res['rec'] * 100:.2f}%)", flush=True)
print(f"Test Specificity:          {att_test_res['spec']:.4f} ({att_test_res['spec'] * 100:.2f}%)", flush=True)
print(f"Test F1-Score:             {att_test_res['f1']:.4f}", flush=True)
print(f"Test AUROC:                {att_test_res['auroc']:.4f}", flush=True)
print(f"Test AUPRC:                {att_test_res['auprc']:.4f}", flush=True)
print("=" * 65, flush=True)
print(f"Confusion Matrix (N = {len(test_graphs):,} test patients):", flush=True)
print(f"  True Negatives (TN):  {att_test_res['tn']:,} / {att_test_res['tn'] + att_test_res['fp']:,} ({att_test_res['tn']/(att_test_res['tn']+att_test_res['fp'])*100:.2f}%)", flush=True)
print(f"  False Positives (FP): {att_test_res['fp']:,} / {att_test_res['tn'] + att_test_res['fp']:,} ({att_test_res['fp']/(att_test_res['tn']+att_test_res['fp'])*100:.2f}%)", flush=True)
print(f"  False Negatives (FN): {att_test_res['fn']} / {att_test_res['fn'] + att_test_res['tp']:,} ({att_test_res['fn']/(att_test_res['fn']+att_test_res['tp'])*100:.2f}%)", flush=True)
print(f"  True Positives (TP):  {att_test_res['tp']} / {att_test_res['fn'] + att_test_res['tp']:,} ({att_test_res['tp']/(att_test_res['fn']+att_test_res['tp'])*100:.2f}%)", flush=True)
print("=" * 65, flush=True)
