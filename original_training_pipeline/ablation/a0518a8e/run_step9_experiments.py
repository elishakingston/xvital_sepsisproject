import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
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

# 1. Load Data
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

# Extract 6-hour windows (Lookback 6, Lead time 6)
LOOKBACK_HOURS = 6
PREDICTION_HORIZON = 6

raw_samples_6h = []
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
            raw_samples_6h.append(sample)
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
            raw_samples_6h.append(sample)

# Patient-stratified split
sample_pids = np.array(list(set(s['patient_id'] for s in raw_samples_6h)))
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

train_matrices = [s['vitals_raw'] for s in raw_samples_6h if s['patient_id'] in train_pid_set]
train_concat = np.concatenate(train_matrices, axis=0)

train_means = np.nanmean(train_concat, axis=0)
train_stds = np.nanstd(train_concat, axis=0)
train_medians = np.nanmedian(train_concat, axis=0)
train_stds = np.where(train_stds == 0, 1.0, train_stds)

NUM_VITALS = len(VITAL_SIGNS)
TIME_LABELS_6H = ["T-11h", "T-10h", "T-9h", "T-8h", "T-7h", "T-6h"]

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

STATIC_EDGE_INDEX_6H, STATIC_EDGE_TYPE_6H = build_topology(6)

def preprocess_and_build_graphs(samples, lookback, edge_index, edge_type, extra_features=False):
    processed_graphs = []
    for s in samples:
        raw = s['vitals_raw']  # (lookback, 7)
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
                    
        # Optional extra features (5 extra dimensions: abs_delta, mean, std, min, max)
        if extra_features:
            abs_deltas = np.abs(deltas)
            win_means = np.mean(normalized, axis=0, keepdims=True)  # (1, 7)
            win_stds = np.std(normalized, axis=0, keepdims=True)    # (1, 7)
            win_mins = np.min(normalized, axis=0, keepdims=True)    # (1, 7)
            win_maxs = np.max(normalized, axis=0, keepdims=True)    # (1, 7)
            
        node_features = []
        for t in range(lookback):
            time_norm = t / (lookback - 1.0)
            for v in range(NUM_VITALS):
                val = normalized[t, v]
                m = mask[t, v]
                d = deltas[t, v]
                one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
                one_hot[v] = 1.0
                
                if extra_features:
                    feat = np.concatenate([
                        [val], [m], [time_norm], [d], [abs_deltas[t, v]],
                        [win_means[0, v]], [win_stds[0, v]], [win_mins[0, v]], [win_maxs[0, v]],
                        one_hot
                    ]).astype(np.float32)
                else:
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

print("Preprocessing 6h standard graphs...", flush=True)
graphs_6h_std = preprocess_and_build_graphs(raw_samples_6h, 6, STATIC_EDGE_INDEX_6H, STATIC_EDGE_TYPE_6H, extra_features=False)
train_graphs = [g for g in graphs_6h_std if g.split == 'train']
val_graphs = [g for g in graphs_6h_std if g.split == 'val']
test_graphs = [g for g in graphs_6h_std if g.split == 'test']

train_pos = sum(1 for g in train_graphs if g.y.item() == 1)
train_neg = sum(1 for g in train_graphs if g.y.item() == 0)
pos_weight_val = train_neg / train_pos
pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)

print(f"Data ready. Train: {len(train_graphs):,}, Val: {len(val_graphs):,}, Test: {len(test_graphs):,}", flush=True)

# 2. Focal Loss implementation
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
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

# 3. Model Architecture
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

def evaluate_model(model, loader, threshold=0.50):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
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
    auroc = roc_auc_score(all_labels, all_probs)
    auprc = average_precision_score(all_labels, all_probs)
    
    return {
        'acc': acc, 'prec': prec, 'rec': rec, 'spec': spec, 'f1': f1,
        'auroc': auroc, 'auprc': auprc, 'probs': all_probs, 'labels': all_labels,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

def train_and_eval(model, train_ldr, val_ldr, criterion, lr=0.001, weight_decay=1e-4, max_epochs=40, patience=12):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_auprc = 0.0
    best_val_auroc = 0.0
    best_epoch = 0
    best_state = None
    best_val_res = None
    epochs_no_imp = 0
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_ldr:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            optimizer.step()
            
        val_res = evaluate_model(model, val_ldr, threshold=0.50)
        # Monitor validation AUROC / AUPRC
        if val_res['auroc'] > best_val_auroc:
            best_val_auroc = val_res['auroc']
            best_val_auprc = val_res['auprc']
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_res = val_res
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            
        if epochs_no_imp >= patience:
            break
            
    model.load_state_dict(best_state)
    return model, best_val_res, best_epoch

train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

print("\n--- EXPERIMENT 1: LOSS FUNCTIONS ---", flush=True)
# A. Weighted BCE
print("Testing Weighted BCE...", flush=True)
m_bce = GenericXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
crit_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
m_bce, res_bce, ep_bce = train_and_eval(m_bce, train_loader, val_loader, crit_bce, lr=0.001)
print(f"BCE: Val AUROC: {res_bce['auroc']:.4f}, Val AUPRC: {res_bce['auprc']:.4f}, Sens: {res_bce['rec']*100:.2f}%, Spec: {res_bce['spec']*100:.2f}%, F1: {res_bce['f1']:.4f}", flush=True)

# B1. Focal Loss gamma=1
print("Testing Focal Loss gamma=1...", flush=True)
m_foc1 = GenericXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
crit_foc1 = FocalLoss(alpha=0.90, gamma=1.0)
m_foc1, res_foc1, ep_foc1 = train_and_eval(m_foc1, train_loader, val_loader, crit_foc1, lr=0.001)
print(f"Focal gamma=1: Val AUROC: {res_foc1['auroc']:.4f}, Val AUPRC: {res_foc1['auprc']:.4f}, Sens: {res_foc1['rec']*100:.2f}%, Spec: {res_foc1['spec']*100:.2f}%, F1: {res_foc1['f1']:.4f}", flush=True)

# B2. Focal Loss gamma=2
print("Testing Focal Loss gamma=2...", flush=True)
m_foc2 = GenericXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
crit_foc2 = FocalLoss(alpha=0.90, gamma=2.0)
m_foc2, res_foc2, ep_foc2 = train_and_eval(m_foc2, train_loader, val_loader, crit_foc2, lr=0.001)
print(f"Focal gamma=2: Val AUROC: {res_foc2['auroc']:.4f}, Val AUPRC: {res_foc2['auprc']:.4f}, Sens: {res_foc2['rec']*100:.2f}%, Spec: {res_foc2['spec']*100:.2f}%, F1: {res_foc2['f1']:.4f}", flush=True)

# C. Class-balanced Focal loss (alpha = pos_weight / (1 + pos_weight))
alpha_cb = pos_weight_val / (1.0 + pos_weight_val)
print(f"Testing Class-balanced Focal Loss (alpha={alpha_cb:.4f}, gamma=1.5)...", flush=True)
m_cbf = GenericXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
crit_cbf = FocalLoss(alpha=alpha_cb, gamma=1.5)
m_cbf, res_cbf, ep_cbf = train_and_eval(m_cbf, train_loader, val_loader, crit_cbf, lr=0.001)
print(f"CB-Focal: Val AUROC: {res_cbf['auroc']:.4f}, Val AUPRC: {res_cbf['auprc']:.4f}, Sens: {res_cbf['rec']*100:.2f}%, Spec: {res_cbf['spec']*100:.2f}%, F1: {res_cbf['f1']:.4f}", flush=True)

# Select best loss
losses = [('Weighted BCE', m_bce, crit_bce, res_bce),
          ('Focal (gamma=1)', m_foc1, crit_foc1, res_foc1),
          ('Focal (gamma=2)', m_foc2, crit_foc2, res_foc2),
          ('CB-Focal', m_cbf, crit_cbf, res_cbf)]
best_loss_name, best_loss_model, best_crit, best_loss_res = max(losses, key=lambda x: (x[3]['auprc'], x[3]['auroc']))
print(f"Best Loss: {best_loss_name} (Val AUPRC: {best_loss_res['auprc']:.4f}, Val AUROC: {best_loss_res['auroc']:.4f})", flush=True)

# --- EXPERIMENT 2: THRESHOLD OPTIMIZATION ---
print("\n--- EXPERIMENT 2: THRESHOLD OPTIMIZATION ---", flush=True)
val_probs = best_loss_res['probs']
val_labels = best_loss_res['labels']

threshold_records = []
for th in np.arange(0.05, 0.96, 0.05):
    preds = (val_probs >= th).astype(int)
    rec = recall_score(val_labels, preds, zero_division=0)
    prec = precision_score(val_labels, preds, zero_division=0)
    f1 = f1_score(val_labels, preds, zero_division=0)
    cm = confusion_matrix(val_labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = accuracy_score(val_labels, preds)
    threshold_records.append({
        'threshold': th, 'acc': acc, 'prec': prec, 'rec': rec, 'spec': spec, 'f1': f1,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    })

valid_th = [r for r in threshold_records if r['rec'] >= 0.70]
if len(valid_th) > 0:
    best_th_record = max(valid_th, key=lambda r: (r['f1'], r['spec']))
else:
    best_th_record = max(threshold_records, key=lambda r: (r['rec'], r['f1']))

best_threshold = best_th_record['threshold']
print(f"Optimal Validation Threshold: {best_threshold:.2f} -> Sens: {best_th_record['rec']*100:.2f}%, Spec: {best_th_record['spec']*100:.2f}%, F1: {best_th_record['f1']:.4f}, Acc: {best_th_record['acc']*100:.2f}%", flush=True)

# --- EXPERIMENT 3: HIDDEN DIMENSION ---
print("\n--- EXPERIMENT 3: HIDDEN DIMENSION ---", flush=True)
# Test hidden_dim = 128
m_h128 = GenericXVitalGNN(in_channels=11, hidden_dim=128, num_layers=2, dropout=0.30).to(device)
m_h128, res_h128, ep_h128 = train_and_eval(m_h128, train_loader, val_loader, best_crit, lr=0.001)
print(f"Hidden 64:  Val AUPRC: {best_loss_res['auprc']:.4f}, Val AUROC: {best_loss_res['auroc']:.4f}", flush=True)
print(f"Hidden 128: Val AUPRC: {res_h128['auprc']:.4f}, Val AUROC: {res_h128['auroc']:.4f}", flush=True)

best_hidden = 128 if res_h128['auprc'] > best_loss_res['auprc'] else 64
print(f"Selected Hidden Dim: {best_hidden}", flush=True)

# --- EXPERIMENT 4: RGCN DEPTH ---
print("\n--- EXPERIMENT 4: RGCN DEPTH ---", flush=True)
m_l3 = GenericXVitalGNN(in_channels=11, hidden_dim=best_hidden, num_layers=3, dropout=0.30).to(device)
m_l3, res_l3, ep_l3 = train_and_eval(m_l3, train_loader, val_loader, best_crit, lr=0.001)
print(f"Layers 2: Val AUPRC: {max(best_loss_res['auprc'], res_h128['auprc']):.4f}", flush=True)
print(f"Layers 3: Val AUPRC: {res_l3['auprc']:.4f}, Val AUROC: {res_l3['auroc']:.4f}", flush=True)

best_layers = 3 if res_l3['auprc'] > max(best_loss_res['auprc'], res_h128['auprc']) else 2
print(f"Selected RGCN Layers: {best_layers}", flush=True)

# --- EXPERIMENT 5: DROPOUT ---
print("\n--- EXPERIMENT 5: DROPOUT ---", flush=True)
drop_results = {}
for drop in [0.10, 0.30, 0.50]:
    m_drop = GenericXVitalGNN(in_channels=11, hidden_dim=best_hidden, num_layers=best_layers, dropout=drop).to(device)
    m_drop, res_drop, _ = train_and_eval(m_drop, train_loader, val_loader, best_crit, lr=0.001)
    drop_results[drop] = res_drop
    print(f"Dropout {drop:.2f}: Val AUPRC: {res_drop['auprc']:.4f}, Val AUROC: {res_drop['auroc']:.4f}", flush=True)

best_drop = max(drop_results.keys(), key=lambda d: (drop_results[d]['auprc'], drop_results[d]['auroc']))
print(f"Selected Dropout: {best_drop}", flush=True)

# --- EXPERIMENT 6: LEARNING RATE ---
print("\n--- EXPERIMENT 6: LEARNING RATE ---", flush=True)
lr_results = {}
for lrv in [0.0003, 0.0005, 0.001]:
    m_lr = GenericXVitalGNN(in_channels=11, hidden_dim=best_hidden, num_layers=best_layers, dropout=best_drop).to(device)
    m_lr, res_lr, _ = train_and_eval(m_lr, train_loader, val_loader, best_crit, lr=lrv)
    lr_results[lrv] = (m_lr, res_lr)
    print(f"LR {lrv}: Val AUPRC: {res_lr['auprc']:.4f}, Val AUROC: {res_lr['auroc']:.4f}", flush=True)

best_lr = max(lr_results.keys(), key=lambda l: (lr_results[l][1]['auprc'], lr_results[l][1]['auroc']))
best_model_exp6, best_res_exp6 = lr_results[best_lr]
print(f"Selected Learning Rate: {best_lr}", flush=True)

# --- EXPERIMENT 7: TEMPORAL FEATURES ---
print("\n--- EXPERIMENT 7: TEMPORAL FEATURES (11 vs 16 Features) ---", flush=True)
graphs_6h_ext = preprocess_and_build_graphs(raw_samples_6h, 6, STATIC_EDGE_INDEX_6H, STATIC_EDGE_TYPE_6H, extra_features=True)
train_ldr_ext = DataLoader([g for g in graphs_6h_ext if g.split == 'train'], batch_size=256, shuffle=True)
val_ldr_ext = DataLoader([g for g in graphs_6h_ext if g.split == 'val'], batch_size=512, shuffle=False)
test_ldr_ext = DataLoader([g for g in graphs_6h_ext if g.split == 'test'], batch_size=512, shuffle=False)

m_ext = GenericXVitalGNN(in_channels=16, hidden_dim=best_hidden, num_layers=best_layers, dropout=best_drop).to(device)
m_ext, res_ext, _ = train_and_eval(m_ext, train_ldr_ext, val_ldr_ext, best_crit, lr=best_lr)
print(f"Model A (11 Features): Val AUPRC: {best_res_exp6['auprc']:.4f}, Val AUROC: {best_res_exp6['auroc']:.4f}", flush=True)
print(f"Model B (16 Features): Val AUPRC: {res_ext['auprc']:.4f}, Val AUROC: {res_ext['auroc']:.4f}", flush=True)

use_extra_features = res_ext['auprc'] > best_res_exp6['auprc']
print(f"Selected Feature Set: {'16 Features (Window Stats)' if use_extra_features else '11 Features (Locked Standard)'}", flush=True)

# --- EXPERIMENT 8: LOOKBACK (6h vs 12h) ---
print("\n--- EXPERIMENT 8: LOOKBACK HORIZON (6h vs 12h) ---", flush=True)
LOOKBACK_12H = 12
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

STATIC_EDGE_INDEX_12H, STATIC_EDGE_TYPE_12H = build_topology(12)
in_ch = 16 if use_extra_features else 11
graphs_12h = preprocess_and_build_graphs(raw_samples_12h, 12, STATIC_EDGE_INDEX_12H, STATIC_EDGE_TYPE_12H, extra_features=use_extra_features)
train_ldr_12h = DataLoader([g for g in graphs_12h if g.split == 'train'], batch_size=256, shuffle=True)
val_ldr_12h = DataLoader([g for g in graphs_12h if g.split == 'val'], batch_size=512, shuffle=False)
test_ldr_12h = DataLoader([g for g in graphs_12h if g.split == 'test'], batch_size=512, shuffle=False)

m_12h = GenericXVitalGNN(in_channels=in_ch, hidden_dim=best_hidden, num_layers=best_layers, dropout=best_drop).to(device)
m_12h, res_12h, _ = train_and_eval(m_12h, train_ldr_12h, val_ldr_12h, best_crit, lr=best_lr)
print(f"6-Hour Lookback:  Val AUPRC: {max(best_res_exp6['auprc'], res_ext['auprc']):.4f}, Val AUROC: {max(best_res_exp6['auroc'], res_ext['auroc']):.4f}", flush=True)
print(f"12-Hour Lookback: Val AUPRC: {res_12h['auprc']:.4f}, Val AUROC: {res_12h['auroc']:.4f}", flush=True)

# Final selection
if res_12h['auprc'] > max(best_res_exp6['auprc'], res_ext['auprc']):
    best_lookback = 12
    final_model = m_12h
    final_test_loader = test_ldr_12h
    final_val_loader = val_ldr_12h
else:
    best_lookback = 6
    if use_extra_features:
        final_model = m_ext
        final_test_loader = test_ldr_ext
        final_val_loader = val_ldr_ext
    else:
        final_model = best_model_exp6
        final_test_loader = test_loader
        final_val_loader = val_loader

# Re-calibrate threshold on best final model using validation set
val_final_res = evaluate_model(final_model, final_val_loader, threshold=0.50)
th_recs = []
for th in np.arange(0.05, 0.96, 0.05):
    preds = (val_final_res['probs'] >= th).astype(int)
    rec = recall_score(val_final_res['labels'], preds, zero_division=0)
    prec = precision_score(val_final_res['labels'], preds, zero_division=0)
    f1 = f1_score(val_final_res['labels'], preds, zero_division=0)
    cm = confusion_matrix(val_final_res['labels'], preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = accuracy_score(val_final_res['labels'], preds)
    th_recs.append({
        'threshold': th, 'acc': acc, 'prec': prec, 'rec': rec, 'spec': spec, 'f1': f1,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    })

valid_final_th = [r for r in th_recs if r['rec'] >= 0.70]
if len(valid_final_th) > 0:
    final_opt_th = max(valid_final_th, key=lambda r: (r['f1'], r['spec']))['threshold']
else:
    final_opt_th = 0.50

print(f"\nFinal Selected Lookback: {best_lookback}h | Final Validation Threshold: {final_opt_th:.2f}", flush=True)

# Final Test Evaluation (Evaluated Exactly ONCE)
print("\n--- FINAL TEST EVALUATION ---", flush=True)
test_final_res = evaluate_model(final_model, final_test_loader, threshold=final_opt_th)
print(f"Test Accuracy:    {test_final_res['acc']*100:.2f}%", flush=True)
print(f"Test Sensitivity: {test_final_res['rec']*100:.2f}%", flush=True)
print(f"Test Specificity: {test_final_res['spec']*100:.2f}%", flush=True)
print(f"Test Precision:   {test_final_res['prec']*100:.2f}%", flush=True)
print(f"Test F1:          {test_final_res['f1']:.4f}", flush=True)
print(f"Test AUROC:       {test_final_res['auroc']:.4f}", flush=True)
print(f"Test AUPRC:       {test_final_res['auprc']:.4f}", flush=True)
print(f"Confusion Matrix: TP={test_final_res['tp']}, TN={test_final_res['tn']}, FP={test_final_res['fp']}, FN={test_final_res['fn']}", flush=True)
