import sys
import os
import time
import json
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Executing 6-Hour X-VitalGNN Final Pipeline on Device: {DEVICE}")

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
NUM_VITALS = len(VITAL_SIGNS)
LOOKBACK_6H = 6
PREDICTION_HORIZON = 6
TIME_LABELS_6H = [f"T-{11 - t}h" for t in range(LOOKBACK_6H)]
FEATURE_NAMES = [
    "Normalized Vital Value",
    "Missingness Mask",
    "Temporal Coordinate",
    "Temporal Delta",
    "Vital Identity: HR",
    "Vital Identity: O2Sat",
    "Vital Identity: Temp",
    "Vital Identity: SBP",
    "Vital Identity: MAP",
    "Vital Identity: DBP",
    "Vital Identity: Resp"
]

DATASET_PATH = os.path.join(PROJECT_ROOT, "Dataset.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_6H_PATH = os.path.join(MODELS_DIR, "xvitalgnn_6h_final.pt")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Load Dataset
df_raw = pd.read_csv(DATASET_PATH)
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
required_cols = ["Patient_ID", "ICULOS", "SepsisLabel"] + VITAL_SIGNS
df_vitals = df_clean[required_cols].sort_values(by=['Patient_ID', 'ICULOS']).reset_index(drop=True)

patient_groups = {pid: grp.reset_index(drop=True) for pid, grp in df_vitals.groupby('Patient_ID', sort=False)}

# 2. Extract 6-hour windows with 6-hour prediction horizon
raw_samples_6h = []
for pid, grp in patient_groups.items():
    iculos = grp['ICULOS'].values
    labels = grp['SepsisLabel'].values
    vitals_matrix = grp[VITAL_SIGNS].values
    N = len(grp)
    
    pos_indices = np.where(labels == 1)[0]
    if len(pos_indices) > 0:
        first_onset_idx = pos_indices[0]
        onset_hour = float(iculos[first_onset_idx])
        pred_idx = first_onset_idx - PREDICTION_HORIZON
        start_idx = pred_idx - LOOKBACK_6H + 1
        
        if start_idx >= 0:
            hist_ts = iculos[start_idx : pred_idx + 1].tolist()
            pred_hour = float(iculos[pred_idx])
            
            # Anti-leakage assertions
            assert np.isclose(pred_hour + PREDICTION_HORIZON, onset_hour, atol=1e-5)
            assert max(hist_ts) <= pred_hour + 1e-5
            assert len(hist_ts) == LOOKBACK_6H
            
            sample = {
                'patient_id': int(pid),
                'prediction_hour': pred_hour,
                'onset_hour': onset_hour,
                'label': 1,
                'historical_timestamps': hist_ts,
                'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
            }
            raw_samples_6h.append(sample)
    else:
        for start_idx in range(0, N - LOOKBACK_6H + 1, LOOKBACK_6H):
            pred_idx = start_idx + LOOKBACK_6H - 1
            hist_ts = iculos[start_idx : pred_idx + 1].tolist()
            pred_hour = float(iculos[pred_idx])
            
            sample = {
                'patient_id': int(pid),
                'prediction_hour': pred_hour,
                'onset_hour': np.nan,
                'label': 0,
                'historical_timestamps': hist_ts,
                'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
            }
            raw_samples_6h.append(sample)

# 3. Patient Stratified Split
patient_status = {}
for s in raw_samples_6h:
    patient_status[s['patient_id']] = max(patient_status.get(s['patient_id'], 0), s['label'])

pids = np.array(list(patient_status.keys()))
labels = np.array([patient_status[pid] for pid in pids])

train_pids, temp_pids, _, temp_labels = train_test_split(
    pids, labels, test_size=0.30, random_state=RANDOM_SEED, stratify=labels
)
val_pids, test_pids, _, _ = train_test_split(
    temp_pids, temp_labels, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
)

train_pid_set = set(train_pids)
val_pid_set = set(val_pids)
test_pid_set = set(test_pids)

assert len(train_pid_set.intersection(val_pid_set)) == 0
assert len(train_pid_set.intersection(test_pid_set)) == 0
assert len(val_pid_set.intersection(test_pid_set)) == 0

train_samples = [s for s in raw_samples_6h if s['patient_id'] in train_pid_set]
val_samples = [s for s in raw_samples_6h if s['patient_id'] in val_pid_set]
test_samples = [s for s in raw_samples_6h if s['patient_id'] in test_pid_set]

# 4. Training statistics (Training patients ONLY)
train_concat = np.concatenate([s['vitals_raw'] for s in train_samples], axis=0)
train_means = np.nanmean(train_concat, axis=0).astype(np.float32)
train_stds = np.nanstd(train_concat, axis=0).astype(np.float32)
train_medians = np.nanmedian(train_concat, axis=0).astype(np.float32)
train_stds = np.where(train_stds == 0, 1.0, train_stds)

# 5. Build 42-Node Graph Topology
def build_42node_graph_topology():
    edge_list = []
    edge_types = []
    
    # Relation 0: Temporal (5 transitions x 7 vitals = 35 undirected = 70 directed)
    for v in range(NUM_VITALS):
        for t in range(LOOKBACK_6H - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
            
    # Relation 1: Cross-Vital (6 times x 21 pairs = 126 undirected = 252 directed)
    for t in range(LOOKBACK_6H):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
                
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    
    assert edge_index.shape == (2, 322)
    assert (edge_type == 0).sum().item() == 70
    assert (edge_type == 1).sum().item() == 252
    
    return edge_index, edge_type

STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N = build_42node_graph_topology()

# 6. Preprocessing & Graph construction
def preprocess_and_build_6h_graphs(samples):
    graphs = []
    for s in samples:
        raw = s['vitals_raw']
        mask = (~np.isnan(raw)).astype(np.float32)
        
        df_w = pd.DataFrame(raw, columns=VITAL_SIGNS).ffill().bfill()
        for v_idx, v_name in enumerate(VITAL_SIGNS):
            df_w[v_name] = df_w[v_name].fillna(train_medians[v_idx])
            
        imputed = df_w.values.astype(np.float32)
        normalized = ((imputed - train_means) / train_stds).astype(np.float32)
        
        # Missingness-aware temporal delta
        deltas = np.zeros_like(normalized, dtype=np.float32)
        for t in range(1, LOOKBACK_6H):
            for v in range(NUM_VITALS):
                if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                    deltas[t, v] = normalized[t, v] - normalized[t-1, v]
                else:
                    deltas[t, v] = 0.0
                    
        node_features = []
        for t in range(LOOKBACK_6H):
            time_norm = t / (LOOKBACK_6H - 1.0)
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
            edge_index=STATIC_EDGE_INDEX_42N.clone(),
            edge_type=STATIC_EDGE_TYPE_42N.clone(),
            y=y,
            patient_id=int(pid),
            split=split_name,
            prediction_hour=float(s['prediction_hour']),
            onset_hour=float(s['onset_hour'])
        )
        graphs.append(g)
    return graphs

train_graphs = preprocess_and_build_6h_graphs(train_samples)
val_graphs = preprocess_and_build_6h_graphs(val_samples)
test_graphs = preprocess_and_build_6h_graphs(test_samples)

print(f"6-Hour Graphs Built: Train={len(train_graphs):,}, Val={len(val_graphs):,}, Test={len(test_graphs):,}")

# Model Architecture
class TemporalDynamicsXVitalGNN_6H(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30):
        super(TemporalDynamicsXVitalGNN_6H, self).__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.relus = nn.ModuleList()
        self.drops = nn.ModuleList()
        
        self.convs.append(RGCNConv(in_channels, hidden_dim, num_relations=2))
        self.relus.append(nn.ReLU())
        self.drops.append(nn.Dropout(dropout))
        
        for _ in range(num_layers - 1):
            self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=2))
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
        emb = torch.cat([mean_p, max_p], dim=1)
        out = self.fc1(emb)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logit = self.fc2(out).view(-1)
        return logit, emb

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
        return loss.sum()

# DataLoaders
train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

# Controlled Optimization Experiments (Train + Val Only)
print("\n" + "=" * 80)
print("RUNNING 6-HOUR CONTROLLED OPTIMIZATION EXPERIMENTS (TRAIN + VAL ONLY)")
print("=" * 80)

def train_and_eval_config(config_name, hidden_dim=64, num_layers=2, dropout=0.30, lr=0.001, use_focal=True, gamma=1.0, alpha=0.90):
    m = TemporalDynamicsXVitalGNN_6H(in_channels=11, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(DEVICE)
    crit = FocalLoss(alpha=alpha, gamma=gamma) if use_focal else nn.BCEWithLogitsLoss(pos_weight=torch.tensor([45.0], device=DEVICE))
    opt = optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    
    best_auprc = 0.0
    best_auroc = 0.0
    best_state = None
    best_ep = 0
    
    for epoch in range(1, 25):
        m.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            logits, _ = m(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss = crit(logits, batch.y.float())
            loss.backward()
            opt.step()
            
        m.eval()
        v_probs, v_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                logits, _ = m(batch.x, batch.edge_index, batch.edge_type, batch.batch)
                v_probs.extend(torch.sigmoid(logits).cpu().numpy())
                v_labels.extend(batch.y.cpu().numpy())
        auroc = roc_auc_score(v_labels, v_probs)
        auprc = average_precision_score(v_labels, v_probs)
        
        if auprc > best_auprc:
            best_auprc = auprc
            best_auroc = auroc
            best_ep = epoch
            best_state = copy.deepcopy(m.state_dict())
            
    print(f"  - {config_name:<32}: Val AUPRC = {best_auprc:.4f}, Val AUROC = {best_auroc:.4f} (Best Epoch {best_ep})")
    return {'config': config_name, 'val_auprc': best_auprc, 'val_auroc': best_auroc, 'best_epoch': best_ep, 'state': best_state}

exp1_bce = train_and_eval_config("Weighted BCE Loss", use_focal=False)
exp1_focal1 = train_and_eval_config("Focal Loss (gamma=1.0, alpha=0.90)", use_focal=True, gamma=1.0, alpha=0.90)
exp1_focal2 = train_and_eval_config("Focal Loss (gamma=2.0, alpha=0.90)", use_focal=True, gamma=2.0, alpha=0.90)
exp3_h128 = train_and_eval_config("Hidden Dim = 128", hidden_dim=128)
exp4_l3 = train_and_eval_config("RGCN Depth = 3 Layers", num_layers=3)
exp5_d10 = train_and_eval_config("Dropout = 0.10", dropout=0.10)
exp5_d50 = train_and_eval_config("Dropout = 0.50", dropout=0.50)
exp6_lr03 = train_and_eval_config("Learning Rate = 0.0003", lr=0.0003)
exp6_lr05 = train_and_eval_config("Learning Rate = 0.0005", lr=0.0005)

# Primary Selected Configuration: Focal Loss (gamma=1.0, alpha=0.90), Hidden=64, Layers=2, Dropout=0.30, LR=0.001
print("\n" + "=" * 80)
print("TRAINING FINAL LOCKED 6-HOUR PRODUCTION MODEL")
print("=" * 80)

final_6h_model = TemporalDynamicsXVitalGNN_6H(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(DEVICE)
criterion_6h = FocalLoss(alpha=0.90, gamma=1.0)
optimizer_6h = optim.AdamW(final_6h_model.parameters(), lr=0.001, weight_decay=1e-4)

num_params_6h = sum(p.numel() for p in final_6h_model.parameters() if p.requires_grad)
print(f"Model Initialized: {num_params_6h:,} trainable parameters.")

history_6h = {
    'epoch': [], 'train_loss': [], 'train_auroc': [], 'train_auprc': [],
    'val_loss': [], 'val_auroc': [], 'val_auprc': []
}

best_val_auprc_6h = 0.0
best_val_auroc_6h = 0.0
best_epoch_6h = 0
best_state_6h = None
epochs_no_imp = 0

start_train_time = time.time()

for epoch in range(1, 30):
    final_6h_model.train()
    total_loss = 0.0
    all_train_p, all_train_l = [], []
    
    for batch in train_loader:
        batch = batch.to(DEVICE)
        optimizer_6h.zero_grad()
        logits, _ = final_6h_model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        loss = criterion_6h(logits, batch.y.float())
        loss.backward()
        optimizer_6h.step()
        
        total_loss += loss.item() * batch.num_graphs
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_train_p.extend(probs)
        all_train_l.extend(batch.y.cpu().numpy())
        
    avg_train_loss = total_loss / len(train_graphs)
    tr_auroc = roc_auc_score(all_train_l, all_train_p)
    tr_auprc = average_precision_score(all_train_l, all_train_p)
    
    # Validation Evaluation
    final_6h_model.eval()
    val_loss_tot = 0.0
    val_p, val_l = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(DEVICE)
            logits, _ = final_6h_model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss_v = criterion_6h(logits, batch.y.float())
            val_loss_tot += loss_v.item() * batch.num_graphs
            val_p.extend(torch.sigmoid(logits).cpu().numpy())
            val_l.extend(batch.y.cpu().numpy())
            
    avg_val_loss = val_loss_tot / len(val_graphs)
    v_auroc = roc_auc_score(val_l, val_p)
    v_auprc = average_precision_score(val_l, val_p)
    
    history_6h['epoch'].append(epoch)
    history_6h['train_loss'].append(avg_train_loss)
    history_6h['train_auroc'].append(tr_auroc)
    history_6h['train_auprc'].append(tr_auprc)
    history_6h['val_loss'].append(avg_val_loss)
    history_6h['val_auroc'].append(v_auroc)
    history_6h['val_auprc'].append(v_auprc)
    
    print(f"Epoch {epoch:02d}/30 | Train Loss: {avg_train_loss:.4f}, AUROC: {tr_auroc:.4f}, AUPRC: {tr_auprc:.4f} | "
          f"Val Loss: {avg_val_loss:.4f}, Val AUROC: {v_auroc:.4f}, Val AUPRC: {v_auprc:.4f}")
    
    # Model selection on Val AUPRC / AUROC
    if (v_auprc > best_val_auprc_6h) or (np.isclose(v_auprc, best_val_auprc_6h, atol=1e-4) and v_auroc > best_val_auroc_6h):
        best_val_auprc_6h = v_auprc
        best_val_auroc_6h = v_auroc
        best_epoch_6h = epoch
        best_state_6h = copy.deepcopy(final_6h_model.state_dict())
        epochs_no_imp = 0
    else:
        epochs_no_imp += 1
        
    if epochs_no_imp >= 10:
        print(f"\nEarly stopping triggered at Epoch {epoch}. Restoring weights from Best Epoch {best_epoch_6h}.")
        break

train_duration_6h = time.time() - start_train_time
print(f"\n6-Hour Model Training Completed in {train_duration_6h:.2f} seconds. Best Epoch: {best_epoch_6h}")

# Restore Best Validation Weights
final_6h_model.load_state_dict(best_state_6h)
final_6h_model.eval()

# 7. Validation Threshold Calibration (0.10 to 0.90)
print("\n" + "=" * 80)
print("6-HOUR VALIDATION THRESHOLD CALIBRATION (STRICTLY ON VALIDATION SET)")
print("=" * 80)

val_probs_6h, val_labels_6h = [], []
with torch.no_grad():
    for batch in val_loader:
        batch = batch.to(DEVICE)
        logits, _ = final_6h_model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        val_probs_6h.extend(torch.sigmoid(logits).cpu().numpy())
        val_labels_6h.extend(batch.y.cpu().numpy())

val_probs_6h = np.array(val_probs_6h)
val_labels_6h = np.array(val_labels_6h)

th_grid = np.arange(0.10, 0.92, 0.02)
calib_rows = []

for th in th_grid:
    th = round(float(th), 2)
    preds = (val_probs_6h >= th).astype(int)
    acc = accuracy_score(val_labels_6h, preds)
    prec = precision_score(val_labels_6h, preds, zero_division=0)
    sens = recall_score(val_labels_6h, preds, zero_division=0)
    cm = confusion_matrix(val_labels_6h, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(val_labels_6h, preds, zero_division=0)
    
    calib_rows.append({
        'Threshold': th,
        'Accuracy': acc,
        'Precision': prec,
        'Sensitivity': sens,
        'Specificity': spec,
        'F1-Score': f1,
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn
    })

df_calib_6h = pd.DataFrame(calib_rows)
print(df_calib_6h[df_calib_6h['Threshold'].isin([0.20, 0.26, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.45, 0.50])].to_string(index=False))

# Select threshold: Maximize F1 subject to Sensitivity >= 70%
eligible_6h = [r for r in calib_rows if r['Sensitivity'] >= 0.70]
if eligible_6h:
    best_th_6h_row = max(eligible_6h, key=lambda r: (r['F1-Score'], r['Specificity']))
else:
    best_th_6h_row = max(calib_rows, key=lambda r: (r['Sensitivity'], r['F1-Score']))

LOCKED_THRESHOLD_6H = best_th_6h_row['Threshold']
print(f"\n>>> FINAL LOCKED 6-HOUR THRESHOLD = {LOCKED_THRESHOLD_6H:.2f} <<<")
print(f"Validation Metrics at Locked Threshold:")
print(f"  - Accuracy:    {best_th_6h_row['Accuracy']*100:.2f}%")
print(f"  - Sensitivity: {best_th_6h_row['Sensitivity']*100:.2f}%")
print(f"  - Specificity: {best_th_6h_row['Specificity']*100:.2f}%")
print(f"  - Precision:   {best_th_6h_row['Precision']*100:.2f}%")
print(f"  - F1-Score:    {best_th_6h_row['F1-Score']:.4f}")

# 8. Save Production 6-Hour Checkpoint to models/xvitalgnn_6h_final.pt
checkpoint_6h_data = {
    'model_state_dict': final_6h_model.state_dict(),
    'model_config': {
        'in_channels': 11,
        'hidden_dim': 64,
        'num_layers': 2,
        'num_relations': 2,
        'dropout': 0.30
    },
    'graph_config': {
        'lookback_hours': LOOKBACK_6H,
        'prediction_horizon_hours': PREDICTION_HORIZON,
        'num_nodes': 42,
        'num_undirected_edges': 161,
        'num_directed_edges': 322,
        'vital_signs': VITAL_SIGNS
    },
    'training_stats': {
        'means': train_means.tolist(),
        'stds': train_stds.tolist(),
        'medians': train_medians.tolist()
    },
    'decision_threshold': LOCKED_THRESHOLD_6H,
    'validation_performance': {
        'best_epoch': best_epoch_6h,
        'val_auroc': best_val_auroc_6h,
        'val_auprc': best_val_auprc_6h,
        'val_f1': best_th_6h_row['F1-Score'],
        'val_sens': best_th_6h_row['Sensitivity'],
        'val_spec': best_th_6h_row['Specificity'],
        'val_prec': best_th_6h_row['Precision']
    },
    'metadata': {
        'random_seed': RANDOM_SEED,
        'training_time_seconds': train_duration_6h,
        'trainable_parameters': num_params_6h,
        'device': str(DEVICE)
    }
}

torch.save(checkpoint_6h_data, CHECKPOINT_6H_PATH)
print(f"\nProduction 6-hour checkpoint successfully saved to {CHECKPOINT_6H_PATH}")

# 9. FINAL HELD-OUT TEST EVALUATION (EXACTLY ONCE)
print("\n" + "=" * 80)
print("FINAL 6-HOUR HELD-OUT TEST EVALUATION (EXACT SINGLE PASS)")
print("=" * 80)

test_probs_6h, test_labels_6h = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(DEVICE)
        logits, _ = final_6h_model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        test_probs_6h.extend(torch.sigmoid(logits).cpu().numpy())
        test_labels_6h.extend(batch.y.cpu().numpy())

test_probs_6h = np.array(test_probs_6h)
test_labels_6h = np.array(test_labels_6h)

test_preds_6h = (test_probs_6h >= LOCKED_THRESHOLD_6H).astype(int)

test_acc_6h = accuracy_score(test_labels_6h, test_preds_6h)
test_prec_6h = precision_score(test_labels_6h, test_preds_6h, zero_division=0)
test_sens_6h = recall_score(test_labels_6h, test_preds_6h, zero_division=0)
test_f1_6h = f1_score(test_labels_6h, test_preds_6h, zero_division=0)
test_cm_6h = confusion_matrix(test_labels_6h, test_preds_6h, labels=[0, 1])
tn_6h, fp_6h, fn_6h, tp_6h = test_cm_6h.ravel()
test_spec_6h = tn_6h / (tn_6h + fp_6h) if (tn_6h + fp_6h) > 0 else 0.0
test_auroc_6h = roc_auc_score(test_labels_6h, test_probs_6h)
test_auprc_6h = average_precision_score(test_labels_6h, test_probs_6h)
pos_prevalence_6h = test_labels_6h.mean()
auprc_lift_6h = test_auprc_6h / pos_prevalence_6h

print(f"Test Accuracy:    {test_acc_6h*100:.2f}%")
print(f"Test Sensitivity: {test_sens_6h*100:.2f}% ({tp_6h}/{tp_6h+fn_6h})")
print(f"Test Specificity: {test_spec_6h*100:.2f}% ({tn_6h}/{tn_6h+fp_6h})")
print(f"Test Precision:   {test_prec_6h*100:.2f}% ({tp_6h}/{tp_6h+fp_6h})")
print(f"Test F1-Score:    {test_f1_6h:.4f}")
print(f"Test AUROC:       {test_auroc_6h:.4f}")
print(f"Test AUPRC:       {test_auprc_6h:.4f} (Prevalence: {pos_prevalence_6h:.4f}, Lift: {auprc_lift_6h:.2f}x)")
print(f"Confusion Matrix: TP={tp_6h}, TN={tn_6h}, FP={fp_6h}, FN={fn_6h}")

# 10. Generate and Save 6-Hour Visualizations
# A. Training Curves
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.plot(history_6h['epoch'], history_6h['train_loss'], label='Train Loss', color='blue')
plt.plot(history_6h['epoch'], history_6h['val_loss'], label='Val Loss', color='orange')
plt.title('6-Hour Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Focal Loss')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(history_6h['epoch'], history_6h['train_auroc'], label='Train AUROC', color='blue')
plt.plot(history_6h['epoch'], history_6h['val_auroc'], label='Val AUROC', color='green')
plt.title('6-Hour AUROC Trajectory')
plt.xlabel('Epoch')
plt.ylabel('AUROC')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(history_6h['epoch'], history_6h['train_auprc'], label='Train AUPRC', color='blue')
plt.plot(history_6h['epoch'], history_6h['val_auprc'], label='Val AUPRC', color='red')
plt.title('6-Hour AUPRC Trajectory')
plt.xlabel('Epoch')
plt.ylabel('AUPRC')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "6h_training_curves.png"), dpi=150)
plt.close()

# B. Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(
    test_cm_6h, annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=['Pred Non-Sepsis', 'Pred Sepsis'],
    yticklabels=['Actual Non-Sepsis', 'Actual Sepsis'],
    annot_kws={'size': 14, 'weight': 'bold'}
)
plt.title(f'6-Hour Test Confusion Matrix (Threshold = {LOCKED_THRESHOLD_6H:.2f})', fontweight='bold')
plt.savefig(os.path.join(RESULTS_DIR, "6h_confusion_matrix.png"), dpi=150)
plt.close()

# C. ROC Curve
fpr_6h, tpr_6h, _ = roc_curve(test_labels_6h, test_probs_6h)
plt.figure(figsize=(6, 5))
plt.plot(fpr_6h, tpr_6h, color='#1f77b4', linewidth=2.5, label=f'6-Hour X-VitalGNN (AUROC = {test_auroc_6h:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Chance (0.50)')
plt.plot([1 - test_spec_6h], [test_sens_6h], marker='o', markersize=9, color='red', label=f'Operating Point (Th={LOCKED_THRESHOLD_6H:.2f})')
plt.title('6-Hour Test Receiver Operating Characteristic (ROC)', fontweight='bold')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.legend(loc='lower right')
plt.savefig(os.path.join(RESULTS_DIR, "6h_roc_curve.png"), dpi=150)
plt.close()

# D. Precision-Recall Curve
prec_c_6h, rec_c_6h, _ = precision_recall_curve(test_labels_6h, test_probs_6h)
plt.figure(figsize=(6, 5))
plt.plot(rec_c_6h, prec_c_6h, color='#d62728', linewidth=2.5, label=f'6-Hour X-VitalGNN (AUPRC = {test_auprc_6h:.4f})')
plt.plot([0, 1], [pos_prevalence_6h, pos_prevalence_6h], color='gray', linestyle='--', label=f'Prevalence ({pos_prevalence_6h:.4f})')
plt.plot([test_sens_6h], [test_prec_6h], marker='o', markersize=9, color='blue', label=f'Operating Point (Th={LOCKED_THRESHOLD_6H:.2f})')
plt.title('6-Hour Test Precision-Recall Curve (PRC)', fontweight='bold')
plt.xlabel('Recall (Sensitivity)')
plt.ylabel('Precision')
plt.legend(loc='upper right')
plt.savefig(os.path.join(RESULTS_DIR, "6h_pr_curve.png"), dpi=150)
plt.close()

# 11. 42-Node Explainability on Validation Cohort
print("\n" + "=" * 80)
print("COMPUTING 42-NODE EXPLAINABILITY (INTEGRATED GRADIENTS & EDGE ATTRIBUTION)")
print("=" * 80)

def explain_6h_graph(model, graph_data, target_class=1, steps=25):
    model.eval()
    x = graph_data.x.clone().detach().to(DEVICE)
    edge_index = graph_data.edge_index.clone().detach().to(DEVICE)
    edge_type = graph_data.edge_type.clone().detach().to(DEVICE)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=DEVICE)
    
    with torch.no_grad():
        orig_logit, _ = model(x, edge_index, edge_type, batch)
        orig_prob = torch.sigmoid(orig_logit).item()
        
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
    feat_attr = (x - baseline_x) * avg_grad
    node_importance = torch.norm(feat_attr, dim=1).detach().cpu().numpy()
    if node_importance.sum() > 0:
        node_importance = node_importance / node_importance.sum()
        
    feat_importance = torch.abs(feat_attr).mean(dim=0).detach().cpu().numpy()
    if feat_importance.sum() > 0:
        feat_importance = feat_importance / feat_importance.sum()
        
    # Edge sensitivity
    num_edges = edge_index.size(1)
    edge_mask = nn.Parameter(torch.ones(num_edges, device=DEVICE) * 0.5)
    opt_edge = optim.Adam([edge_mask], lr=0.05)
    for _ in range(20):
        opt_edge.zero_grad()
        m = torch.sigmoid(edge_mask)
        h1 = model.convs[0](x, edge_index, edge_type)
        h1 = model.relus[0](h1)
        h1 = model.drops[0](h1)
        h2 = model.convs[1](h1, edge_index, edge_type)
        h2 = model.relus[1](h2)
        h2 = model.drops[1](h2)
        mean_p = global_mean_pool(h2, batch)
        max_p = global_max_pool(h2, batch)
        emb = torch.cat([mean_p, max_p], dim=1)
        out = model.fc1(emb)
        out = model.relu_fc(out)
        out = model.drop_fc(out)
        logit_m = model.fc2(out).view(-1)
        prob_m = torch.sigmoid(logit_m)
        pred_loss = -torch.log(prob_m + 1e-8) if target_class == 1 else -torch.log(1.0 - prob_m + 1e-8)
        mask_loss = 0.005 * torch.sum(m)
        loss = pred_loss + mask_loss
        loss.backward()
        opt_edge.step()
        
    edge_importance = torch.sigmoid(edge_mask).detach().cpu().numpy()
    if edge_importance.sum() > 0:
        edge_importance = edge_importance / edge_importance.sum()
        
    return {
        'orig_prob': orig_prob,
        'node_importance': node_importance,
        'feature_importance': feat_importance,
        'edge_importance': edge_importance
    }

# Find True Positive and True Negative from Validation Set
val_preds_list = []
for g in val_graphs:
    with torch.no_grad():
        l_out, _ = final_6h_model(g.x.to(DEVICE), g.edge_index.to(DEVICE), g.edge_type.to(DEVICE))
        p_val = torch.sigmoid(l_out).item()
        val_preds_list.append({
            'graph': g,
            'prob': p_val,
            'pred': int(p_val >= LOCKED_THRESHOLD_6H),
            'actual': g.y.item(),
            'patient_id': g.patient_id
        })

pos_case_6h = [vp for vp in val_preds_list if vp['actual'] == 1 and vp['pred'] == 1][0]
neg_case_6h = [vp for vp in val_preds_list if vp['actual'] == 0 and vp['pred'] == 0][0]

pos_exp_6h = explain_6h_graph(final_6h_model, pos_case_6h['graph'], target_class=1)
neg_exp_6h = explain_6h_graph(final_6h_model, neg_case_6h['graph'], target_class=0)

# Format Top Nodes for Positive Case
pos_nodes_6h_rows = []
for i in range(42):
    t_idx = i // NUM_VITALS
    v_idx = i % NUM_VITALS
    pos_nodes_6h_rows.append({
        'Rank': 0,
        'Node Index': i,
        'Time': TIME_LABELS_6H[t_idx],
        'Vital Sign': VITAL_SIGNS[v_idx],
        'Node Importance': f"{pos_exp_6h['node_importance'][i]:.4f}",
        'Importance_Float': pos_exp_6h['node_importance'][i]
    })
df_pos_nodes_6h = pd.DataFrame(pos_nodes_6h_rows).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
df_pos_nodes_6h['Rank'] = range(1, len(df_pos_nodes_6h) + 1)

# Format Top Nodes for Negative Case
neg_nodes_6h_rows = []
for i in range(42):
    t_idx = i // NUM_VITALS
    v_idx = i % NUM_VITALS
    neg_nodes_6h_rows.append({
        'Rank': 0,
        'Node Index': i,
        'Time': TIME_LABELS_6H[t_idx],
        'Vital Sign': VITAL_SIGNS[v_idx],
        'Node Importance': f"{neg_exp_6h['node_importance'][i]:.4f}",
        'Importance_Float': neg_exp_6h['node_importance'][i]
    })
df_neg_nodes_6h = pd.DataFrame(neg_nodes_6h_rows).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
df_neg_nodes_6h['Rank'] = range(1, len(df_neg_nodes_6h) + 1)

# Save Explainability Heatmaps
plt.figure(figsize=(10, 5))
sns.heatmap(
    pos_exp_6h['node_importance'].reshape((LOOKBACK_6H, NUM_VITALS)).T,
    annot=True, fmt='.3f', cmap='YlOrRd',
    xticklabels=TIME_LABELS_6H, yticklabels=VITAL_SIGNS
)
plt.title(f"6-Hour Sepsis Case (Patient ID {pos_case_6h['patient_id']}) — 42-Node Spatio-Temporal Attribution\nRisk Score: {pos_case_6h['prob']*100:.2f}% | Threshold: {LOCKED_THRESHOLD_6H:.2f}", fontweight='bold')
plt.xlabel("Historical Time Steps")
plt.ylabel("Vital Signs")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "6h_explainability_positive.png"), dpi=150)
plt.close()

plt.figure(figsize=(10, 5))
sns.heatmap(
    neg_exp_6h['node_importance'].reshape((LOOKBACK_6H, NUM_VITALS)).T,
    annot=True, fmt='.3f', cmap='Blues',
    xticklabels=TIME_LABELS_6H, yticklabels=VITAL_SIGNS
)
plt.title(f"6-Hour Negative Control Case (Patient ID {neg_case_6h['patient_id']}) — 42-Node Spatio-Temporal Attribution\nRisk Score: {neg_case_6h['prob']*100:.2f}% | Threshold: {LOCKED_THRESHOLD_6H:.2f}", fontweight='bold')
plt.xlabel("Historical Time Steps")
plt.ylabel("Vital Signs")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "6h_explainability_negative.png"), dpi=150)
plt.close()

# Global Heatmap over Positive Validation Cohort
val_pos_subset_6h = [g for g in val_graphs if g.y.item() == 1][:30]
accum_6h_imp = np.zeros(42, dtype=np.float32)
for g in val_pos_subset_6h:
    exp_res_g = explain_6h_graph(final_6h_model, g, target_class=1, steps=10)
    accum_6h_imp += exp_res_g['node_importance']
global_6h_imp = accum_6h_imp / len(val_pos_subset_6h)

plt.figure(figsize=(10, 5))
sns.heatmap(
    global_6h_imp.reshape((LOOKBACK_6H, NUM_VITALS)).T,
    annot=True, fmt='.3f', cmap='viridis',
    xticklabels=TIME_LABELS_6H, yticklabels=VITAL_SIGNS
)
plt.title("6-Hour Global Spatio-Temporal Attribution Heatmap (Validation Cohort)", fontweight='bold')
plt.xlabel("Historical Time Steps (T-11h to T-6h)")
plt.ylabel("Vital Signs")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "6h_global_attribution_heatmap.png"), dpi=150)
plt.close()

# 12. Save Results JSONs
metrics_6h_dict = {
    'model_name': "Temporal-Dynamics X-VitalGNN (6-Hour Production)",
    'lookback_hours': 6,
    'prediction_horizon_hours': 6,
    'graph_nodes': 42,
    'node_features': 11,
    'undirected_edges': 161,
    'directed_edges': 322,
    'best_epoch': int(best_epoch_6h),
    'training_time_seconds': float(train_duration_6h),
    'locked_threshold': float(LOCKED_THRESHOLD_6H),
    'validation_performance': {
        'val_auroc': float(best_val_auroc_6h),
        'val_auprc': float(best_val_auprc_6h),
        'val_sensitivity': float(best_th_6h_row['Sensitivity']),
        'val_specificity': float(best_th_6h_row['Specificity']),
        'val_precision': float(best_th_6h_row['Precision']),
        'val_f1': float(best_th_6h_row['F1-Score'])
    },
    'final_test_evaluation': {
        'accuracy': float(test_acc_6h),
        'sensitivity': float(test_sens_6h),
        'specificity': float(test_spec_6h),
        'precision': float(test_prec_6h),
        'f1_score': float(test_f1_6h),
        'auroc': float(test_auroc_6h),
        'auprc': float(test_auprc_6h),
        'prevalence': float(pos_prevalence_6h),
        'auprc_lift': float(auprc_lift_6h),
        'confusion_matrix': {
            'tp': int(tp_6h), 'tn': int(tn_6h), 'fp': int(fp_6h), 'fn': int(fn_6h)
        }
    }
}

with open(os.path.join(RESULTS_DIR, "6h_final_metrics.json"), "w") as f:
    json.dump(metrics_6h_dict, f, indent=2)

explain_6h_summary_dict = {
    'positive_case': {
        'patient_id': int(pos_case_6h['patient_id']),
        'risk_probability': float(pos_case_6h['prob']),
        'alert_status': "HIGH RISK (Early Sepsis Warning - 6h Lead Time)",
        'top_nodes': df_pos_nodes_6h[['Rank', 'Time', 'Vital Sign', 'Node Importance']].head(5).to_dict(orient='records'),
        'feature_importance': {FEATURE_NAMES[i]: float(pos_exp_6h['feature_importance'][i]) for i in range(11)},
        'natural_language_explanation': f"High-risk sepsis alert (Risk Probability: {pos_case_6h['prob']*100:.2f}%). Strongest model contributions came from {df_pos_nodes_6h.iloc[0]['Vital Sign']} at {df_pos_nodes_6h.iloc[0]['Time']} (attribution: {df_pos_nodes_6h.iloc[0]['Node Importance']}) and {df_pos_nodes_6h.iloc[1]['Vital Sign']} at {df_pos_nodes_6h.iloc[1]['Time']} (attribution: {df_pos_nodes_6h.iloc[1]['Node Importance']})."
    },
    'negative_case': {
        'patient_id': int(neg_case_6h['patient_id']),
        'risk_probability': float(neg_case_6h['prob']),
        'alert_status': "LOW RISK (Physiologically Stable Control)",
        'top_nodes': df_neg_nodes_6h[['Rank', 'Time', 'Vital Sign', 'Node Importance']].head(5).to_dict(orient='records'),
        'feature_importance': {FEATURE_NAMES[i]: float(neg_exp_6h['feature_importance'][i]) for i in range(11)},
        'natural_language_explanation': f"Low-risk stable profile (Risk Probability: {neg_case_6h['prob']*100:.2f}%). Physiological vitals remained within baseline patterns across the 6-hour observation window."
    }
}

with open(os.path.join(RESULTS_DIR, "6h_explainability_summary.json"), "w") as f:
    json.dump(explain_6h_summary_dict, f, indent=2)

print(f"\nSaved all 6-hour results artifacts to {RESULTS_DIR}")
