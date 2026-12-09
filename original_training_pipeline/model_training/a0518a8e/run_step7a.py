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

# 2. Extract temporal sample windows for both W=6 and W=12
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

PREDICTION_HORIZON = 6

def extract_windows_for_lookback(lookback_hours):
    samples = []
    for pid, grp in patient_groups.items():
        iculos = grp['ICULOS'].values
        labels = grp['SepsisLabel'].values
        vitals_matrix = grp[VITAL_SIGNS].values
        N = len(grp)
        
        if patient_septic_status[pid] == 1:
            onset_row = np.where(labels == 1)[0][0]
            pred_row = onset_row - PREDICTION_HORIZON
            start_row = pred_row - lookback_hours + 1
            
            if start_row >= 0:
                sample = {
                    'patient_id': int(pid),
                    'prediction_hour': float(iculos[pred_row]),
                    'onset_hour': float(patient_onset_hours[pid]),
                    'label': 1,
                    'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                    'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
                }
                samples.append(sample)
        else:
            for start_row in range(0, N - lookback_hours + 1, lookback_hours):
                pred_row = start_row + lookback_hours - 1
                sample = {
                    'patient_id': int(pid),
                    'prediction_hour': float(iculos[pred_row]),
                    'onset_hour': np.nan,
                    'label': 0,
                    'historical_timestamps': iculos[start_row : pred_row + 1].tolist(),
                    'vitals_raw': vitals_matrix[start_row : pred_row + 1].copy()
                }
                samples.append(sample)
    return samples

raw_samples_6h = extract_windows_for_lookback(6)
raw_samples_12h = extract_windows_for_lookback(12)
print(f"Extracted: W=6h: {len(raw_samples_6h):,} windows | W=12h: {len(raw_samples_12h):,} windows", flush=True)

# 3. Patient-stratified split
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

# 4. Training-only statistics
train_matrices = [s['vitals_raw'] for s in raw_samples_6h if s['patient_id'] in train_pid_set]
train_concat = np.concatenate(train_matrices, axis=0)

train_means = np.nanmean(train_concat, axis=0)
train_stds = np.nanstd(train_concat, axis=0)
train_medians = np.nanmedian(train_concat, axis=0)
train_stds = np.where(train_stds == 0, 1.0, train_stds)

# 5. Preprocess samples helper
def preprocess_samples(raw_samples, lookback_hours):
    processed = []
    for s in raw_samples:
        raw = s['vitals_raw']
        mask = (~np.isnan(raw)).astype(np.float32)
        
        df_w = pd.DataFrame(raw, columns=VITAL_SIGNS).ffill().bfill()
        for v_idx, v_name in enumerate(VITAL_SIGNS):
            df_w[v_name] = df_w[v_name].fillna(train_medians[v_idx])
            
        imputed = df_w.values.astype(np.float32)
        normalized = ((imputed - train_means) / train_stds).astype(np.float32)
        
        deltas = np.zeros_like(normalized, dtype=np.float32)
        for t in range(1, lookback_hours):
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
            'vitals_delta': deltas,
            'lookback_hours': lookback_hours
        }
        processed.append(sample_dict)
    return processed

processed_6h = preprocess_samples(raw_samples_6h, 6)
processed_12h = preprocess_samples(raw_samples_12h, 12)

# 6. Graph construction helper
NUM_VITALS = len(VITAL_SIGNS)

def build_topology_for_lookback(lookback_hours):
    edge_list = []
    edge_types = []
    for v in range(NUM_VITALS):
        for t in range(lookback_hours - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
    for t in range(lookback_hours):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type

TOPOLOGY_6H = build_topology_for_lookback(6)
TOPOLOGY_12H = build_topology_for_lookback(12)

def build_graph(sample, lookback_hours, topology):
    edge_index, edge_type = topology
    vitals_norm = sample['vitals_normalized']
    missing_mask = sample['missing_mask']
    deltas = sample['vitals_delta']
    
    node_features = []
    for t in range(lookback_hours):
        time_norm = t / (lookback_hours - 1.0)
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
        edge_index=edge_index.clone(),
        edge_type=edge_type.clone(),
        y=y,
        patient_id=int(sample['patient_id']),
        prediction_hour=float(sample['prediction_hour']),
        onset_hour=float(sample['onset_hour']) if not np.isnan(sample['onset_hour']) else -1.0,
        split=sample.get('split', 'train')
    )

print("Building graph datasets...", flush=True)
train_graphs_6h = [build_graph(s, 6, TOPOLOGY_6H) for s in processed_6h if s['split'] == 'train']
val_graphs_6h = [build_graph(s, 6, TOPOLOGY_6H) for s in processed_6h if s['split'] == 'val']
test_graphs_6h = [build_graph(s, 6, TOPOLOGY_6H) for s in processed_6h if s['split'] == 'test']

train_graphs_12h = [build_graph(s, 12, TOPOLOGY_12H) for s in processed_12h if s['split'] == 'train']
val_graphs_12h = [build_graph(s, 12, TOPOLOGY_12H) for s in processed_12h if s['split'] == 'val']
test_graphs_12h = [build_graph(s, 12, TOPOLOGY_12H) for s in processed_12h if s['split'] == 'test']

train_pos_6h = sum(1 for g in train_graphs_6h if g.y.item() == 1)
train_neg_6h = sum(1 for g in train_graphs_6h if g.y.item() == 0)
pos_weight_6h = torch.tensor([train_neg_6h / train_pos_6h], dtype=torch.float32).to(device)

train_pos_12h = sum(1 for g in train_graphs_12h if g.y.item() == 1)
train_neg_12h = sum(1 for g in train_graphs_12h if g.y.item() == 0)
pos_weight_12h = torch.tensor([train_neg_12h / train_pos_12h], dtype=torch.float32).to(device)

val_loader_6h = DataLoader(val_graphs_6h, batch_size=512, shuffle=False)
test_loader_6h = DataLoader(test_graphs_6h, batch_size=512, shuffle=False)

val_loader_12h = DataLoader(val_graphs_12h, batch_size=512, shuffle=False)
test_loader_12h = DataLoader(test_graphs_12h, batch_size=512, shuffle=False)

# 7. Flexible Configurable Model Architecture
class ConfigurableXVitalGNN(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.30):
        super(ConfigurableXVitalGNN, self).__init__()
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
            
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch):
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

def evaluate_loader(model, loader, threshold=0.50):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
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

def train_and_validate(train_graphs, val_loader, pos_weight, lr=0.001, hidden_dim=64, num_layers=2, dropout=0.30, max_epochs=25, patience=10, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    train_loader = DataLoader(train_graphs, batch_size=256, shuffle=True)
    model = ConfigurableXVitalGNN(in_channels=11, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    best_val_auroc = 0.0
    best_epoch = 0
    best_state = None
    best_val_metrics = None
    epochs_no_imp = 0
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            optimizer.step()
            
        val_res = evaluate_loader(model, val_loader, threshold=0.50)
        if val_res['auroc'] > best_val_auroc:
            best_val_auroc = val_res['auroc']
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = val_res
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            
        if epochs_no_imp >= patience:
            break
            
    model.load_state_dict(best_state)
    return model, best_val_metrics, best_epoch

# ==============================================================================
# SEQUENTIAL EXPERIMENTAL RUNS
# ==============================================================================
results_table = []
models_dict = {}

print("\n--- STEP 7A: SEQUENTIAL CONTROLLED EXPERIMENTS ---", flush=True)

# 1. Experiment A — Learning Rate
lr_options = [0.0005, 0.001, 0.002]
exp_a_results = {}
for lr_val in lr_options:
    t0 = time.time()
    model, val_m, b_ep = train_and_validate(
        train_graphs_6h, val_loader_6h, pos_weight_6h,
        lr=lr_val, hidden_dim=64, num_layers=2, dropout=0.30
    )
    name = f"Exp A (LR = {lr_val})"
    row = {
        'Experiment': 'Exp A (Learning Rate)',
        'Lookback': '6h (42 nodes)',
        'Hidden Dimension': 64,
        'Layers': 2,
        'Dropout': 0.30,
        'Learning Rate': lr_val,
        'Best Validation AUROC': val_m['auroc'],
        'Validation AUPRC': val_m['auprc'],
        'Validation F1': val_m['f1'],
        'Validation Sensitivity': val_m['rec'],
        'Validation Specificity': val_m['spec'],
        'Best Epoch': b_ep
    }
    results_table.append(row)
    models_dict[name] = (model, val_m, b_ep)
    exp_a_results[lr_val] = val_m['auroc']
    print(f"[{name}] Best Epoch: {b_ep} | Val AUROC: {val_m['auroc']:.4f}, Val AUPRC: {val_m['auprc']:.4f}, Val Sens: {val_m['rec']:.4f}, Val Spec: {val_m['spec']:.4f} ({time.time()-t0:.1f}s)", flush=True)

best_lr = max(exp_a_results.keys(), key=lambda k: exp_a_results[k])
print(f"--> Selected Best Learning Rate: {best_lr}", flush=True)

# 2. Experiment B — Hidden Dimension
hidden_options = [32, 64, 128]
exp_b_results = {}
for h_dim in hidden_options:
    if h_dim == 64 and best_lr in exp_a_results:
        # Reuse existing run
        val_m = models_dict[f"Exp A (LR = {best_lr})"][1]
        b_ep = models_dict[f"Exp A (LR = {best_lr})"][2]
        model = models_dict[f"Exp A (LR = {best_lr})"][0]
    else:
        t0 = time.time()
        model, val_m, b_ep = train_and_validate(
            train_graphs_6h, val_loader_6h, pos_weight_6h,
            lr=best_lr, hidden_dim=h_dim, num_layers=2, dropout=0.30
        )
        print(f"[Exp B (Hidden = {h_dim})] Best Epoch: {b_ep} | Val AUROC: {val_m['auroc']:.4f}, Val AUPRC: {val_m['auprc']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    
    name = f"Exp B (Hidden = {h_dim})"
    row = {
        'Experiment': 'Exp B (Hidden Dimension)',
        'Lookback': '6h (42 nodes)',
        'Hidden Dimension': h_dim,
        'Layers': 2,
        'Dropout': 0.30,
        'Learning Rate': best_lr,
        'Best Validation AUROC': val_m['auroc'],
        'Validation AUPRC': val_m['auprc'],
        'Validation F1': val_m['f1'],
        'Validation Sensitivity': val_m['rec'],
        'Validation Specificity': val_m['spec'],
        'Best Epoch': b_ep
    }
    results_table.append(row)
    models_dict[name] = (model, val_m, b_ep)
    exp_b_results[h_dim] = val_m['auroc']

best_hidden = max(exp_b_results.keys(), key=lambda k: exp_b_results[k])
print(f"--> Selected Best Hidden Dimension: {best_hidden}", flush=True)

# 3. Experiment C — Dropout
dropout_options = [0.10, 0.30, 0.50]
exp_c_results = {}
for drop_val in dropout_options:
    if drop_val == 0.30:
        val_m = models_dict[f"Exp B (Hidden = {best_hidden})"][1]
        b_ep = models_dict[f"Exp B (Hidden = {best_hidden})"][2]
        model = models_dict[f"Exp B (Hidden = {best_hidden})"][0]
    else:
        t0 = time.time()
        model, val_m, b_ep = train_and_validate(
            train_graphs_6h, val_loader_6h, pos_weight_6h,
            lr=best_lr, hidden_dim=best_hidden, num_layers=2, dropout=drop_val
        )
        print(f"[Exp C (Dropout = {drop_val})] Best Epoch: {b_ep} | Val AUROC: {val_m['auroc']:.4f}, Val AUPRC: {val_m['auprc']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        
    name = f"Exp C (Dropout = {drop_val})"
    row = {
        'Experiment': 'Exp C (Dropout)',
        'Lookback': '6h (42 nodes)',
        'Hidden Dimension': best_hidden,
        'Layers': 2,
        'Dropout': drop_val,
        'Learning Rate': best_lr,
        'Best Validation AUROC': val_m['auroc'],
        'Validation AUPRC': val_m['auprc'],
        'Validation F1': val_m['f1'],
        'Validation Sensitivity': val_m['rec'],
        'Validation Specificity': val_m['spec'],
        'Best Epoch': b_ep
    }
    results_table.append(row)
    models_dict[name] = (model, val_m, b_ep)
    exp_c_results[drop_val] = val_m['auroc']

best_drop = max(exp_c_results.keys(), key=lambda k: exp_c_results[k])
print(f"--> Selected Best Dropout: {best_drop}", flush=True)

# 4. Experiment D — GNN Depth
layers_options = [2, 3]
exp_d_results = {}
for num_l in layers_options:
    if num_l == 2:
        val_m = models_dict[f"Exp C (Dropout = {best_drop})"][1]
        b_ep = models_dict[f"Exp C (Dropout = {best_drop})"][2]
        model = models_dict[f"Exp C (Dropout = {best_drop})"][0]
    else:
        t0 = time.time()
        model, val_m, b_ep = train_and_validate(
            train_graphs_6h, val_loader_6h, pos_weight_6h,
            lr=best_lr, hidden_dim=best_hidden, num_layers=num_l, dropout=best_drop
        )
        print(f"[Exp D (Layers = {num_l})] Best Epoch: {b_ep} | Val AUROC: {val_m['auroc']:.4f}, Val AUPRC: {val_m['auprc']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        
    name = f"Exp D (Layers = {num_l})"
    row = {
        'Experiment': 'Exp D (GNN Depth)',
        'Lookback': '6h (42 nodes)',
        'Hidden Dimension': best_hidden,
        'Layers': num_l,
        'Dropout': best_drop,
        'Learning Rate': best_lr,
        'Best Validation AUROC': val_m['auroc'],
        'Validation AUPRC': val_m['auprc'],
        'Validation F1': val_m['f1'],
        'Validation Sensitivity': val_m['rec'],
        'Validation Specificity': val_m['spec'],
        'Best Epoch': b_ep
    }
    results_table.append(row)
    models_dict[name] = (model, val_m, b_ep)
    exp_d_results[num_l] = val_m['auroc']

best_layers = max(exp_d_results.keys(), key=lambda k: exp_d_results[k])
print(f"--> Selected Best GNN Depth: {best_layers} layers", flush=True)

# 5. Experiment E — Temporal History (12-hour Lookback with 84 nodes)
t0 = time.time()
model_12h, val_m_12h, b_ep_12h = train_and_validate(
    train_graphs_12h, val_loader_12h, pos_weight_12h,
    lr=best_lr, hidden_dim=best_hidden, num_layers=best_layers, dropout=best_drop
)
name_12h = f"Exp E (12h Lookback, 84 nodes)"
row_12h = {
    'Experiment': 'Exp E (Temporal History)',
    'Lookback': '12h (84 nodes)',
    'Hidden Dimension': best_hidden,
    'Layers': best_layers,
    'Dropout': best_drop,
    'Learning Rate': best_lr,
    'Best Validation AUROC': val_m_12h['auroc'],
    'Validation AUPRC': val_m_12h['auprc'],
    'Validation F1': val_m_12h['f1'],
    'Validation Sensitivity': val_m_12h['rec'],
    'Validation Specificity': val_m_12h['spec'],
    'Best Epoch': b_ep_12h
}
results_table.append(row_12h)
models_dict[name_12h] = (model_12h, val_m_12h, b_ep_12h)
print(f"[{name_12h}] Best Epoch: {b_ep_12h} | Val AUROC: {val_m_12h['auroc']:.4f}, Val AUPRC: {val_m_12h['auprc']:.4f} ({time.time()-t0:.1f}s)", flush=True)

# Print Validation Results Table
df_results = pd.DataFrame(results_table)
print("\n" + "=" * 115, flush=True)
print("STEP 7A CONTROLLED HYPERPARAMETER & ARCHITECTURE VALIDATION SUMMARY", flush=True)
print("=" * 115, flush=True)
print(df_results[['Experiment', 'Lookback', 'Hidden Dimension', 'Layers', 'Dropout', 'Learning Rate', 'Best Validation AUROC', 'Validation AUPRC', 'Validation F1', 'Validation Sensitivity', 'Validation Specificity', 'Best Epoch']].to_string(index=False), flush=True)

# Select Winning Model strictly using Validation criteria:
# Primary: Val AUROC. Tie-breaker: Val AUPRC -> Val F1
def sort_key(row):
    return (row['Best Validation AUROC'], row['Validation AUPRC'], row['Validation F1'])

best_row = max(results_table, key=sort_key)
print(f"\nWinning Model Configuration: {best_row['Experiment']} with Lookback={best_row['Lookback']}, Hidden={best_row['Hidden Dimension']}, Layers={best_row['Layers']}, Dropout={best_row['Dropout']}, LR={best_row['Learning Rate']}", flush=True)
print(f"Winning Validation Metrics: AUROC = {best_row['Best Validation AUROC']:.4f}, AUPRC = {best_row['Validation AUPRC']:.4f}, Sens = {best_row['Validation Sensitivity']:.4f}, Spec = {best_row['Validation Specificity']:.4f}", flush=True)

# ==============================================================================
# FINAL TEST SET EVALUATION (EXACTLY ONCE ON WINNING CANDIDATE)
# ==============================================================================
print("\n--- FINAL TEST EVALUATION (WINNING CANDIDATE ONLY) ---", flush=True)
if best_row['Lookback'] == '12h (84 nodes)':
    winning_model = model_12h
    winning_test_loader = test_loader_12h
else:
    # Lookback 6h model
    if best_row['Experiment'] == 'Exp D (GNN Depth)' and best_layers == 3:
        winning_model = models_dict[f"Exp D (Layers = {best_layers})"][0]
    elif best_row['Experiment'] == 'Exp C (Dropout)':
        winning_model = models_dict[f"Exp C (Dropout = {best_drop})"][0]
    elif best_row['Experiment'] == 'Exp B (Hidden Dimension)':
        winning_model = models_dict[f"Exp B (Hidden = {best_hidden})"][0]
    else:
        winning_model = models_dict[f"Exp A (LR = {best_lr})"][0]
    winning_test_loader = test_loader_6h

test_res = evaluate_loader(winning_model, winning_test_loader, threshold=0.50)

print("=" * 65, flush=True)
print("FINAL HELD-OUT TEST PERFORMANCE", flush=True)
print("=" * 65, flush=True)
print(f"Test Accuracy:             {test_res['acc'] * 100:.2f}%", flush=True)
print(f"Test Precision:            {test_res['prec']:.4f} ({test_res['prec'] * 100:.2f}%)", flush=True)
print(f"Test Sensitivity / Recall: {test_res['rec']:.4f} ({test_res['rec'] * 100:.2f}%)", flush=True)
print(f"Test Specificity:          {test_res['spec']:.4f} ({test_res['spec'] * 100:.2f}%)", flush=True)
print(f"Test F1-Score:             {test_res['f1']:.4f}", flush=True)
print(f"Test AUROC:                {test_res['auroc']:.4f}", flush=True)
print(f"Test AUPRC:                {test_res['auprc']:.4f}", flush=True)
print(f"Confusion Matrix:")
print(f"  True Negatives (TN):     {test_res['tn']:,}")
print(f"  False Positives (FP):    {test_res['fp']:,}")
print(f"  False Negatives (FN):    {test_res['fn']}")
print(f"  True Positives (TP):     {test_res['tp']}")
print("=" * 65, flush=True)
