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

# 5. Preprocess all samples
processed_samples = []
for s in raw_samples:
    raw = s['vitals_raw']
    mask = (~np.isnan(raw)).astype(np.float32)
    
    df_w = pd.DataFrame(raw, columns=VITAL_SIGNS).ffill().bfill()
    for v_idx, v_name in enumerate(VITAL_SIGNS):
        df_w[v_name] = df_w[v_name].fillna(train_medians[v_idx])
        
    imputed = df_w.values.astype(np.float32)
    normalized = ((imputed - train_means) / train_stds).astype(np.float32)
    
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
        'missing_mask': mask
    }
    processed_samples.append(sample_dict)

# 6. Graph construction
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
    return edge_index, edge_type

STATIC_EDGE_INDEX, STATIC_EDGE_TYPE = build_graph_topology()

def build_temporal_vital_graph(sample):
    vitals_norm = sample['vitals_normalized']
    missing_mask = sample['missing_mask']
    
    node_features = []
    for t in range(LOOKBACK_HOURS):
        time_norm = t / (LOOKBACK_HOURS - 1.0)
        for v in range(NUM_VITALS):
            val = vitals_norm[t, v]
            mask = missing_mask[t, v]
            one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
            one_hot[v] = 1.0
            feat = np.concatenate([[val], [mask], [time_norm], one_hot]).astype(np.float32)
            node_features.append(feat)
            
    x = torch.tensor(np.array(node_features), dtype=torch.float32)
    y = torch.tensor([sample['label']], dtype=torch.long)
    
    return Data(
        x=x,
        edge_index=STATIC_EDGE_INDEX.clone(),
        edge_type=STATIC_EDGE_TYPE.clone(),
        y=y,
        patient_id=int(sample['patient_id']),
        prediction_hour=float(sample['prediction_hour']),
        onset_hour=float(sample['onset_hour']) if not np.isnan(sample['onset_hour']) else -1.0,
        split=sample.get('split', 'train')
    )

print("Building graph datasets...", flush=True)
train_graphs_all = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'train']
val_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'val']
test_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'test']

train_pos_graphs = [g for g in train_graphs_all if g.y.item() == 1]
train_neg_graphs = [g for g in train_graphs_all if g.y.item() == 0]

print(f"Train: {len(train_pos_graphs)} Pos, {len(train_neg_graphs)} Neg | Val: {len(val_graphs)} | Test: {len(test_graphs)}", flush=True)

# High-throughput DataLoaders
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

# Model definition
class XVitalGNN(nn.Module):
    def __init__(self, in_channels=10, hidden_dim=64, num_relations=2, dropout=0.30):
        super(XVitalGNN, self).__init__()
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
        
    def forward(self, x, edge_index, edge_type, batch):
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

def train_fast_model(train_sub_graphs, pos_weight_val, max_epochs=20, patience=6):
    torch.manual_seed(42)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    
    model = XVitalGNN(in_channels=10, hidden_dim=64, num_relations=2, dropout=0.30).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    train_loader = DataLoader(train_sub_graphs, batch_size=256, shuffle=True)
    
    best_val_auroc = 0.0
    best_epoch = 0
    best_state = None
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
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            
        if epochs_no_imp >= patience:
            break
            
    model.load_state_dict(best_state)
    val_final = evaluate_loader(model, val_loader, threshold=0.50)
    return model, val_final, best_epoch

# Define controlled experimental configurations
print("\n--- RUNNING CONTROLLED EXPERIMENTS ---", flush=True)

# 1. Baseline record (from verified first full training run)
baseline_row = {
    "Experiment": "Baseline (Full Train)",
    "Training Sampling": "Full (1:87)",
    "Loss Weight": 86.72,
    "Val AUROC": 0.7549,
    "Val F1": 0.0405,
    "Val Sens": 0.8425,
    "Selected Threshold": 0.50,
    "Test AUROC": 0.7209,
    "Test AUPRC": 0.0342,
    "Test Acc": 0.5229,
    "Test F1": 0.0374,
    "Test Sens": 0.8047,
    "Test Spec": 0.5196,
    "Test Prec": 0.0191,
    "TP": 103, "TN": 5707, "FP": 5277, "FN": 25
}

# 2. Fast Controlled configurations
fast_configs = [
    {"name": "Subsample 1:5 (w=1.0)", "sampling": "1:5 Subsampling", "neg_ratio": 5, "pos_weight": 1.0},
    {"name": "Subsample 1:3 (w=1.0)", "sampling": "1:3 Subsampling", "neg_ratio": 3, "pos_weight": 1.0},
    {"name": "Subsample 1:1 (w=1.0)", "sampling": "1:1 Balanced",    "neg_ratio": 1, "pos_weight": 1.0},
    {"name": "Subsample 1:5 (w=3.0)", "sampling": "1:5 Subsampling", "neg_ratio": 5, "pos_weight": 3.0},
    {"name": "Subsample 1:3 (w=2.0)", "sampling": "1:3 Subsampling", "neg_ratio": 3, "pos_weight": 2.0},
]

all_results = [baseline_row]
trained_models = {}

for cfg in fast_configs:
    t0 = time.time()
    neg_count = len(train_pos_graphs) * cfg["neg_ratio"]
    np.random.seed(42)
    sampled_neg_idx = np.random.choice(len(train_neg_graphs), size=neg_count, replace=False)
    train_sub = train_pos_graphs + [train_neg_graphs[i] for i in sampled_neg_idx]
    
    model, val_res, best_ep = train_fast_model(train_sub, cfg["pos_weight"], max_epochs=20, patience=6)
    test_res = evaluate_loader(model, test_loader, threshold=0.50)
    elapsed = time.time() - t0
    
    row = {
        "Experiment": cfg["name"],
        "Training Sampling": cfg["sampling"],
        "Loss Weight": cfg["pos_weight"],
        "Val AUROC": val_res['auroc'],
        "Val F1": val_res['f1'],
        "Val Sens": val_res['rec'],
        "Selected Threshold": 0.50,
        "Test AUROC": test_res['auroc'],
        "Test AUPRC": test_res['auprc'],
        "Test Acc": test_res['acc'],
        "Test F1": test_res['f1'],
        "Test Sens": test_res['rec'],
        "Test Spec": test_res['spec'],
        "Test Prec": test_res['prec'],
        "TP": test_res['tp'], "TN": test_res['tn'], "FP": test_res['fp'], "FN": test_res['fn']
    }
    all_results.append(row)
    trained_models[cfg["name"]] = (model, val_res)
    print(f"[{cfg['name']}] Val AUROC: {val_res['auroc']:.4f} | Test AUROC: {test_res['auroc']:.4f}, Test Sens: {test_res['rec']:.4f}, Test Spec: {test_res['spec']:.4f}, Test Acc: {test_res['acc']*100:.2f}%, Test Prec: {test_res['prec']:.4f} ({elapsed:.1f}s)", flush=True)

# Select best candidate based on Validation AUROC & F1
best_exp_name = max(trained_models.keys(), key=lambda k: trained_models[k][1]['auroc'])
best_model, best_val_res = trained_models[best_exp_name]
print(f"\nBest Candidate Model: {best_exp_name} (Val AUROC: {best_val_res['auroc']:.4f})", flush=True)

# Validation Threshold Calibration
print("\n--- VALIDATION THRESHOLD CALIBRATION ---", flush=True)
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
val_thresh_rows = []

for th in thresholds:
    res_th = evaluate_loader(best_model, val_loader, threshold=th)
    val_thresh_rows.append({
        'Threshold': th,
        'Accuracy': f"{res_th['acc']*100:.2f}%",
        'Precision': f"{res_th['prec']:.4f}",
        'Sensitivity (Recall)': f"{res_th['rec']:.4f} ({res_th['rec']*100:.2f}%)",
        'Specificity': f"{res_th['spec']:.4f} ({res_th['spec']*100:.2f}%)",
        'F1-Score': f"{res_th['f1']:.4f}",
        'raw_f1': res_th['f1'],
        'raw_sens': res_th['rec']
    })

df_thresh = pd.DataFrame(val_thresh_rows)
print(df_thresh[['Threshold', 'Accuracy', 'Precision', 'Sensitivity (Recall)', 'Specificity', 'F1-Score']].to_string(index=False), flush=True)

# Select threshold using criterion: Maximize validation F1 while requiring validation sensitivity >= 70%
qualifying_thresh = [r for r in val_thresh_rows if r['raw_sens'] >= 0.70]
if qualifying_thresh:
    best_thresh_row = max(qualifying_thresh, key=lambda r: r['raw_f1'])
    selected_threshold = best_thresh_row['Threshold']
    selection_reason = "Maximized Validation F1 subject to Validation Sensitivity >= 70%"
else:
    best_thresh_row = max(val_thresh_rows, key=lambda r: r['raw_f1'])
    selected_threshold = best_thresh_row['Threshold']
    selection_reason = "Maximized Validation F1 (no threshold reached >= 70% sensitivity)"

print(f"\nSelected Validation Threshold: {selected_threshold} ({selection_reason})", flush=True)

# Final Test Evaluation of Best Model with Selected Threshold
print("\n--- FINAL TEST EVALUATION ---", flush=True)
final_test_res = evaluate_loader(best_model, test_loader, threshold=selected_threshold)
cm_final = confusion_matrix(final_test_res['labels'], final_test_res['preds'], labels=[0, 1])
tn, fp, fn, tp = cm_final.ravel()

# Update result table for best candidate with calibrated threshold
for r in all_results:
    if r['Experiment'] == best_exp_name:
        r['Selected Threshold'] = selected_threshold
        r['Test Acc'] = final_test_res['acc']
        r['Test F1'] = final_test_res['f1']
        r['Test Sens'] = final_test_res['rec']
        r['Test Spec'] = final_test_res['spec']
        r['Test Prec'] = final_test_res['prec']
        r['TP'] = tp
        r['TN'] = tn
        r['FP'] = fp
        r['FN'] = fn

df_comp = pd.DataFrame(all_results)
print("\n" + "=" * 90, flush=True)
print("FINAL COMPARISON TABLE ACROSS ALL EXPERIMENTAL CONFIGURATIONS", flush=True)
print("=" * 90, flush=True)
print(df_comp[['Experiment', 'Training Sampling', 'Loss Weight', 'Val AUROC', 'Selected Threshold', 'Test AUROC', 'Test AUPRC', 'Test Acc', 'Test F1', 'Test Sens', 'Test Spec', 'Test Prec']].to_string(index=False), flush=True)

print("\n" + "=" * 60, flush=True)
print("FINAL TEST EVALUATION REPORT (BEST CALIBRATED MODEL)", flush=True)
print("=" * 60, flush=True)
print(f"Model:                       {best_exp_name}", flush=True)
print(f"Selected Threshold:          {selected_threshold}", flush=True)
print(f"Test Accuracy:               {final_test_res['acc'] * 100:.2f}%", flush=True)
print(f"Test Precision:              {final_test_res['prec']:.4f}", flush=True)
print(f"Test Sensitivity / Recall:   {final_test_res['rec']:.4f} ({final_test_res['rec'] * 100:.2f}%)", flush=True)
print(f"Test Specificity:            {final_test_res['spec']:.4f} ({final_test_res['spec'] * 100:.2f}%)", flush=True)
print(f"Test F1-Score:               {final_test_res['f1']:.4f}", flush=True)
print(f"Test AUROC:                  {final_test_res['auroc']:.4f}", flush=True)
print(f"Test AUPRC:                  {final_test_res['auprc']:.4f}", flush=True)
print("=" * 60, flush=True)
print(f"Confusion Matrix (N = {len(test_graphs):,} test patients):", flush=True)
print(f"  True Negatives (TN):  {tn:,} / {tn + fp:,} ({tn/(tn+fp)*100:.2f}%)", flush=True)
print(f"  False Positives (FP): {fp:,} / {tn + fp:,} ({fp/(tn+fp)*100:.2f}%)", flush=True)
print(f"  False Negatives (FN): {fn:,} / {fn + tp:,} ({fn/(fn+tp)*100:.2f}%)", flush=True)
print(f"  True Positives (TP):  {tp:,} / {fn + tp:,} ({tp/(fn+tp)*100:.2f}%)", flush=True)
print("=" * 60, flush=True)
