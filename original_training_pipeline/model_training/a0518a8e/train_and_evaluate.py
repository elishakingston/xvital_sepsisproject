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

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device for training: {device}")

# 1. Load and clean dataset
data_path = r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv"
print(f"Loading {data_path}...")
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

print(f"Clean records: {len(df_vitals):,} rows across {df_vitals['Patient_ID'].nunique():,} patients.")

# 2. Onset identification and sample extraction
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

print(f"Extracted {len(raw_samples):,} temporal sample windows.")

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

# 4. Training-only statistics for preprocessing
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
    timestamps = sample['historical_timestamps']
    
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

print("Building PyG graph datasets for Train, Validation, and Test...")
train_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'train']
val_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'val']
test_graphs = [build_temporal_vital_graph(s) for s in processed_samples if s['split'] == 'test']

train_pos = sum(1 for g in train_graphs if g.y.item() == 1)
train_neg = sum(1 for g in train_graphs if g.y.item() == 0)
val_pos = sum(1 for g in val_graphs if g.y.item() == 1)
val_neg = sum(1 for g in val_graphs if g.y.item() == 0)
test_pos = sum(1 for g in test_graphs if g.y.item() == 1)
test_neg = sum(1 for g in test_graphs if g.y.item() == 0)

pos_weight_value = train_neg / train_pos
pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)

print(f"Train graphs: {len(train_graphs):,} (Pos: {train_pos}, Neg: {train_neg}) | Pos Weight: {pos_weight_value:.2f}")
print(f"Val graphs:   {len(val_graphs):,} (Pos: {val_pos}, Neg: {val_neg})")
print(f"Test graphs:  {len(test_graphs):,} (Pos: {test_pos}, Neg: {test_neg})")

BATCH_SIZE = 128
train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)

# 7. Model Definition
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

model = XVitalGNN(in_channels=10, hidden_dim=64, num_relations=2, dropout=0.30).to(device)

LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 35
PATIENCE = 10
THRESHOLD = 0.50

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

def evaluate_loader(model, loader, criterion, threshold=THRESHOLD):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            labels = batch.y.float()
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss = criterion(logits, labels)
            
            total_loss += loss.item() * batch.num_graphs
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            
    avg_loss = total_loss / len(loader.dataset)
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
        'loss': avg_loss, 'acc': acc, 'prec': prec, 'rec': rec,
        'spec': spec, 'f1': f1, 'auroc': auroc, 'auprc': auprc,
        'probs': all_probs, 'labels': all_labels, 'preds': all_preds, 'cm': cm
    }

print("\n--- STARTING TRAINING LOOP ---")
best_val_auroc = 0.0
best_epoch = 0
best_model_state = None
epochs_no_improve = 0

start_train_time = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    train_loss_total = 0.0
    train_probs_list = []
    train_labels_list = []
    
    for batch in train_loader:
        batch = batch.to(device)
        labels = batch.y.float()
        
        optimizer.zero_grad()
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        train_loss_total += loss.item() * batch.num_graphs
        train_probs_list.extend(torch.sigmoid(logits).detach().cpu().numpy())
        train_labels_list.extend(labels.detach().cpu().numpy())
        
    train_loss = train_loss_total / len(train_loader.dataset)
    train_probs_arr = np.array(train_probs_list)
    train_labels_arr = np.array(train_labels_list)
    train_preds_arr = (train_probs_arr >= THRESHOLD).astype(int)
    
    train_acc = accuracy_score(train_labels_arr, train_preds_arr)
    train_rec = recall_score(train_labels_arr, train_preds_arr, zero_division=0)
    train_f1 = f1_score(train_labels_arr, train_preds_arr, zero_division=0)
    train_auroc = roc_auc_score(train_labels_arr, train_probs_arr)
    
    val_metrics = evaluate_loader(model, val_loader, criterion, threshold=THRESHOLD)
    val_loss = val_metrics['loss']
    val_acc = val_metrics['acc']
    val_rec = val_metrics['rec']
    val_spec = val_metrics['spec']
    val_f1 = val_metrics['f1']
    val_auroc = val_metrics['auroc']
    val_auprc = val_metrics['auprc']
    
    print(f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} | Train Loss: {train_loss:.4f}, AUROC: {train_auroc:.4f} | "
          f"Val Loss: {val_loss:.4f}, AUROC: {val_auroc:.4f}, Sens: {val_rec:.4f}, Spec: {val_spec:.4f}, F1: {val_f1:.4f}")
    
    if val_auroc > best_val_auroc:
        best_val_auroc = val_auroc
        best_epoch = epoch
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        
    if epochs_no_improve >= PATIENCE:
        print(f"\nEarly stopping at epoch {epoch}. Best Val AUROC: {best_val_auroc:.4f} (Epoch {best_epoch})")
        break

train_duration = time.time() - start_train_time
print(f"\nTraining finished in {train_duration:.1f}s.")
print(f"Restoring best model weights from epoch {best_epoch} (Val AUROC: {best_val_auroc:.4f})...")
model.load_state_dict(best_model_state)

print("\n--- HELD-OUT TEST EVALUATION ---")
test_metrics = evaluate_loader(model, test_loader, criterion, threshold=THRESHOLD)
cm = test_metrics['cm']
tn, fp, fn, tp = cm.ravel()

print("=" * 55)
print("X-VITALGNN TEST EVALUATION RESULTS")
print("=" * 55)
print(f"Best Validation Epoch:     {best_epoch}")
print(f"Test Accuracy:             {test_metrics['acc'] * 100:.2f}%")
print(f"Test Precision:            {test_metrics['prec']:.4f}")
print(f"Test Sensitivity / Recall: {test_metrics['rec']:.4f} ({test_metrics['rec'] * 100:.2f}%)")
print(f"Test Specificity:          {test_metrics['spec']:.4f} ({test_metrics['spec'] * 100:.2f}%)")
print(f"Test F1-Score:             {test_metrics['f1']:.4f}")
print(f"Test AUROC:                {test_metrics['auroc']:.4f}")
print(f"Test AUPRC:                {test_metrics['auprc']:.4f}")
print("=" * 55)
print(f"Confusion Matrix:")
print(f"  True Negatives (TN):  {tn:,} / {tn + fp:,} ({tn/(tn+fp)*100:.2f}%)")
print(f"  False Positives (FP): {fp:,} / {tn + fp:,} ({fp/(tn+fp)*100:.2f}%)")
print(f"  False Negatives (FN): {fn:,} / {fn + tp:,} ({fn/(fn+tp)*100:.2f}%)")
print(f"  True Positives (TP):  {tp:,} / {fn + tp:,} ({tp/(fn+tp)*100:.2f}%)")
print("=" * 55)
