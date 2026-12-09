import sys
import os
import time
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(PROJECT_ROOT, "Dataset.csv")):
    PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import RANDOM_SEED, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS
from src.preprocessing import load_and_clean_dataset, split_patient_cohort, fit_training_statistics
from src.temporal_features import extract_temporal_sample_windows, preprocess_window
from src.graph_builder import build_84node_graph_topology, build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
from src.losses import FocalLoss
from src.baselines import (
    extract_clinical_temporal_summary_features,
    LSTMSequenceModel,
    GRUSequenceModel,
    HomogeneousGCN,
    SingleRelationRGCN
)
from src.ablations import build_ablation_graph_topology, AblationXVitalGNN
from src.statistical_validation import compute_cohort_metrics, patient_level_bootstrap

def compute_file_sha256(filepath):
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()

print("=" * 80)
print("PHASE Q: BASELINE & ABLATION EXPERIMENTS")
print("=" * 80)

# Checkpoint paths & hashes
ckpt_12h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
ckpt_6h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")

hash_12h_initial = compute_file_sha256(ckpt_12h_path)
hash_6h_initial = compute_file_sha256(ckpt_6h_path)

baselines_dir = os.path.join(PROJECT_ROOT, "models", "baselines")
os.makedirs(baselines_dir, exist_ok=True)

# 1. Load Dataset & Patient Splits
print("\n[STEP 1] Loading Dataset & Patient-Level Split...")
df_vitals = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
train_pids, val_pids, test_pids, _ = split_patient_cohort(
    df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
)

test_pid_list = np.array(sorted(list(test_pids)))

# Extract 12-Hour Windows for Train, Val, Test
print("\n[STEP 2] Extracting 12-Hour Observation Windows...")
df_train = df_vitals[df_vitals['Patient_ID'].isin(train_pids)].copy().reset_index(drop=True)
df_val = df_vitals[df_vitals['Patient_ID'].isin(val_pids)].copy().reset_index(drop=True)
df_test = df_vitals[df_vitals['Patient_ID'].isin(test_pids)].copy().reset_index(drop=True)

train_samples = extract_temporal_sample_windows(df_train, lookback_hours=12, horizon_hours=6)
val_samples = extract_temporal_sample_windows(df_val, lookback_hours=12, horizon_hours=6)
test_samples = extract_temporal_sample_windows(df_test, lookback_hours=12, horizon_hours=6)

train_labels = np.array([s['label'] for s in train_samples])
val_labels = np.array([s['label'] for s in val_samples])
test_labels = np.array([s['label'] for s in test_samples])
test_pids_arr = np.array([s['patient_id'] for s in test_samples])

print(f"  - Train Windows: {len(train_samples):,} (Pos: {train_labels.sum():,}, Neg: {(1-train_labels).sum():,})")
print(f"  - Val Windows:   {len(val_samples):,} (Pos: {val_labels.sum():,}, Neg: {(1-val_labels).sum():,})")
print(f"  - Test Windows:  {len(test_samples):,} (Pos: {test_labels.sum():,}, Neg: {(1-test_labels).sum():,})")

# Fit training normalization statistics
train_stats = fit_training_statistics([s['vitals_raw'] for s in train_samples])

# Preprocess all windows once for consistency
print("\n[STEP 3] Preprocessing observation windows...")
train_prep = [preprocess_window(s['vitals_raw'], train_stats, lookback_hours=12) for s in train_samples]
val_prep = [preprocess_window(s['vitals_raw'], train_stats, lookback_hours=12) for s in val_samples]
test_prep = [preprocess_window(s['vitals_raw'], train_stats, lookback_hours=12) for s in test_samples]

# Threshold optimizer on validation set
def optimize_val_threshold(y_val, probs_val, min_sens=0.70):
    thresholds = np.linspace(0.01, 0.99, 99)
    best_t = 0.50
    best_f1 = -1.0
    for t in thresholds:
        preds = (probs_val >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        tn = int(np.sum((preds == 0) & (y_val == 0)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        if sens >= min_sens and f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    if best_f1 == -1.0:
        # Fallback closest to 70% sensitivity
        for t in sorted(thresholds):
            preds = (probs_val >= t).astype(int)
            tp = int(np.sum((preds == 1) & (y_val == 1)))
            fn = int(np.sum((preds == 0) & (y_val == 1)))
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if sens >= min_sens:
                best_t = float(t)
                break
    return best_t

device = torch.device('cpu')
criterion = FocalLoss(gamma=1.0, alpha=0.90)

# =========================================================================
# EXPERIMENT 1: Clinical Summary Feature Logistic Regression
# =========================================================================
print("\n[BASELINE 1] Training Clinical Summary Logistic Regression...")
X_train_clin = np.array([extract_clinical_temporal_summary_features(s['vitals_raw']) for s in train_samples])
X_val_clin = np.array([extract_clinical_temporal_summary_features(s['vitals_raw']) for s in val_samples])
X_test_clin = np.array([extract_clinical_temporal_summary_features(s['vitals_raw']) for s in test_samples])

scaler_clin = StandardScaler()
X_train_clin_scaled = scaler_clin.fit_transform(X_train_clin)
X_val_clin_scaled = scaler_clin.transform(X_val_clin)
X_test_clin_scaled = scaler_clin.transform(X_test_clin)

logreg_model = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=RANDOM_SEED)
logreg_model.fit(X_train_clin_scaled, train_labels)

val_probs_logreg = logreg_model.predict_proba(X_val_clin_scaled)[:, 1]
tau_logreg = optimize_val_threshold(val_labels, val_probs_logreg, min_sens=0.70)
test_probs_logreg = logreg_model.predict_proba(X_test_clin_scaled)[:, 1]

# Save clinical baseline artifact
clin_artifact_path = os.path.join(baselines_dir, "clinical_logistic_regression.pkl")
with open(clin_artifact_path, "wb") as f:
    pickle.dump({'model': logreg_model, 'scaler': scaler_clin, 'threshold': tau_logreg}, f)
print(f"  -> Clinical LogReg Val AUROC: {roc_auc_score(val_labels, val_probs_logreg):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_logreg):.4f} | tau = {tau_logreg:.4f}")

# =========================================================================
# Helper Dataset for Sequence Baselines (LSTM / GRU)
# =========================================================================
class SequenceDataset(Dataset):
    def __init__(self, prep_list, labels):
        self.data = []
        for prep, y in zip(prep_list, labels):
            # Concatenate normalized values and missingness mask: (12, 14)
            seq = np.concatenate([prep['normalized'], prep['mask']], axis=-1).astype(np.float32)
            self.data.append((torch.tensor(seq, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)))
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]

train_seq_loader = DataLoader(SequenceDataset(train_prep, train_labels), batch_size=64, shuffle=True)
val_seq_loader = DataLoader(SequenceDataset(val_prep, val_labels), batch_size=128, shuffle=False)
test_seq_loader = DataLoader(SequenceDataset(test_prep, test_labels), batch_size=128, shuffle=False)

def train_sequence_model(model, train_loader, val_loader, test_loader, epochs=15, lr=0.001):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_score = -1.0
    best_state = None
    
    for ep in range(epochs):
        model.train()
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_probs = []
        with torch.no_grad():
            for x_b, _ in val_loader:
                probs = torch.sigmoid(model(x_b)).cpu().numpy()
                val_probs.extend(probs)
        val_probs = np.array(val_probs)
        score = roc_auc_score(val_labels, val_probs) + average_precision_score(val_labels, val_probs)
        if score > best_val_score:
            best_val_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    model.load_state_dict(best_state)
    model.eval()
    
    # Compute final val and test predictions
    with torch.no_grad():
        val_probs = []
        for x_b, _ in val_loader:
            val_probs.extend(torch.sigmoid(model(x_b)).cpu().numpy())
        test_probs = []
        for x_b, _ in test_loader:
            test_probs.extend(torch.sigmoid(model(x_b)).cpu().numpy())
            
    return np.array(val_probs), np.array(test_probs)

# =========================================================================
# EXPERIMENT 2: LSTM Sequence Baseline
# =========================================================================
print("\n[BASELINE 2] Training 2-Layer LSTM Sequence Model...")
torch.manual_seed(RANDOM_SEED)
lstm_model = LSTMSequenceModel(input_dim=14, hidden_dim=64, num_layers=2, dropout=0.30)
val_probs_lstm, test_probs_lstm = train_sequence_model(lstm_model, train_seq_loader, val_seq_loader, test_seq_loader, epochs=12)
tau_lstm = optimize_val_threshold(val_labels, val_probs_lstm, min_sens=0.70)
torch.save({'model_state_dict': lstm_model.state_dict(), 'threshold': tau_lstm}, os.path.join(baselines_dir, "lstm.pt"))
print(f"  -> LSTM Val AUROC: {roc_auc_score(val_labels, val_probs_lstm):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_lstm):.4f} | tau = {tau_lstm:.4f}")

# =========================================================================
# EXPERIMENT 3: GRU Sequence Baseline
# =========================================================================
print("\n[BASELINE 3] Training 2-Layer GRU Sequence Model...")
torch.manual_seed(RANDOM_SEED)
gru_model = GRUSequenceModel(input_dim=14, hidden_dim=64, num_layers=2, dropout=0.30)
val_probs_gru, test_probs_gru = train_sequence_model(gru_model, train_seq_loader, val_seq_loader, test_seq_loader, epochs=12)
tau_gru = optimize_val_threshold(val_labels, val_probs_gru, min_sens=0.70)
torch.save({'model_state_dict': gru_model.state_dict(), 'threshold': tau_gru}, os.path.join(baselines_dir, "gru.pt"))
print(f"  -> GRU Val AUROC: {roc_auc_score(val_labels, val_probs_gru):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_gru):.4f} | tau = {tau_gru:.4f}")

# =========================================================================
# Helper Graph Datasets
# =========================================================================
def create_graph_dataset(prep_list, labels, feature_mode="full"):
    data_list = []
    for prep, y in zip(prep_list, labels):
        node_features = []
        for t in range(12):
            time_norm = t / 11.0
            for v in range(7):
                val = prep['normalized'][t, v]
                m = prep['mask'][t, v]
                d = prep['delta'][t, v]
                one_hot = np.zeros(7, dtype=np.float32)
                one_hot[v] = 1.0
                
                if feature_mode == "full":
                    feat = np.concatenate([[val], [m], [time_norm], [d], one_hot]).astype(np.float32)
                elif feature_mode == "no_delta":
                    feat = np.concatenate([[val], [m], [time_norm], one_hot]).astype(np.float32)
                elif feature_mode == "no_mask":
                    feat = np.concatenate([[val], [time_norm], [d], one_hot]).astype(np.float32)
                node_features.append(feat)
                
        x = torch.tensor(np.array(node_features), dtype=torch.float32)
        data_list.append((x, float(y)))
    return data_list

def collate_graphs(batch_data, edge_index, edge_type=None):
    x_list = [item[0] for item in batch_data]
    y_list = [item[1] for item in batch_data]
    batch_size = len(batch_data)
    
    x_cat = torch.cat(x_list, dim=0)
    y_tensor = torch.tensor(y_list, dtype=torch.float32)
    batch_index = torch.repeat_interleave(torch.arange(batch_size), 84)
    
    # Replicate edges for batch
    edge_index_list = []
    edge_type_list = []
    for b in range(batch_size):
        offset = b * 84
        edge_index_list.append(edge_index + offset)
        if edge_type is not None:
            edge_type_list.append(edge_type)
            
    batch_edge_index = torch.cat(edge_index_list, dim=1)
    batch_edge_type = torch.cat(edge_type_list, dim=0) if edge_type is not None else None
    
    return x_cat, batch_edge_index, batch_edge_type, batch_index, y_tensor

# =========================================================================
# EXPERIMENT 4: Homogeneous GCN Baseline (No Relational Edge Distinction)
# =========================================================================
print("\n[BASELINE 4] Training Homogeneous GCN Baseline...")
train_graphs = create_graph_dataset(train_prep, train_labels, feature_mode="full")
val_graphs = create_graph_dataset(val_prep, val_labels, feature_mode="full")
test_graphs = create_graph_dataset(test_prep, test_labels, feature_mode="full")

torch.manual_seed(RANDOM_SEED)
gcn_model = HomogeneousGCN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30)
opt_gcn = torch.optim.AdamW(gcn_model.parameters(), lr=0.001, weight_decay=1e-4)

# Training loop
best_val_score = -1.0
best_gcn_state = None
batch_size = 64

for ep in range(12):
    gcn_model.train()
    perm = torch.randperm(len(train_graphs))
    for i in range(0, len(train_graphs), batch_size):
        idx_b = perm[i:i+batch_size]
        b_data = [train_graphs[j] for j in idx_b]
        x_b, e_idx_b, _, b_idx, y_b = collate_graphs(b_data, STATIC_EDGE_INDEX_84N)
        opt_gcn.zero_grad()
        logits, _ = gcn_model(x_b, e_idx_b, b_idx)
        loss = criterion(logits, y_b)
        loss.backward()
        opt_gcn.step()
        
    gcn_model.eval()
    val_probs = []
    with torch.no_grad():
        for i in range(0, len(val_graphs), 128):
            b_data = val_graphs[i:i+128]
            x_b, e_idx_b, _, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N)
            logits, _ = gcn_model(x_b, e_idx_b, b_idx)
            val_probs.extend(torch.sigmoid(logits).cpu().numpy())
    val_probs = np.array(val_probs)
    score = roc_auc_score(val_labels, val_probs) + average_precision_score(val_labels, val_probs)
    if score > best_val_score:
        best_val_score = score
        best_gcn_state = {k: v.cpu().clone() for k, v in gcn_model.state_dict().items()}

gcn_model.load_state_dict(best_gcn_state)
gcn_model.eval()

with torch.no_grad():
    val_probs_gcn = []
    for i in range(0, len(val_graphs), 128):
        b_data = val_graphs[i:i+128]
        x_b, e_idx_b, _, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N)
        logits, _ = gcn_model(x_b, e_idx_b, b_idx)
        val_probs_gcn.extend(torch.sigmoid(logits).cpu().numpy())
    val_probs_gcn = np.array(val_probs_gcn)
    
    test_probs_gcn = []
    for i in range(0, len(test_graphs), 128):
        b_data = test_graphs[i:i+128]
        x_b, e_idx_b, _, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N)
        logits, _ = gcn_model(x_b, e_idx_b, b_idx)
        test_probs_gcn.extend(torch.sigmoid(logits).cpu().numpy())
    test_probs_gcn = np.array(test_probs_gcn)

tau_gcn = optimize_val_threshold(val_labels, val_probs_gcn, min_sens=0.70)
torch.save({'model_state_dict': gcn_model.state_dict(), 'threshold': tau_gcn}, os.path.join(baselines_dir, "gcn.pt"))
print(f"  -> GCN Val AUROC: {roc_auc_score(val_labels, val_probs_gcn):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_gcn):.4f} | tau = {tau_gcn:.4f}")

# =========================================================================
# EXPERIMENT 5: Single-Relation RGCN Baseline (All edge types = 0)
# =========================================================================
print("\n[BASELINE 5] Training Single-Relation RGCN Baseline...")
single_edge_type = torch.zeros(STATIC_EDGE_INDEX_84N.size(1), dtype=torch.long)
torch.manual_seed(RANDOM_SEED)
single_rgcn = SingleRelationRGCN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30)
opt_single = torch.optim.AdamW(single_rgcn.parameters(), lr=0.001, weight_decay=1e-4)

best_val_score = -1.0
best_single_state = None

for ep in range(12):
    single_rgcn.train()
    perm = torch.randperm(len(train_graphs))
    for i in range(0, len(train_graphs), batch_size):
        idx_b = perm[i:i+batch_size]
        b_data = [train_graphs[j] for j in idx_b]
        x_b, e_idx_b, e_type_b, b_idx, y_b = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, single_edge_type)
        opt_single.zero_grad()
        logits, _ = single_rgcn(x_b, e_idx_b, e_type_b, b_idx)
        loss = criterion(logits, y_b)
        loss.backward()
        opt_single.step()
        
    single_rgcn.eval()
    val_probs = []
    with torch.no_grad():
        for i in range(0, len(val_graphs), 128):
            b_data = val_graphs[i:i+128]
            x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, single_edge_type)
            logits, _ = single_rgcn(x_b, e_idx_b, e_type_b, b_idx)
            val_probs.extend(torch.sigmoid(logits).cpu().numpy())
    val_probs = np.array(val_probs)
    score = roc_auc_score(val_labels, val_probs) + average_precision_score(val_labels, val_probs)
    if score > best_val_score:
        best_val_score = score
        best_single_state = {k: v.cpu().clone() for k, v in single_rgcn.state_dict().items()}

single_rgcn.load_state_dict(best_single_state)
single_rgcn.eval()

with torch.no_grad():
    val_probs_single = []
    for i in range(0, len(val_graphs), 128):
        b_data = val_graphs[i:i+128]
        x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, single_edge_type)
        logits, _ = single_rgcn(x_b, e_idx_b, e_type_b, b_idx)
        val_probs_single.extend(torch.sigmoid(logits).cpu().numpy())
    val_probs_single = np.array(val_probs_single)
    
    test_probs_single = []
    for i in range(0, len(test_graphs), 128):
        b_data = test_graphs[i:i+128]
        x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, single_edge_type)
        logits, _ = single_rgcn(x_b, e_idx_b, e_type_b, b_idx)
        test_probs_single.extend(torch.sigmoid(logits).cpu().numpy())
    test_probs_single = np.array(test_probs_single)

tau_single = optimize_val_threshold(val_labels, val_probs_single, min_sens=0.70)
torch.save({'model_state_dict': single_rgcn.state_dict(), 'threshold': tau_single}, os.path.join(baselines_dir, "single_relation_rgcn.pt"))
print(f"  -> Single-Relation RGCN Val AUROC: {roc_auc_score(val_labels, val_probs_single):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_single):.4f} | tau = {tau_single:.4f}")

# =========================================================================
# EXPERIMENT 6: Full X-VitalGNN Reference Model (Locked Production Model)
# =========================================================================
print("\n[REFERENCE] Loading Locked Production 12-Hour X-VitalGNN Reference Checkpoint...")
ckpt_12h = torch.load(ckpt_12h_path, map_location=device, weights_only=False)
xvitalgnn_ref = AblationXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.30)
xvitalgnn_ref.load_state_dict(ckpt_12h['model_state_dict'])
xvitalgnn_ref.eval()

with torch.no_grad():
    val_probs_xvital = []
    for i in range(0, len(val_graphs), 128):
        b_data = val_graphs[i:i+128]
        x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N)
        logits, _ = xvitalgnn_ref(x_b, e_idx_b, e_type_b, b_idx)
        val_probs_xvital.extend(torch.sigmoid(logits).cpu().numpy())
    val_probs_xvital = np.array(val_probs_xvital)
    
    test_probs_xvital = []
    for i in range(0, len(test_graphs), 128):
        b_data = test_graphs[i:i+128]
        x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N)
        logits, _ = xvitalgnn_ref(x_b, e_idx_b, e_type_b, b_idx)
        test_probs_xvital.extend(torch.sigmoid(logits).cpu().numpy())
    test_probs_xvital = np.array(test_probs_xvital)

tau_xvital = 0.36
print(f"  -> X-VitalGNN Val AUROC: {roc_auc_score(val_labels, val_probs_xvital):.4f} | Val AUPRC: {average_precision_score(val_labels, val_probs_xvital):.4f} | tau = {tau_xvital:.4f}")

# =========================================================================
# ABLATION EXPERIMENTS
# =========================================================================
print("\n" + "=" * 80)
print("RUNNING FOCUSED X-VITALGNN ABLATION EXPERIMENTS")
print("=" * 80)

def train_ablation_model(topology_name, feature_mode, in_channels, num_relations, epochs=10):
    e_idx, e_type, n_rel = build_ablation_graph_topology(lookback_hours=12, num_vitals=7, topology=topology_name)
    train_g = create_graph_dataset(train_prep, train_labels, feature_mode=feature_mode)
    val_g = create_graph_dataset(val_prep, val_labels, feature_mode=feature_mode)
    test_g = create_graph_dataset(test_prep, test_labels, feature_mode=feature_mode)
    
    torch.manual_seed(RANDOM_SEED)
    model = AblationXVitalGNN(in_channels=in_channels, hidden_dim=64, num_layers=2, num_relations=n_rel, dropout=0.30)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_g))
        for i in range(0, len(train_g), 64):
            idx_b = perm[i:i+64]
            b_data = [train_g[j] for j in idx_b]
            x_b, e_idx_b, e_type_b, b_idx, y_b = collate_graphs(b_data, e_idx, e_type)
            opt.zero_grad()
            logits, _ = model(x_b, e_idx_b, e_type_b, b_idx)
            loss = criterion(logits, y_b)
            loss.backward()
            opt.step()
            
        model.eval()
        val_p = []
        with torch.no_grad():
            for i in range(0, len(val_g), 128):
                b_data = val_g[i:i+128]
                x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, e_idx, e_type)
                logits, _ = model(x_b, e_idx_b, e_type_b, b_idx)
                val_p.extend(torch.sigmoid(logits).cpu().numpy())
        val_p = np.array(val_p)
        score = roc_auc_score(val_labels, val_p) + average_precision_score(val_labels, val_p)
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs_res = []
        for i in range(0, len(val_g), 128):
            b_data = val_g[i:i+128]
            x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, e_idx, e_type)
            logits, _ = model(x_b, e_idx_b, e_type_b, b_idx)
            val_probs_res.extend(torch.sigmoid(logits).cpu().numpy())
        test_probs_res = []
        for i in range(0, len(test_g), 128):
            b_data = test_g[i:i+128]
            x_b, e_idx_b, e_type_b, b_idx, _ = collate_graphs(b_data, e_idx, e_type)
            logits, _ = model(x_b, e_idx_b, e_type_b, b_idx)
            test_probs_res.extend(torch.sigmoid(logits).cpu().numpy())
            
    val_probs_res = np.array(val_probs_res)
    test_probs_res = np.array(test_probs_res)
    tau = optimize_val_threshold(val_labels, val_probs_res, min_sens=0.70)
    
    return val_probs_res, test_probs_res, tau, model

# Ablation A: Full X-VitalGNN (Reference)
val_p_abl_full, test_p_abl_full, tau_abl_full = val_probs_xvital, test_probs_xvital, tau_xvital

# Ablation B: No Temporal Edges
print("\n[ABLATION B] Removing Temporal Edges (Cross-Vital Edges Only)...")
val_p_no_temp, test_p_no_temp, tau_no_temp, _ = train_ablation_model("no_temporal", "full", in_channels=11, num_relations=1, epochs=10)
print(f"  -> No Temporal Edges Val AUROC: {roc_auc_score(val_labels, val_p_no_temp):.4f} | Val AUPRC: {average_precision_score(val_labels, val_p_no_temp):.4f}")

# Ablation C: No Cross-Vital Edges
print("\n[ABLATION C] Removing Cross-Vital Edges (Temporal Edges Only)...")
val_p_no_cross, test_p_no_cross, tau_no_cross, _ = train_ablation_model("no_cross_vital", "full", in_channels=11, num_relations=1, epochs=10)
print(f"  -> No Cross-Vital Edges Val AUROC: {roc_auc_score(val_labels, val_p_no_cross):.4f} | Val AUPRC: {average_precision_score(val_labels, val_p_no_cross):.4f}")

# Ablation D: Single-Relation (All edge_type = 0)
val_p_abl_single, test_p_abl_single, tau_abl_single = val_probs_single, test_probs_single, tau_single

# Ablation E: No Velocity Delta Feature (10 features)
print("\n[ABLATION E] Removing Velocity Delta Feature (10 Node Features)...")
val_p_no_delta, test_p_no_delta, tau_no_delta, _ = train_ablation_model("full", "no_delta", in_channels=10, num_relations=2, epochs=10)
print(f"  -> No Velocity Delta Val AUROC: {roc_auc_score(val_labels, val_p_no_delta):.4f} | Val AUPRC: {average_precision_score(val_labels, val_p_no_delta):.4f}")

# Ablation F: No Missingness Mask Feature (10 features)
print("\n[ABLATION F] Removing Missingness Mask Feature (10 Node Features)...")
val_p_no_mask, test_p_no_mask, tau_no_mask, _ = train_ablation_model("full", "no_mask", in_channels=10, num_relations=2, epochs=10)
print(f"  -> No Mask Feature Val AUROC: {roc_auc_score(val_labels, val_p_no_mask):.4f} | Val AUPRC: {average_precision_score(val_labels, val_p_no_mask):.4f}")

# =========================================================================
# FINAL HELD-OUT TEST EVALUATIONS
# =========================================================================
print("\n" + "=" * 80)
print("COMPUTING FINAL HELD-OUT TEST EVALUATIONS & BOOTSTRAP UNCERTAINTIES")
print("=" * 80)

all_baselines = {
    'Clinical Baseline': (test_probs_logreg, tau_logreg),
    'LSTM': (test_probs_lstm, tau_lstm),
    'GRU': (test_probs_gru, tau_gru),
    'GCN': (test_probs_gcn, tau_gcn),
    'Single-Relation RGCN': (test_probs_single, tau_single),
    'X-VitalGNN': (test_probs_xvital, tau_xvital)
}

baseline_test_metrics = {}
for name, (p_test, tau) in all_baselines.items():
    preds = (p_test >= tau).astype(int)
    m = compute_cohort_metrics(test_labels, p_test, preds)
    m['threshold'] = float(tau)
    baseline_test_metrics[name] = m

df_base_res = pd.DataFrame(baseline_test_metrics).T
df_base_res = df_base_res[['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier', 'threshold', 'tp', 'tn', 'fp', 'fn']]

print("\n--- FINAL HELD-OUT TEST BASELINE COMPARISON TABLE ---")
print(df_base_res.to_string())

# Save baseline comparison files
df_base_res.to_csv(os.path.join(PROJECT_ROOT, "results", "baseline_comparison.csv"))
with open(os.path.join(PROJECT_ROOT, "results", "baseline_comparison.json"), "w") as f:
    json.dump(baseline_test_metrics, f, indent=2)

# Ablation Test Metrics
all_ablations = {
    'Full X-VitalGNN (Reference)': (test_p_abl_full, tau_abl_full),
    'No Temporal Edges': (test_p_no_temp, tau_no_temp),
    'No Cross-Vital Edges': (test_p_no_cross, tau_no_cross),
    'Single-Relation (Merged)': (test_p_abl_single, tau_abl_single),
    'No Velocity Delta Feature': (test_p_no_delta, tau_no_delta),
    'No Missingness Mask Feature': (test_p_no_mask, tau_no_mask)
}

ablation_test_metrics = {}
for name, (p_test, tau) in all_ablations.items():
    preds = (p_test >= tau).astype(int)
    m = compute_cohort_metrics(test_labels, p_test, preds)
    m['threshold'] = float(tau)
    ablation_test_metrics[name] = m

df_abl_res = pd.DataFrame(ablation_test_metrics).T
df_abl_res = df_abl_res[['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier', 'threshold', 'tp', 'tn', 'fp', 'fn']]

print("\n--- FINAL HELD-OUT TEST ABLATION STUDY TABLE ---")
print(df_abl_res.to_string())

df_abl_res.to_csv(os.path.join(PROJECT_ROOT, "results", "ablation_comparison.csv"))
with open(os.path.join(PROJECT_ROOT, "results", "ablation_comparison.json"), "w") as f:
    json.dump(ablation_test_metrics, f, indent=2)

# Paired Patient-Level Bootstrap Differences
print("\n[STEP 4] Computing Paired Patient-Level Bootstrap Differences (N = 2,000 Replicates)...")
rng = np.random.RandomState(RANDOM_SEED)
n_patients = len(test_pid_list)

pid_to_indices = {}
for idx, pid in enumerate(test_pids_arr):
    if pid not in pid_to_indices:
        pid_to_indices[pid] = []
    pid_to_indices[pid].append(idx)

paired_diffs = {
    'X-VitalGNN vs LSTM': [],
    'X-VitalGNN vs GRU': [],
    'X-VitalGNN vs GCN': [],
    'X-VitalGNN vs Single-Relation RGCN': []
}

for b in range(2000):
    sampled_pids = rng.choice(test_pid_list, size=n_patients, replace=True)
    sampled_indices = []
    for pid in sampled_pids:
        if pid in pid_to_indices:
            sampled_indices.extend(pid_to_indices[pid])
            
    b_y_true = test_labels[sampled_indices]
    if len(np.unique(b_y_true)) < 2 or np.sum(b_y_true == 1) == 0:
        continue
        
    b_p_xvital = test_probs_xvital[sampled_indices]
    b_p_lstm = test_probs_lstm[sampled_indices]
    b_p_gru = test_probs_gru[sampled_indices]
    b_p_gcn = test_probs_gcn[sampled_indices]
    b_p_single = test_probs_single[sampled_indices]
    
    auc_xvital = roc_auc_score(b_y_true, b_p_xvital)
    pr_xvital = average_precision_score(b_y_true, b_p_xvital)
    
    auc_lstm = roc_auc_score(b_y_true, b_p_lstm)
    pr_lstm = average_precision_score(b_y_true, b_p_lstm)
    
    auc_gru = roc_auc_score(b_y_true, b_p_gru)
    pr_gru = average_precision_score(b_y_true, b_p_gru)
    
    auc_gcn = roc_auc_score(b_y_true, b_p_gcn)
    pr_gcn = average_precision_score(b_y_true, b_p_gcn)
    
    auc_single = roc_auc_score(b_y_true, b_p_single)
    pr_single = average_precision_score(b_y_true, b_p_single)
    
    paired_diffs['X-VitalGNN vs LSTM'].append({
        'd_auroc': auc_xvital - auc_lstm, 'd_auprc': pr_xvital - pr_lstm
    })
    paired_diffs['X-VitalGNN vs GRU'].append({
        'd_auroc': auc_xvital - auc_gru, 'd_auprc': pr_xvital - pr_gru
    })
    paired_diffs['X-VitalGNN vs GCN'].append({
        'd_auroc': auc_xvital - auc_gcn, 'd_auprc': pr_xvital - pr_gcn
    })
    paired_diffs['X-VitalGNN vs Single-Relation RGCN'].append({
        'd_auroc': auc_xvital - auc_single, 'd_auprc': pr_xvital - pr_single
    })

print("\n--- PAIRED DIFFERENCE 95% BOOTSTRAP CONFIDENCE INTERVALS ---")
for pair_name, records in paired_diffs.items():
    df_p = pd.DataFrame(records)
    d_auc_mean = df_p['d_auroc'].mean()
    d_auc_lo = np.percentile(df_p['d_auroc'], 2.5)
    d_auc_hi = np.percentile(df_p['d_auroc'], 97.5)
    
    d_pr_mean = df_p['d_auprc'].mean()
    d_pr_lo = np.percentile(df_p['d_auprc'], 2.5)
    d_pr_hi = np.percentile(df_p['d_auprc'], 97.5)
    
    print(f"  [{pair_name}]")
    print(f"     Delta AUROC: +{d_auc_mean:.4f} [95% CI: {d_auc_lo:.4f}, {d_auc_hi:.4f}]")
    print(f"     Delta AUPRC: +{d_pr_mean:.4f} [95% CI: {d_pr_lo:.4f}, {d_pr_hi:.4f}]")

# =========================================================================
# STEP 5: Visualizations
# =========================================================================
print("\n[STEP 5] Generating Publication-Quality Figures...")
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# 1. Baseline AUROC Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 5))
models = list(baseline_test_metrics.keys())
aurocs = [baseline_test_metrics[m]['auroc'] for m in models]
colors = ['#94a3b8', '#38bdf8', '#0ea5e9', '#6366f1', '#8b5cf6', '#3b82f6']

bars = ax.bar(models, aurocs, color=colors, edgecolor='black', alpha=0.85)
ax.set_title('Baseline Model AUROC Comparison (Held-Out Test Cohort)', fontsize=13, fontweight='bold')
ax.set_ylabel('AUROC Score', fontsize=11)
ax.set_ylim([0.5, 0.85])
for b, v in zip(bars, aurocs):
    ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.4f}", ha='center', fontsize=9, fontweight='bold')
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results", "baseline_auroc_comparison.png"), dpi=300)
plt.close()

# 2. Baseline AUPRC Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 5))
auprcs = [baseline_test_metrics[m]['auprc'] for m in models]
bars = ax.bar(models, auprcs, color=colors, edgecolor='black', alpha=0.85)
ax.axhline(0.0210, color='red', linestyle='--', label='Random Prevalence Baseline (0.0210)')
ax.set_title('Baseline Model AUPRC Comparison (Held-Out Test Cohort)', fontsize=13, fontweight='bold')
ax.set_ylabel('AUPRC Score', fontsize=11)
ax.legend(loc='upper left')
ax.set_ylim([0.0, 0.10])
for b, v in zip(bars, auprcs):
    ax.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.4f}", ha='center', fontsize=9, fontweight='bold')
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results", "baseline_auprc_comparison.png"), dpi=300)
plt.close()

# 3. Baseline F1-Score Comparison Bar Chart
fig, ax = plt.subplots(figsize=(10, 5))
f1s = [baseline_test_metrics[m]['f1_score'] for m in models]
bars = ax.bar(models, f1s, color=colors, edgecolor='black', alpha=0.85)
ax.set_title('Baseline Model F1-Score Comparison at Operating Threshold (Sensitivity >= 70%)', fontsize=12, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=11)
ax.set_ylim([0.0, 0.12])
for b, v in zip(bars, f1s):
    ax.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.4f}", ha='center', fontsize=9, fontweight='bold')
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results", "baseline_f1_comparison.png"), dpi=300)
plt.close()

# 4. Ablation Study AUROC & AUPRC Comparison Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
abl_names = list(ablation_test_metrics.keys())
abl_auroc = [ablation_test_metrics[m]['auroc'] for m in abl_names]
abl_auprc = [ablation_test_metrics[m]['auprc'] for m in abl_names]
abl_colors = ['#3b82f6', '#ef4444', '#f97316', '#8b5cf6', '#10b981', '#06b6d4']

bars1 = ax1.barh(abl_names, abl_auroc, color=abl_colors, edgecolor='black', alpha=0.85)
ax1.set_title('Ablation Study: AUROC Comparison', fontsize=11, fontweight='bold')
ax1.set_xlim([0.5, 0.85])
for b, v in zip(bars1, abl_auroc):
    ax1.text(v + 0.005, b.get_y() + b.get_height()/2, f"{v:.4f}", va='center', fontsize=9, fontweight='bold')

bars2 = ax2.barh(abl_names, abl_auprc, color=abl_colors, edgecolor='black', alpha=0.85)
ax2.set_title('Ablation Study: AUPRC Comparison', fontsize=11, fontweight='bold')
ax2.set_xlim([0.0, 0.10])
for b, v in zip(bars2, abl_auprc):
    ax2.text(v + 0.002, b.get_y() + b.get_height()/2, f"{v:.4f}", va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(PROJECT_ROOT, "results", "ablation_comparison.png"), dpi=300)
plt.close()
print("  -> Saved all 4 publication-quality comparison figures in results/.")

# Verify Checkpoints have NOT been modified
hash_12h_final = compute_file_sha256(ckpt_12h_path)
hash_6h_final = compute_file_sha256(ckpt_6h_path)
assert hash_12h_final == hash_12h_initial, "FATAL: 12h Checkpoint was modified!"
assert hash_6h_final == hash_6h_initial, "FATAL: 6h Checkpoint was modified!"
print("\n[VERIFICATION] Production Checkpoints Verified Intact & Unmodified:")
print(f"  - 12h Hash: {hash_12h_final}")
print(f"  - 6h Hash:  {hash_6h_final}")

print("\n" + "=" * 80)
print("PHASE Q BASELINE & ABLATION EXPERIMENTS COMPLETE")
print("=" * 80)
