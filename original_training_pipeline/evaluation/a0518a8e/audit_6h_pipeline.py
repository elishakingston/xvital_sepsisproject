import sys
import os
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATASET_PATH = os.path.join(PROJECT_ROOT, "Dataset.csv")
CHECKPOINT_6H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")
METRICS_6H_PATH = os.path.join(PROJECT_ROOT, "results", "6h_final_metrics.json")
VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]

print("=" * 80)
print("EXECUTING PROGRAMMATIC AUDIT OF 6-HOUR X-VITALGNN PIPELINE (PHASE M.1)")
print("=" * 80)

# 1. Load Dataset.csv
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
unique_patients = len(patient_groups)

# 2. Extract 6-hour windows with stride 6
LOOKBACK_6H = 6
PREDICTION_HORIZON = 6
raw_samples_6h = []
patient_window_counts = {}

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
            
            # Anti-leakage checks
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
            patient_window_counts[pid] = patient_window_counts.get(pid, 0) + 1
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
            patient_window_counts[pid] = patient_window_counts.get(pid, 0) + 1

total_windows = len(raw_samples_6h)
pos_windows = sum(1 for s in raw_samples_6h if s['label'] == 1)
neg_windows = sum(1 for s in raw_samples_6h if s['label'] == 0)

# Window stats per patient
counts_arr = np.array(list(patient_window_counts.values()))
min_w = counts_arr.min()
max_w = counts_arr.max()
mean_w = counts_arr.mean()

print("\n--- TASK 1: DATASET GENERATION AUDIT ---")
print(f"Total Unique Patients:  {unique_patients:,}")
print(f"Total 6-Hour Windows:    {total_windows:,} (Expected: 74,477)")
print(f"  - Positive Windows:    {pos_windows:,} (Expected: 749)")
print(f"  - Negative Windows:    {neg_windows:,} (Expected: 73,728)")
print(f"  - Windows per Patient: min={min_w}, max={max_w}, mean={mean_w:.2f}")

assert total_windows == 74477, f"Total windows mismatch: {total_windows}"
assert pos_windows == 749, f"Positive windows mismatch: {pos_windows}"
assert neg_windows == 73728, f"Negative windows mismatch: {neg_windows}"
print(">>> TASK 1 AUDIT: PASSED (Exact numerical match with reference 74,477 windows)")

# 3. Patient Stratified Split Audit
patient_status = {}
for s in raw_samples_6h:
    patient_status[s['patient_id']] = max(patient_status.get(s['patient_id'], 0), s['label'])

pids = np.array(list(patient_status.keys()))
labels = np.array([patient_status[pid] for pid in pids])

train_pids, temp_pids, _, temp_labels = train_test_split(
    pids, labels, test_size=0.30, random_state=42, stratify=labels
)
val_pids, test_pids, _, _ = train_test_split(
    temp_pids, temp_labels, test_size=0.50, random_state=42, stratify=temp_labels
)

train_pid_set = set(train_pids)
val_pid_set = set(val_pids)
test_pid_set = set(test_pids)

print("\n--- TASK 2: PATIENT-LEVEL SPLIT AUDIT ---")
print(f"Train Patients: {len(train_pid_set):,} (Expected: 9,404)")
print(f"Val Patients:   {len(val_pid_set):,} (Expected: 2,015)")
print(f"Test Patients:  {len(test_pid_set):,} (Expected: 2,016)")

assert len(train_pid_set) == 9404
assert len(val_pid_set) == 2015
assert len(test_pid_set) == 2016
assert len(train_pid_set.intersection(val_pid_set)) == 0
assert len(train_pid_set.intersection(test_pid_set)) == 0
assert len(val_pid_set.intersection(test_pid_set)) == 0

train_samples = [s for s in raw_samples_6h if s['patient_id'] in train_pid_set]
val_samples = [s for s in raw_samples_6h if s['patient_id'] in val_pid_set]
test_samples = [s for s in raw_samples_6h if s['patient_id'] in test_pid_set]

train_pos = sum(1 for s in train_samples if s['label'] == 1)
val_pos = sum(1 for s in val_samples if s['label'] == 1)
test_pos = sum(1 for s in test_samples if s['label'] == 1)

print(f"Train Windows: {len(train_samples):,} (Pos={train_pos}) (Expected: 52,279)")
print(f"Val Windows:   {len(val_samples):,} (Pos={val_pos}) (Expected: 11,086, Pos=127)")
print(f"Test Windows:  {len(test_samples):,} (Pos={test_pos}) (Expected: 11,112, Pos=128)")

assert len(train_samples) == 52279
assert len(val_samples) == 11086
assert len(test_samples) == 11112
assert val_pos == 127
assert test_pos == 128
print(">>> TASK 2 & 3 AUDIT: PASSED (Exact match with reference splits and positive window distribution)")

# 4. Audit Checkpoint
print("\n--- TASK 8: MODEL CHECKPOINT AUDIT ---")
assert os.path.exists(CHECKPOINT_6H_PATH), f"Checkpoint missing at {CHECKPOINT_6H_PATH}"
ckpt = torch.load(CHECKPOINT_6H_PATH, map_location='cpu', weights_only=False)

print("Checkpoint Keys:", list(ckpt.keys()))
print("Model Config:", ckpt['model_config'])
print("Graph Config:", ckpt['graph_config'])
print("Threshold:", ckpt['decision_threshold'])
print("Validation Performance:", ckpt['validation_performance'])

assert ckpt['model_config']['in_channels'] == 11
assert ckpt['model_config']['hidden_dim'] == 64
assert ckpt['model_config']['num_layers'] == 2
assert ckpt['model_config']['dropout'] == 0.30
assert ckpt['graph_config']['num_nodes'] == 42
assert ckpt['graph_config']['num_undirected_edges'] == 161
assert ckpt['graph_config']['num_directed_edges'] == 322
assert ckpt['decision_threshold'] == 0.30
print(">>> TASK 8 AUDIT: PASSED (Checkpoint internally consistent and valid)")

# 5. Audit Test Metrics
print("\n--- TASK 10: TEST METRIC INTEGRITY AUDIT ---")
with open(METRICS_6H_PATH, "r") as f:
    metrics = json.load(f)

test_eval = metrics['final_test_evaluation']
cm = test_eval['confusion_matrix']
tp = cm['tp']
tn = cm['tn']
fp = cm['fp']
fn = cm['fn']

calc_sens = tp / (tp + fn)
calc_spec = tn / (tn + fp)
calc_prec = tp / (tp + fp)
calc_acc = (tp + tn) / (tp + tn + fp + fn)
calc_f1 = 2 * (calc_prec * calc_sens) / (calc_prec + calc_sens)

print(f"Reported Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Calculated vs Reported Sensitivity: {calc_sens:.6f} vs {test_eval['sensitivity']:.6f}")
print(f"Calculated vs Reported Specificity: {calc_spec:.6f} vs {test_eval['specificity']:.6f}")
print(f"Calculated vs Reported Precision:   {calc_prec:.6f} vs {test_eval['precision']:.6f}")
print(f"Calculated vs Reported Accuracy:    {calc_acc:.6f} vs {test_eval['accuracy']:.6f}")
print(f"Calculated vs Reported F1-Score:    {calc_f1:.6f} vs {test_eval['f1_score']:.6f}")

assert np.isclose(calc_sens, test_eval['sensitivity'], atol=1e-5)
assert np.isclose(calc_spec, test_eval['specificity'], atol=1e-5)
assert np.isclose(calc_prec, test_eval['precision'], atol=1e-5)
assert np.isclose(calc_acc, test_eval['accuracy'], atol=1e-5)
assert np.isclose(calc_f1, test_eval['f1_score'], atol=1e-5)
print(">>> TASK 10 AUDIT: PASSED (Mathematical equations exact)")

print("\n" + "=" * 80)
print("ALL PROGRAMMATIC AUDIT TASKS PASSED (100% METHODOLOGICALLY CONSISTENT)")
print("=" * 80)
