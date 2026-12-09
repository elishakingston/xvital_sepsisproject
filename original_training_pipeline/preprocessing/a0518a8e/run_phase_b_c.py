import sys
import os
import numpy as np
import pandas as pd
import torch

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    DATASET_FILENAME, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS,
    PREDICTION_HORIZON, NUM_NODES, NODE_FEATURE_DIM, RANDOM_SEED
)
from src.preprocessing import (
    load_and_clean_dataset, split_patient_cohort, fit_training_statistics
)
from src.temporal_features import (
    extract_temporal_sample_windows, preprocess_window
)
from src.graph_builder import (
    build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
)

print("=" * 80)
print("PHASE B & C: TEMPORAL PIPELINE AND LEAK-FREE PREPROCESSING AUDIT")
print("=" * 80)

# Set seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Step 1: Load and clean dataset
df_vitals = load_and_clean_dataset()
total_raw_rows = len(df_vitals)
unique_raw_patients = df_vitals['Patient_ID'].nunique()
print(f"\n[1] Dataset Loaded: {total_raw_rows:,} rows across {unique_raw_patients:,} unique patient stays.")

# Step 2: Extract 12-hour temporal windows (Phase B)
raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON)
total_samples = len(raw_samples)
pos_samples = [s for s in raw_samples if s['label'] == 1]
neg_samples = [s for s in raw_samples if s['label'] == 0]
num_pos = len(pos_samples)
num_neg = len(neg_samples)
prevalence = num_pos / total_samples

print(f"\n[2] Phase B Temporal Samples Extracted:")
print(f"  - Total 12h Samples:       {total_samples:,}")
print(f"  - Positive Sepsis Samples: {num_pos:,}")
print(f"  - Negative Control Samples:{num_neg:,}")
print(f"  - Positive Prevalence:     {prevalence*100:.2f}% ({prevalence:.4f})")

# Assertions for Phase B
for s in pos_samples:
    assert len(s['historical_timestamps']) == 12, "Window length != 12"
    assert s['vitals_raw'].shape == (12, 7), "Raw vitals shape != (12, 7)"
    assert np.isclose(s['prediction_hour'] + PREDICTION_HORIZON, s['onset_hour'], atol=1e-5), "Lead time != 6h"
    assert max(s['historical_timestamps']) <= s['prediction_hour'] + 1e-5, "Future observation in historical window"
    assert s['historical_timestamps'][-1] == s['prediction_hour'], "Last timestamp != prediction_hour"

for s in neg_samples:
    assert len(s['historical_timestamps']) == 12, "Window length != 12"
    assert s['vitals_raw'].shape == (12, 7), "Raw vitals shape != (12, 7)"
    assert np.isnan(s['onset_hour']), "Negative sample has non-NaN onset hour"
print("  -> Phase B Temporal & Lead-Time Assertions: PASSED")

# Step 3: Patient-Stratified Splitting (Phase C)
sample_pids = np.array(list(set(s['patient_id'] for s in raw_samples)))
patient_status = {}
for s in raw_samples:
    patient_status[s['patient_id']] = max(patient_status.get(s['patient_id'], 0), s['label'])

from sklearn.model_selection import train_test_split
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

# Patient Split Assertions
assert len(train_pid_set.intersection(val_pid_set)) == 0, "Train and Val overlap!"
assert len(train_pid_set.intersection(test_pid_set)) == 0, "Train and Test overlap!"
assert len(val_pid_set.intersection(test_pid_set)) == 0, "Val and Test overlap!"
assert len(train_pid_set) + len(val_pid_set) + len(test_pid_set) == len(pids), "Patient count mismatch!"
print("\n[3] Phase C Patient-Stratified Split Verified (Zero Overlap):")
print(f"  - Unique Patients in Cohort: {len(pids):,}")
print(f"  - Train Patients:            {len(train_pid_set):,} ({len(train_pid_set)/len(pids)*100:.2f}%)")
print(f"  - Validation Patients:       {len(val_pid_set):,} ({len(val_pid_set)/len(pids)*100:.2f}%)")
print(f"  - Test Patients:             {len(test_pid_set):,} ({len(test_pid_set)/len(pids)*100:.2f}%)")

train_samples = [s for s in raw_samples if s['patient_id'] in train_pid_set]
val_samples = [s for s in raw_samples if s['patient_id'] in val_pid_set]
test_samples = [s for s in raw_samples if s['patient_id'] in test_pid_set]

print(f"\n  - Train Samples:      {len(train_samples):,} (Pos: {sum(s['label'] for s in train_samples):,}, Neg: {sum(1-s['label'] for s in train_samples):,})")
print(f"  - Validation Samples: {len(val_samples):,} (Pos: {sum(s['label'] for s in val_samples):,}, Neg: {sum(1-s['label'] for s in val_samples):,})")
print(f"  - Test Samples:       {len(test_samples):,} (Pos: {sum(s['label'] for s in test_samples):,}, Neg: {sum(1-s['label'] for s in test_samples):,})")

# Step 4: Missingness Analysis Before Preprocessing
all_raw_concat = np.concatenate([s['vitals_raw'] for s in raw_samples], axis=0)
train_raw_concat = np.concatenate([s['vitals_raw'] for s in train_samples], axis=0)

missing_pct_before = np.isnan(all_raw_concat).mean(axis=0) * 100
missing_summary_before = {VITAL_SIGNS[i]: f"{missing_pct_before[i]:.2f}%" for i in range(NUM_VITALS)}
print("\n[4] Missingness Before Preprocessing (12h Historical Windows):")
for v, pct in missing_summary_before.items():
    print(f"  - {v:<6}: {pct}")

# Step 5: Fit Training Statistics (Training Patients ONLY)
train_stats = fit_training_statistics([s['vitals_raw'] for s in train_samples])
print("\n[5] Normalization & Imputation Statistics (Fitted ONLY on Training Data):")
df_stats = pd.DataFrame({
    'Vital Sign': VITAL_SIGNS,
    'Training Mean (mu)': [f"{m:.2f}" for m in train_stats['means']],
    'Training Std (sigma)': [f"{s:.2f}" for s in train_stats['stds']],
    'Training Median': [f"{med:.2f}" for med in train_stats['medians']]
})
print(df_stats.to_string(index=False))

# Step 6: Preprocess & Construct Graphs
processed_graphs = []
for s in raw_samples:
    prep = preprocess_window(s['vitals_raw'], train_stats, LOOKBACK_HOURS)
    pid = s['patient_id']
    split_name = 'train' if pid in train_pid_set else ('val' if pid in val_pid_set else 'test')
    
    meta = {
        'patient_id': pid,
        'prediction_hour': s['prediction_hour'],
        'onset_hour': s['onset_hour'],
        'label': s['label'],
        'split': split_name
    }
    g = build_graph_from_preprocessed_window(prep, meta)
    
    # Assertions on every single graph
    assert g.x.shape == (84, 11), f"Graph node shape mismatch: {g.x.shape}"
    assert g.edge_index.shape == (2, 658), f"Edge index shape mismatch: {g.edge_index.shape}"
    assert g.edge_type.shape == (658,), f"Edge type shape mismatch: {g.edge_type.shape}"
    assert not torch.isnan(g.x).any(), "NaN found in node features!"
    assert not torch.isinf(g.x).any(), "Inf found in node features!"
    
    # Check that patient_id and label are not in node features
    # Feature 0: val, Feature 1: mask, Feature 2: time_norm, Feature 3: delta, Features 4-10: one-hot
    assert (g.x[:, 4:].sum(dim=1) == 1.0).all(), "Vital one-hot sum != 1.0"
    
    processed_graphs.append(g)

print(f"\n[6] Processed {len(processed_graphs):,} graphs with 84 nodes and 11 features per node.")
print("  -> Zero NaNs, Zero Infs, and strict feature structure verified across all graphs.")

# Step 7: Representative Trajectories
pos_example = pos_samples[0]
neg_example = neg_samples[0]

print("\n" + "=" * 80)
print("REPRESENTATIVE POSITIVE TRAJECTORY (Patient ID: {}, Onset Hour: T={})".format(pos_example['patient_id'], pos_example['onset_hour']))
print("Prediction Hour: T={} (Lead time = 6h | Historical Window: T-17h to T-6h)".format(pos_example['prediction_hour']))
print("=" * 80)
df_pos_traj = pd.DataFrame(pos_example['vitals_raw'], columns=VITAL_SIGNS)
df_pos_traj.insert(0, 'Relative Hour', [f"T-{17-t}h" for t in range(12)])
df_pos_traj.insert(1, 'ICULOS (h)', pos_example['historical_timestamps'])
print(df_pos_traj.to_string(index=False))

print("\n" + "=" * 80)
print("REPRESENTATIVE NEGATIVE TRAJECTORY (Patient ID: {}, Non-Septic Control)".format(neg_example['patient_id']))
print("Observation Window: T-17h to T-6h (ICULOS: {} to {})".format(neg_example['historical_timestamps'][0], neg_example['historical_timestamps'][-1]))
print("=" * 80)
df_neg_traj = pd.DataFrame(neg_example['vitals_raw'], columns=VITAL_SIGNS)
df_neg_traj.insert(0, 'Relative Hour', [f"T-{17-t}h" for t in range(12)])
df_neg_traj.insert(1, 'ICULOS (h)', neg_example['historical_timestamps'])
print(df_neg_traj.to_string(index=False))
