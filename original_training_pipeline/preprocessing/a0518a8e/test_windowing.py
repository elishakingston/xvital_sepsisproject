import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load dataset & clean
df_raw = pd.read_csv(r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv")
trailing_mask = (
    df_raw['Patient_ID'].isna() & 
    df_raw['ICULOS'].isna() & 
    df_raw['Age'].isna() & 
    df_raw['Gender'].isna() & 
    df_raw['SepsisLabel'].isna()
)
df = df_raw[~trailing_mask].copy()
df['Patient_ID'] = df['Patient_ID'].astype(int)
df['SepsisLabel'] = df['SepsisLabel'].astype(int)

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
REQUIRED_COLS = ["Patient_ID", "ICULOS", "SepsisLabel"] + VITAL_SIGNS
df_vitals = df[REQUIRED_COLS].sort_values(by=["Patient_ID", "ICULOS"]).reset_index(drop=True)

LOOKBACK_HOURS = 6
PREDICTION_HORIZON = 6

# 2. Patient onset analysis and temporal window extraction
# For each patient, determine sepsis onset
patient_onsets = {}
patient_is_septic = {}

for pid, group in df_vitals.groupby("Patient_ID", sort=False):
    pos_idx = np.where(group["SepsisLabel"].values == 1)[0]
    if len(pos_idx) > 0:
        first_pos_step = pos_idx[0]
        onset_iculos = group["ICULOS"].values[first_pos_step]
        patient_onsets[pid] = onset_iculos
        patient_is_septic[pid] = 1
    else:
        patient_onsets[pid] = np.nan
        patient_is_septic[pid] = 0

print(f"Total Patients: {len(patient_is_septic):,}")
print(f"Septic Patients: {sum(patient_is_septic.values()):,}")
print(f"Non-Septic Patients: {len(patient_is_septic) - sum(patient_is_septic.values()):,}")

# Let's see how many positive windows are valid:
# For a positive patient with onset at T (in ICULOS):
# Prediction point is T - 6.
# Window is [T - 11, T - 6] (length = 6 hours).
# Therefore, patient must have observations starting at or before T - 11.
# Since ICULOS starts at 1, T must be >= 12 (or onset step >= 11 in 0-indexed rows).
pos_samples = []
neg_samples = []

# Group dataframe by patient for fast indexing
patient_groups = {pid: grp.reset_index(drop=True) for pid, grp in df_vitals.groupby("Patient_ID", sort=False)}

for pid, group in patient_groups.items():
    iculos = group["ICULOS"].values
    labels = group["SepsisLabel"].values
    vitals_matrix = group[VITAL_SIGNS].values # shape (N, 7)
    
    onset_iculos = patient_onsets[pid]
    
    if patient_is_septic[pid] == 1:
        # Sepsis patient
        # Find row index corresponding to onset
        onset_row = np.where(labels == 1)[0][0]
        # Target prediction row is onset_row - PREDICTION_HORIZON
        pred_row = onset_row - PREDICTION_HORIZON
        
        # We need LOOKBACK_HOURS before and including pred_row:
        # window rows: [pred_row - LOOKBACK_HOURS + 1 : pred_row + 1]
        start_row = pred_row - LOOKBACK_HOURS + 1
        
        if start_row >= 0:
            window_vitals = vitals_matrix[start_row : pred_row + 1]
            window_iculos = iculos[start_row : pred_row + 1]
            pred_iculos = iculos[pred_row]
            
            sample = {
                "patient_id": pid,
                "prediction_hour": float(pred_iculos),
                "onset_hour": float(onset_iculos),
                "label": 1,
                "historical_timestamps": window_iculos.tolist(),
                "vitals_raw": window_vitals.copy(),
            }
            pos_samples.append(sample)
    else:
        # Non-sepsis patient
        # Extract valid negative windows.
        # To avoid temporal bias while capturing representative physiological trajectories:
        # We can extract non-overlapping 6-hour windows from each negative patient.
        # Length of stay is N rows. We can extract windows [i : i + 6]
        N = len(group)
        # Extract non-overlapping windows of length 6
        for start_row in range(0, N - LOOKBACK_HOURS + 1, LOOKBACK_HOURS):
            end_row = start_row + LOOKBACK_HOURS - 1
            pred_row = end_row
            window_vitals = vitals_matrix[start_row : pred_row + 1]
            window_iculos = iculos[start_row : pred_row + 1]
            pred_iculos = iculos[pred_row]
            
            sample = {
                "patient_id": pid,
                "prediction_hour": float(pred_iculos),
                "onset_hour": np.nan,
                "label": 0,
                "historical_timestamps": window_iculos.tolist(),
                "vitals_raw": window_vitals.copy(),
            }
            neg_samples.append(sample)

print(f"\nPositive temporal samples extracted (H=6, W=6): {len(pos_samples):,}")
print(f"Negative temporal samples extracted (H=6, W=6, stride=6): {len(neg_samples):,}")
print(f"Total temporal samples: {len(pos_samples) + len(neg_samples):,}")

# Let's inspect unique patients in samples:
pos_pids = set(s['patient_id'] for s in pos_samples)
neg_pids = set(s['patient_id'] for s in neg_samples)
all_sample_pids = list(pos_pids.union(neg_pids))
print(f"Unique patients with valid windows: {len(all_sample_pids):,} (Pos: {len(pos_pids):,}, Neg: {len(neg_pids):,})")

# Let's test patient-level train/val/test splitting to prevent patient leakage
# Patient status dict for stratification
pid_status = {pid: (1 if pid in pos_pids else 0) for pid in all_sample_pids}
pids_array = np.array(list(pid_status.keys()))
labels_array = np.array(list(pid_status.values()))

train_pids, temp_pids, train_y, temp_y = train_test_split(
    pids_array, labels_array, test_size=0.30, random_state=42, stratify=labels_array
)
val_pids, test_pids, val_y, test_y = train_test_split(
    temp_pids, temp_y, test_size=0.50, random_state=42, stratify=temp_y
)

train_pid_set = set(train_pids)
val_pid_set = set(val_pids)
test_pid_set = set(test_pids)

print(f"Split sizes: Train={len(train_pids):,} ({len(train_pids)/len(pids_array)*100:.1f}%), Val={len(val_pids):,} ({len(val_pids)/len(pids_array)*100:.1f}%), Test={len(test_pids):,} ({len(test_pids)/len(pids_array)*100:.1f}%)")

# All samples list
all_samples = pos_samples + neg_samples

# Calculate missingness across all extracted sample windows
total_entries_per_vital = len(all_samples) * LOOKBACK_HOURS
vital_missing_counts = {v: 0 for v in VITAL_SIGNS}
for s in all_samples:
    mat = s['vitals_raw']
    for v_idx, v in enumerate(VITAL_SIGNS):
        vital_missing_counts[v] += np.isnan(mat[:, v_idx]).sum()

print("\n--- Missingness in Extracted Temporal Windows ---")
for v in VITAL_SIGNS:
    miss_cnt = vital_missing_counts[v]
    miss_pct = (miss_cnt / total_entries_per_vital) * 100
    print(f"  {v:8s}: Missing = {miss_cnt:,} / {total_entries_per_vital:,} ({miss_pct:.2f}%)")

# Compute training statistics strictly from train_pids
train_vitals_list = [s['vitals_raw'] for s in all_samples if s['patient_id'] in train_pid_set]
train_vitals_concat = np.concatenate(train_vitals_list, axis=0) # shape (N_train * 6, 7)

train_means = np.nanmean(train_vitals_concat, axis=0)
train_stds = np.nanstd(train_vitals_concat, axis=0)
train_medians = np.nanmedian(train_vitals_concat, axis=0)

# Replace zero std with 1.0 if any
train_stds = np.where(train_stds == 0, 1.0, train_stds)

print("\n--- Training-Set Preprocessing Statistics ---")
for idx, v in enumerate(VITAL_SIGNS):
    print(f"  {v:8s}: Mean = {train_means[idx]:.2f}, Std = {train_stds[idx]:.2f}, Median = {train_medians[idx]:.2f}")

# Process all samples using training statistics
for s in all_samples:
    raw = s['vitals_raw'] # shape (6, 7)
    mask = (~np.isnan(raw)).astype(np.float32) # 1 if observed, 0 if missing
    
    # Forward-fill along time dimension, then back-fill, then impute with training median
    df_temp = pd.DataFrame(raw, columns=VITAL_SIGNS)
    df_temp = df_temp.ffill().bfill()
    # If still NaN (e.g. vital completely unmeasured in this 6h window), fill with train_medians
    for idx, v in enumerate(VITAL_SIGNS):
        df_temp[v] = df_temp[v].fillna(train_medians[idx])
        
    imputed_vals = df_temp.values
    # Standardize using training mean and std
    norm_vals = (imputed_vals - train_means) / train_stds
    
    s['vitals_imputed'] = imputed_vals.astype(np.float32)
    s['vitals_normalized'] = norm_vals.astype(np.float32)
    s['missing_mask'] = mask
    
    # Assign split
    if s['patient_id'] in train_pid_set:
        s['split'] = 'train'
    elif s['patient_id'] in val_pid_set:
        s['split'] = 'val'
    else:
        s['split'] = 'test'

print(f"\nSamples processed successfully: {len(all_samples):,}")
print(f"Train samples: {sum(1 for s in all_samples if s['split'] == 'train'):,}")
print(f"Val samples:   {sum(1 for s in all_samples if s['split'] == 'val'):,}")
print(f"Test samples:  {sum(1 for s in all_samples if s['split'] == 'test'):,}")
