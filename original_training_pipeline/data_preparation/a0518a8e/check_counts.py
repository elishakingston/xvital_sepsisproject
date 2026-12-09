import sys
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
DATASET_PATH = os.path.join(PROJECT_ROOT, "Dataset.csv")
VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]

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

LOOKBACK_6H = 6
PREDICTION_HORIZON = 6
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

print("Total raw_samples_6h:", len(raw_samples_6h))
pos_samples = [s for s in raw_samples_6h if s['label'] == 1]
neg_samples = [s for s in raw_samples_6h if s['label'] == 0]
print("Positives:", len(pos_samples))
print("Negatives:", len(neg_samples))

# Check unique patients in raw_samples_6h
pids_in_samples = set(s['patient_id'] for s in raw_samples_6h)
print("Unique patients in raw_samples_6h:", len(pids_in_samples))

# Check patient-stratified split on pids_in_samples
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

print(f"Train Patients: {len(train_pids)}, Val Patients: {len(val_pids)}, Test Patients: {len(test_pids)}")

train_samples = [s for s in raw_samples_6h if s['patient_id'] in set(train_pids)]
val_samples = [s for s in raw_samples_6h if s['patient_id'] in set(val_pids)]
test_samples = [s for s in raw_samples_6h if s['patient_id'] in set(test_pids)]

print(f"Train Windows: {len(train_samples)} (Pos: {sum(1 for s in train_samples if s['label']==1)})")
print(f"Val Windows: {len(val_samples)} (Pos: {sum(1 for s in val_samples if s['label']==1)})")
print(f"Test Windows: {len(test_samples)} (Pos: {sum(1 for s in test_samples if s['label']==1)})")
print(f"Total: {len(train_samples) + len(val_samples) + len(test_samples)}")
