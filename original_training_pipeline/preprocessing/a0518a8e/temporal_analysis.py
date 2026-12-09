import pandas as pd
import numpy as np

# 1. Load dataset
df_raw = pd.read_csv(r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv")

# 2. Remove ONLY the single incomplete trailing row (where Patient_ID / SepsisLabel is NaN)
df = df_raw.dropna(subset=['Patient_ID', 'SepsisLabel']).copy()
df['Patient_ID'] = df['Patient_ID'].astype(int)
df['SepsisLabel'] = df['SepsisLabel'].astype(int)

print(f"Clean in-memory rows: {len(df):,}")
print(f"Clean in-memory patients: {df['Patient_ID'].nunique():,}")

# 4. Vital signs list
vitals = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']

# 8 & 9. Verify ICULOS temporal ordering and gaps per patient
patients = df['Patient_ID'].unique()

iculos_strictly_increasing = 0
iculos_gaps_count = 0
iculos_gap_patients = []
non_monotonic_label_patients = []
admission_sepsis_patients = [] # first label = 1 at ICULOS min / step 0

sepsis_patients_onset_iculos = {}
sepsis_patients_onset_step = {} # 0-indexed step in recording
sepsis_patients_pre_onset_hours = {} # hours strictly before onset

obs_before_onset_total = 0
obs_after_or_at_onset_total = 0

non_sepsis_patients_count = 0
sepsis_patients_count = 0

pt_recording_lengths = []
pt_vital_missing_pcts = {v: [] for v in vitals}
pt_vital_available_counts = {v: [] for v in vitals}

for pid, group in df.groupby('Patient_ID', sort=False):
    # Sort chronologically by ICULOS / Hour
    group_sorted = group.sort_values(by=['ICULOS', 'Hour']).reset_index(drop=True)
    
    # Check if ICULOS is strictly increasing by 1
    iculos_vals = group_sorted['ICULOS'].values
    diffs = np.diff(iculos_vals)
    if (diffs > 0).all():
        iculos_strictly_increasing += 1
    if not np.allclose(diffs, 1.0):
        iculos_gaps_count += 1
        iculos_gap_patients.append((pid, diffs))
        
    labels = group_sorted['SepsisLabel'].values
    num_rows = len(group_sorted)
    pt_recording_lengths.append(num_rows)
    
    # Missingness for this patient
    for v in vitals:
        avail = group_sorted[v].notna().sum()
        pt_vital_available_counts[v].append(avail)
        pt_vital_missing_pcts[v].append((num_rows - avail) / num_rows * 100.0)
    
    if np.all(labels == 0):
        non_sepsis_patients_count += 1
        obs_before_onset_total += num_rows
    else:
        sepsis_patients_count += 1
        # Find first onset index
        onset_idx = np.where(labels == 1)[0][0]
        onset_iculos = iculos_vals[onset_idx]
        
        # Check label consistency: once 1, does it stay 1?
        # Non-monotonic if any label after onset_idx is 0
        if not np.all(labels[onset_idx:] == 1):
            non_monotonic_label_patients.append(pid)
            
        # Check if first label = 1 occurs at admission (onset_idx == 0)
        if onset_idx == 0:
            admission_sepsis_patients.append((pid, onset_iculos))
            
        sepsis_patients_onset_iculos[pid] = onset_iculos
        sepsis_patients_onset_step[pid] = onset_idx # number of rows before onset
        sepsis_patients_pre_onset_hours[pid] = onset_idx # since each row is 1 hour
        
        obs_before_onset_total += onset_idx
        obs_after_or_at_onset_total += (num_rows - onset_idx)

print("\n--- TEMPORAL & ICULOS CONSISTENCY ---")
print(f"Total patients: {len(patients):,}")
print(f"Patients with strictly increasing ICULOS: {iculos_strictly_increasing:,} ({iculos_strictly_increasing/len(patients)*100:.2f}%)")
print(f"Patients with ICULOS step != 1 (gaps): {iculos_gaps_count:,}")
if iculos_gaps_count > 0:
    print(f"Sample gap patients: {iculos_gap_patients[:5]}")

print("\n--- LABEL CONSISTENCY ---")
print(f"Non-sepsis patients (Never develop sepsis): {non_sepsis_patients_count:,} ({non_sepsis_patients_count/len(patients)*100:.2f}%)")
print(f"Sepsis patients (Develop sepsis): {sepsis_patients_count:,} ({sepsis_patients_count/len(patients)*100:.2f}%)")
print(f"Patients with non-monotonic SepsisLabel (0 -> 1 -> 0): {len(non_monotonic_label_patients)}")
if len(non_monotonic_label_patients) > 0:
    print(f"Sample non-monotonic patients: {non_monotonic_label_patients[:5]}")
print(f"Patients with sepsis at admission (onset at step 0 / first recorded hour): {len(admission_sepsis_patients)}")
if len(admission_sepsis_patients) > 0:
    print(f"Sample admission sepsis patients: {admission_sepsis_patients[:5]}")

print(f"\nTotal observations before sepsis onset (or full stay for non-sepsis): {obs_before_onset_total:,}")
print(f"Total observations after/at sepsis onset: {obs_after_or_at_onset_total:,}")
print(f"Sum of observations: {obs_before_onset_total + obs_after_or_at_onset_total:,} vs {len(df):,}")

# Onset statistics
onset_hours = pd.Series(sepsis_patients_onset_iculos)
pre_onset_hours = pd.Series(sepsis_patients_pre_onset_hours)

print("\n--- SEPSIS ONSET ICULOS STATISTICS ---")
print(f"Min onset ICULOS: {onset_hours.min()}")
print(f"Max onset ICULOS: {onset_hours.max()}")
print(f"Median onset ICULOS: {onset_hours.median()}")
print(f"Mean onset ICULOS: {onset_hours.mean():.2f}")
print(f"25th percentile onset ICULOS: {onset_hours.quantile(0.25)}")
print(f"75th percentile onset ICULOS: {onset_hours.quantile(0.75)}")

print("\n--- PRE-ONSET DATA AVAILABILITY (Observation count before SepsisLabel=1) ---")
print(f"Min pre-onset hours: {pre_onset_hours.min()}")
print(f"Max pre-onset hours: {pre_onset_hours.max()}")
print(f"Median pre-onset hours: {pre_onset_hours.median()}")
print(f"Mean pre-onset hours: {pre_onset_hours.mean():.2f}")
print(f"25th percentile: {pre_onset_hours.quantile(0.25)}")
print(f"75th percentile: {pre_onset_hours.quantile(0.75)}")

pts_less_6h = (pre_onset_hours < 6).sum()
pts_ge_6h = (pre_onset_hours >= 6).sum()
pts_ge_12h = (pre_onset_hours >= 12).sum()
pts_ge_24h = (pre_onset_hours >= 24).sum()

print(f"Patients with < 6 hours before onset: {pts_less_6h:,} ({pts_less_6h/sepsis_patients_count*100:.2f}%)")
print(f"Patients with >= 6 hours before onset: {pts_ge_6h:,} ({pts_ge_6h/sepsis_patients_count*100:.2f}%)")
print(f"Patients with >= 12 hours before onset: {pts_ge_12h:,} ({pts_ge_12h/sepsis_patients_count*100:.2f}%)")
print(f"Patients with >= 24 hours before onset: {pts_ge_24h:,} ({pts_ge_24h/sepsis_patients_count*100:.2f}%)")

print("\n--- VITAL SIGNS MISSINGNESS ANALYSIS (7 Vitals) ---")
for v in vitals:
    overall_missing = (df[v].isna().sum() / len(df)) * 100
    pt_miss = pd.Series(pt_vital_missing_pcts[v])
    pt_avail = pd.Series(pt_vital_available_counts[v])
    print(f"Vital: {v}")
    print(f"  Overall missing: {overall_missing:.2f}% ({df[v].isna().sum():,}/{len(df):,})")
    print(f"  Per-patient missing %: Mean={pt_miss.mean():.2f}%, Median={pt_miss.median():.2f}%, Min={pt_miss.min():.2f}%, Max={pt_miss.max():.2f}%, Q25={pt_miss.quantile(0.25):.2f}%, Q75={pt_miss.quantile(0.75):.2f}%")
    print(f"  Per-patient available count: Min={pt_avail.min()}, Median={pt_avail.median()}, Max={pt_avail.max()}, Mean={pt_avail.mean():.2f}")
