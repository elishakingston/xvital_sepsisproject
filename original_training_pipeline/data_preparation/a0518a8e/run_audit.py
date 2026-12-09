import pandas as pd
import numpy as np

df = pd.read_csv(r'c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv')

# Clean last NaN patient row for patient-level calculations
df_clean = df.dropna(subset=['Patient_ID', 'SepsisLabel'])

pt_sizes = df_clean.groupby('Patient_ID').size()
pt_max_label = df_clean.groupby('Patient_ID')['SepsisLabel'].max()
pt_iculos_max = df_clean.groupby('Patient_ID')['ICULOS'].max()
pt_iculos_min = df_clean.groupby('Patient_ID')['ICULOS'].min()

print('=== PATIENT RECORDING LENGTH STATS (Rows / Hours per patient) ===')
print(f'Min recording length: {pt_sizes.min()} hours')
print(f'Max recording length: {pt_sizes.max()} hours')
print(f'Mean recording length: {pt_sizes.mean():.2f} hours')
print(f'Median recording length: {pt_sizes.median():.1f} hours')
print(f'25th percentile: {pt_sizes.quantile(0.25):.1f} hours')
print(f'75th percentile: {pt_sizes.quantile(0.75):.1f} hours')
print(f'Std dev: {pt_sizes.std():.2f} hours')

print('\n=== ICULOS STATS (Patient level max ICULOS) ===')
print(f'Min max-ICULOS: {pt_iculos_max.min()}')
print(f'Max max-ICULOS: {pt_iculos_max.max()}')
print(f'Mean max-ICULOS: {pt_iculos_max.mean():.2f}')

print('\n=== CLASS DISTRIBUTION ===')
total_pts = len(pt_max_label)
pos_pts = int((pt_max_label == 1).sum())
neg_pts = int((pt_max_label == 0).sum())
print(f'Total Patients: {total_pts:,}')
print(f'Positive Sepsis Patients: {pos_pts:,} ({pos_pts/total_pts*100:.2f}%)')
print(f'Negative Patients: {neg_pts:,} ({neg_pts/total_pts*100:.2f}%)')
print(f'Patient Class Ratio (Neg:Pos): {neg_pts/pos_pts:.2f} : 1 ({pos_pts/total_pts*100:.2f}% positive)')

total_obs = len(df_clean)
pos_obs = int((df_clean['SepsisLabel'] == 1).sum())
neg_obs = int((df_clean['SepsisLabel'] == 0).sum())
print(f'\nTotal Observations (clean): {total_obs:,}')
print(f'Total Observations (raw): {len(df):,}')
print(f'Positive Sepsis Observations: {pos_obs:,} ({pos_obs/total_obs*100:.3f}%)')
print(f'Negative Observations: {neg_obs:,} ({neg_obs/total_obs*100:.3f}%)')
print(f'Observation Class Ratio (Neg:Pos): {neg_obs/pos_obs:.2f} : 1')

# Unique values of SepsisLabel
print(f'\nUnique SepsisLabel values (raw): {df["SepsisLabel"].unique().tolist()}')
print(f'Unique SepsisLabel values (clean): {df_clean["SepsisLabel"].unique().tolist()}')

# Vitals vs Labs vs Demographics missing rates
vitals = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2']
labs = ['BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium', 'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets']
demo_admin = ['Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS']
identifiers = ['Unnamed: 0', 'Hour', 'Patient_ID', 'SepsisLabel']

print('\n=== MISSINGNESS BY CATEGORY ===')
print('--- Vital Signs ---')
for col in vitals:
    pct = (df[col].isna().sum() / len(df)) * 100
    print(f'  {col:12s}: {pct:6.2f}% missing ({df[col].isna().sum():,}/{len(df):,})')

print('--- Laboratory Variables ---')
for col in labs:
    pct = (df[col].isna().sum() / len(df)) * 100
    print(f'  {col:18s}: {pct:6.2f}% missing ({df[col].isna().sum():,}/{len(df):,})')

print('--- Demographics & Admin ---')
for col in demo_admin:
    pct = (df[col].isna().sum() / len(df)) * 100
    print(f'  {col:12s}: {pct:6.2f}% missing ({df[col].isna().sum():,}/{len(df):,})')
