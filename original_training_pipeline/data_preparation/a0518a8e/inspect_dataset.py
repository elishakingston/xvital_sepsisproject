import os
import pandas as pd
import numpy as np

file_path = r"c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv"

print("--- FILE INFO ---")
print(f"File exists: {os.path.exists(file_path)}")
print(f"File size: {os.path.getsize(file_path):,} bytes")

df = pd.read_csv(file_path)

print("\n--- SHAPE & COLUMNS ---")
print(f"Total Rows: {len(df):,}")
print(f"Total Columns: {len(df.columns)}")
print(f"Columns: {list(df.columns)}")

print("\n--- HEAD (First 5 rows) ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- DUPLICATES ---")
print(f"Full duplicate rows: {df.duplicated().sum()}")

# Patient ID identification
patient_cols = [c for c in df.columns if 'patient' in c.lower() or 'id' in c.lower() or 'pid' in c.lower()]
print(f"\nPossible patient ID columns: {patient_cols}")

# Time identification
time_cols = [c for c in df.columns if 'time' in c.lower() or 'hour' in c.lower() or 'iculos' in c.lower() or 'step' in c.lower()]
print(f"Possible time columns: {time_cols}")

# Sepsis label
label_cols = [c for c in df.columns if 'sepsis' in c.lower() or 'label' in c.lower() or 'target' in c.lower() or 'y' == c.lower()]
print(f"Possible label columns: {label_cols}")

# Missing values
print("\n--- MISSING VALUE PERCENTAGES ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing_Count': missing, 'Missing_Percentage': missing_pct})
print(missing_df.to_string())

# Patient-level analysis if patient col exists
for pcol in patient_cols:
    print(f"\n--- PATIENT LEVEL ANALYSIS (using {pcol}) ---")
    num_unique_pts = df[pcol].nunique()
    print(f"Unique patients: {num_unique_pts:,}")
    print(f"Sample patient IDs: {df[pcol].unique()[:10]}")
    
    # Rows per patient
    rows_per_pt = df.groupby(pcol).size()
    print(f"Rows per patient - Min: {rows_per_pt.min()}, Max: {rows_per_pt.max()}, Mean: {rows_per_pt.mean():.2f}, Median: {rows_per_pt.median():.2f}")
    
    # SepsisLabel stats
    for lcol in label_cols:
        print(f"\n--- LABEL ANALYSIS ({lcol}) ---")
        print("Observation level value counts:")
        print(df[lcol].value_counts(dropna=False))
        print(f"Observation level positive rate: {(df[lcol] == 1).mean() * 100:.3f}%")
        
        pt_labels = df.groupby(pcol)[lcol].max()
        print("\nPatient level value counts (max label per patient):")
        print(pt_labels.value_counts(dropna=False))
        pos_pts = (pt_labels == 1).sum()
        neg_pts = (pt_labels == 0).sum()
        print(f"Positive patients: {pos_pts:,} ({pos_pts / num_unique_pts * 100:.2f}%)")
        print(f"Negative patients: {neg_pts:,} ({neg_pts / num_unique_pts * 100:.2f}%)")

# Detailed check on time/ICULOS
if 'ICULOS' in df.columns:
    print("\n--- ICULOS SUMMARY ---")
    print(df['ICULOS'].describe())
