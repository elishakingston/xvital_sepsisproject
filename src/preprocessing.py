"""
Leak-Free Data Loading, Cleaning, and Stratified Splitting for X-VitalGNN.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATASET_FILENAME, VITAL_SIGNS, RANDOM_SEED, PROJECT_ROOT

def resolve_dataset_path(filename=DATASET_FILENAME):
    """
    Resolves the dataset path across local, Colab, and custom environments.
    """
    candidate_paths = [
        filename,
        os.path.join(".", filename),
        os.path.join(PROJECT_ROOT, filename),
        os.path.join("/content", filename),
        os.path.join("/content/drive/MyDrive", filename)
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return p
    return None

def load_and_clean_dataset(dataset_path=None):
    """
    Loads Dataset.csv, filters out the trailing boundary row, and returns clean DataFrames.
    """
    if dataset_path is None:
        dataset_path = resolve_dataset_path()
    if dataset_path is None or not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset '{DATASET_FILENAME}' not found.")
        
    df_raw = pd.read_csv(dataset_path)
    
    # Remove only incomplete trailing boundary row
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
    return df_vitals

def split_patient_cohort(df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED):
    """
    Performs patient-level stratified splitting (70% Train, 15% Val, 15% Test).
    """
    patient_status = {}
    for pid, grp in df_vitals.groupby('Patient_ID', sort=False):
        is_septic = int(1 in grp['SepsisLabel'].values)
        patient_status[pid] = is_septic
        
    pids = np.array(list(patient_status.keys()))
    labels = np.array([patient_status[pid] for pid in pids])
    
    train_pids, temp_pids, _, temp_labels = train_test_split(
        pids, labels, test_size=(val_ratio + test_ratio), random_state=random_seed, stratify=labels
    )
    
    val_rel_ratio = val_ratio / (val_ratio + test_ratio)
    val_pids, test_pids, _, _ = train_test_split(
        temp_pids, temp_labels, train_size=val_rel_ratio, random_state=random_seed, stratify=temp_labels
    )
    
    train_set = set(train_pids)
    val_set = set(val_pids)
    test_set = set(test_pids)
    
    # Assert zero overlap
    assert len(train_set.intersection(val_set)) == 0, "Train and Val overlap!"
    assert len(train_set.intersection(test_set)) == 0, "Train and Test overlap!"
    assert len(val_set.intersection(test_set)) == 0, "Val and Test overlap!"
    
    return train_set, val_set, test_set, patient_status

def fit_training_statistics(raw_train_matrices):
    """
    Fits mean, std, and median statistics strictly on the training cohort.
    """
    train_concat = np.concatenate(raw_train_matrices, axis=0)
    train_means = np.nanmean(train_concat, axis=0).astype(np.float32)
    train_stds = np.nanstd(train_concat, axis=0).astype(np.float32)
    train_medians = np.nanmedian(train_concat, axis=0).astype(np.float32)
    train_stds = np.where(train_stds == 0, 1.0, train_stds)
    
    return {
        'means': train_means,
        'stds': train_stds,
        'medians': train_medians
    }
