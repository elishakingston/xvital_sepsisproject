"""
Temporal Windowing, Anti-Leakage Verification, and Temporal Dynamics Features for X-VitalGNN.
"""

import numpy as np
import pandas as pd
from src.config import LOOKBACK_HOURS, PREDICTION_HORIZON, VITAL_SIGNS, NUM_VITALS

def extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON):
    """
    Extracts 12-hour historical observation windows [T-17h to T-6h] with a 6-hour prediction horizon.
    Guarantees strict exclusion of the transition period [T-5h to T_onset].
    """
    patient_groups = {pid: grp.reset_index(drop=True) for pid, grp in df_vitals.groupby('Patient_ID', sort=False)}
    raw_samples = []
    
    for pid, grp in patient_groups.items():
        iculos = grp['ICULOS'].values
        labels = grp['SepsisLabel'].values
        vitals_matrix = grp[VITAL_SIGNS].values
        N = len(grp)
        
        pos_indices = np.where(labels == 1)[0]
        if len(pos_indices) > 0:
            first_onset_idx = pos_indices[0]
            onset_hour = float(iculos[first_onset_idx])
            pred_idx = first_onset_idx - horizon_hours
            start_idx = pred_idx - lookback_hours + 1
            
            if start_idx >= 0:
                hist_ts = iculos[start_idx : pred_idx + 1].tolist()
                pred_hour = float(iculos[pred_idx])
                
                # Rigorous temporal anti-leakage assertions
                assert np.isclose(pred_hour + horizon_hours, onset_hour, atol=1e-5), f"Horizon mismatch for patient {pid}"
                assert max(hist_ts) <= pred_hour + 1e-5, f"Future leakage detected for patient {pid}"
                assert len(hist_ts) == lookback_hours, f"Window length error for patient {pid}"
                
                sample = {
                    'patient_id': int(pid),
                    'prediction_hour': pred_hour,
                    'onset_hour': onset_hour,
                    'label': 1,
                    'historical_timestamps': hist_ts,
                    'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
                }
                raw_samples.append(sample)
        else:
            # Non-septic control trajectories
            for start_idx in range(0, N - lookback_hours + 1, lookback_hours):
                pred_idx = start_idx + lookback_hours - 1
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
                raw_samples.append(sample)
                
    return raw_samples

def compute_missingness_aware_deltas(normalized_matrix, mask_matrix, lookback_hours=LOOKBACK_HOURS):
    """
    Computes first-order temporal velocity:
    delta_t = norm_val_t - norm_val_{t-1}
    Rule: delta = 0.0 if t == 0 or if either current or previous observation was unmeasured.
    """
    deltas = np.zeros_like(normalized_matrix, dtype=np.float32)
    for t in range(1, lookback_hours):
        for v in range(NUM_VITALS):
            if mask_matrix[t, v] == 1.0 and mask_matrix[t-1, v] == 1.0:
                deltas[t, v] = normalized_matrix[t, v] - normalized_matrix[t-1, v]
            else:
                deltas[t, v] = 0.0
    return deltas

def preprocess_window(raw_matrix, train_stats, lookback_hours=LOOKBACK_HOURS):
    """
    Preprocesses a single (W, 7) raw vital matrix using training-only statistics.
    Returns imputed, normalized, mask, and delta matrices.
    """
    mask_matrix = (~np.isnan(raw_matrix)).astype(np.float32)
    
    df_w = pd.DataFrame(raw_matrix, columns=VITAL_SIGNS).ffill().bfill()
    for v_idx, v_name in enumerate(VITAL_SIGNS):
        df_w[v_name] = df_w[v_name].fillna(train_stats['medians'][v_idx])
        
    imputed_matrix = df_w.values.astype(np.float32)
    normalized_matrix = ((imputed_matrix - train_stats['means']) / train_stats['stds']).astype(np.float32)
    delta_matrix = compute_missingness_aware_deltas(normalized_matrix, mask_matrix, lookback_hours)
    
    return {
        'mask': mask_matrix,
        'imputed': imputed_matrix,
        'normalized': normalized_matrix,
        'delta': delta_matrix
    }
