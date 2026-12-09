"""
X-VitalGNN Robustness & Subgroup Validation Engine (Phase S).
Evaluates input-quality robustness, random and structured missingness,
demographic and clinical subgroup performance, perturbation sensitivity,
and calibration stability under locked production parameters.
"""

import os
import sys
import json
import pickle
import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS, PREDICTION_HORIZON,
    TIME_LABELS_12H, RANDOM_SEED, DEVICE
)
from src.preprocessing import load_and_clean_dataset, split_patient_cohort
from src.temporal_features import extract_temporal_sample_windows, preprocess_window
from src.graph_builder import build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
from src.inference import ProductionInferenceEngine, ProductionInferenceEngine6H, STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N, TIME_LABELS_6H
from src.calibration import get_calibrator
from torch_geometric.data import Data, Batch

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_12H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
CHECKPOINT_6H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")
EXPECTED_SHA256_12H = "ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999"
EXPECTED_SHA256_6H = "23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e"


def compute_file_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def fast_preprocess_window_to_data(w_mat: np.ndarray, train_stats: dict, lookback_hours: int = 12) -> Data:
    mask = (~np.isnan(w_mat)).astype(np.float32)
    arr = w_mat.copy()
    
    # Fast ffill, bfill, median fill
    for col in range(NUM_VITALS):
        cur = np.nan
        for t in range(lookback_hours):
            if not np.isnan(arr[t, col]):
                cur = arr[t, col]
            elif not np.isnan(cur):
                arr[t, col] = cur
        cur = np.nan
        for t in range(lookback_hours - 1, -1, -1):
            if not np.isnan(arr[t, col]):
                cur = arr[t, col]
            elif not np.isnan(cur):
                arr[t, col] = cur
        med = train_stats['medians'][col]
        for t in range(lookback_hours):
            if np.isnan(arr[t, col]):
                arr[t, col] = med
                
    normalized = ((arr - train_stats['means']) / train_stats['stds']).astype(np.float32)
    
    # Missingness-aware temporal delta
    deltas = np.zeros_like(normalized, dtype=np.float32)
    for t in range(1, lookback_hours):
        for v in range(NUM_VITALS):
            if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                deltas[t, v] = normalized[t, v] - normalized[t-1, v]
            else:
                deltas[t, v] = 0.0
                
    node_features = np.zeros((lookback_hours * NUM_VITALS, 11), dtype=np.float32)
    denom = float(lookback_hours - 1) if lookback_hours > 1 else 1.0
    for t in range(lookback_hours):
        t_norm = t / denom
        for v in range(NUM_VITALS):
            idx = t * NUM_VITALS + v
            node_features[idx, 0] = normalized[t, v]
            node_features[idx, 1] = mask[t, v]
            node_features[idx, 2] = t_norm
            node_features[idx, 3] = deltas[t, v]
            node_features[idx, 4 + v] = 1.0
            
    x = torch.from_numpy(node_features)
    e_idx = STATIC_EDGE_INDEX_84N if lookback_hours == 12 else STATIC_EDGE_INDEX_42N
    e_typ = STATIC_EDGE_TYPE_84N if lookback_hours == 12 else STATIC_EDGE_TYPE_42N
    return Data(x=x, edge_index=e_idx, edge_type=e_typ)


def run_model_inference_on_windows(engine, val_windows: list, lookback_hours: int = 12, batch_size: int = 256):
    """
    Runs high-throughput batched model forward pass across windows and returns raw probabilities and logits.
    """
    engine.model.eval()
    data_list = [
        fast_preprocess_window_to_data(w_mat, engine.train_stats, lookback_hours=lookback_hours)
        for w_mat in val_windows
    ]
    
    raw_probs = []
    raw_logits = []
    
    with torch.no_grad():
        for i in range(0, len(data_list), batch_size):
            chunk = data_list[i : i + batch_size]
            batch = Batch.from_data_list(chunk).to(engine.device)
            logit, _ = engine.model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            prob = torch.sigmoid(logit)
            
            raw_logits.extend(logit.view(-1).cpu().numpy().tolist())
            raw_probs.extend(prob.view(-1).cpu().numpy().tolist())
            
    return np.array(raw_probs, dtype=np.float32), np.array(raw_logits, dtype=np.float32)



def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5):
    """
    Computes standard evaluation metrics on binary classification predictions.
    """
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    
    pos_count = int(np.sum(y_true == 1))
    neg_count = int(np.sum(y_true == 0))
    total_count = len(y_true)
    
    if pos_count == 0 or neg_count == 0:
        return {
            'total_samples': total_count,
            'positive_cases': pos_count,
            'negative_cases': neg_count,
            'status': "INSUFFICIENT POSITIVE CASES",
            'accuracy': float(np.mean(y_pred == y_true)),
            'sensitivity': None,
            'specificity': None,
            'precision': None,
            'f1_score': None,
            'auroc': None,
            'auprc': None,
            'brier_score': float(brier_score_loss(y_true, y_prob)) if total_count > 0 else None,
            'ece': None
        }
        
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    
    acc = (tp + tn) / total_count if total_count > 0 else 0.0
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
    
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = None
        
    try:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
        auprc = float(auc(recall_curve, precision_curve))
    except Exception:
        auprc = None
        
    brier = float(brier_score_loss(y_true, y_prob))
    
    # Expected Calibration Error (ECE - 10 bins)
    bin_edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_idx in range(10):
        b_min, b_max = bin_edges[b_idx], bin_edges[b_idx + 1]
        in_bin = (y_prob >= b_min) & (y_prob < b_max if b_idx < 9 else y_prob <= b_max)
        if np.sum(in_bin) > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (np.sum(in_bin) / total_count) * abs(bin_acc - bin_conf)
            
    return {
        'total_samples': total_count,
        'positive_cases': pos_count,
        'negative_cases': neg_count,
        'accuracy': round(float(acc), 4),
        'sensitivity': round(float(sens), 4),
        'specificity': round(float(spec), 4),
        'precision': round(float(prec), 4),
        'f1_score': round(float(f1), 4),
        'auroc': round(float(auroc), 4) if auroc is not None else None,
        'auprc': round(float(auprc), 4) if auprc is not None else None,
        'brier_score': round(float(brier), 6),
        'ece': round(float(ece), 6)
    }


def audit_dataset_subgroup_variables(dataset_path: str = None):
    """
    Inspects Dataset.csv and identifies genuinely available vs unavailable subgroup variables.
    """
    if dataset_path is None:
        dataset_path = os.path.join(PROJECT_ROOT, "Dataset.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at '{dataset_path}'.")
        
    df_raw = pd.read_csv(dataset_path)
    all_cols = list(df_raw.columns)
    total_rows = len(df_raw)
    
    # Track targeted variables
    targeted_vars = {
        'Age': {'category': "Demographic", 'required': True},
        'Gender': {'category': "Demographic / Sex", 'required': True},
        'Unit1': {'category': "Clinical Unit / MICU", 'required': True},
        'Unit2': {'category': "Clinical Unit / SICU", 'required': True},
        'Patient_ID': {'category': "Identifier", 'required': True},
        'SepsisLabel': {'category': "Ground Truth Target", 'required': True},
        'Hour': {'category': "Temporal Index", 'required': True},
        'ICULOS': {'category': "Temporal Index", 'required': True},
        'HR': {'category': "Vital Sign", 'required': True},
        'O2Sat': {'category': "Vital Sign", 'required': True},
        'Temp': {'category': "Vital Sign", 'required': True},
        'SBP': {'category': "Vital Sign", 'required': True},
        'MAP': {'category': "Vital Sign", 'required': True},
        'DBP': {'category': "Vital Sign", 'required': True},
        'Resp': {'category': "Vital Sign", 'required': True},
        'Race': {'category': "Demographic", 'required': False},
        'Ethnicity': {'category': "Demographic", 'required': False},
        'Insurance_Type': {'category': "Socioeconomic", 'required': False},
        'SOFA_Score': {'category': "Acuity Score", 'required': False},
        'APACHE_Score': {'category': "Acuity Score", 'required': False}
    }
    
    available_vars = {}
    unavailable_vars = {}
    
    for var_name, meta in targeted_vars.items():
        if var_name in all_cols:
            series = df_raw[var_name]
            n_missing = int(series.isna().sum())
            n_unique = int(series.nunique())
            available_vars[var_name] = {
                'available': True,
                'category': meta['category'],
                'dtype': str(series.dtype),
                'total_entries': total_rows,
                'missing_count': n_missing,
                'missing_percentage': round((n_missing / total_rows) * 100.0, 2),
                'unique_categories_or_values': n_unique
            }
        else:
            unavailable_vars[var_name] = {
                'available': False,
                'category': meta['category'],
                'status': "NOT AVAILABLE — VARIABLE NOT PRESENT"
            }
            
    audit_report = {
        'total_dataset_rows': total_rows,
        'total_columns_in_csv': len(all_cols),
        'all_csv_columns': all_cols,
        'available_variables': available_vars,
        'unavailable_variables': unavailable_vars,
        'subgroup_feasibility': {
            'age_subgroup_analysis_feasible': 'Age' in all_cols,
            'sex_subgroup_analysis_feasible': 'Gender' in all_cols,
            'icu_unit_subgroup_analysis_feasible': ('Unit1' in all_cols and 'Unit2' in all_cols),
            'race_ethnicity_subgroup_feasible': False,
            'insurance_subgroup_feasible': False
        }
    }
    return audit_report


def evaluate_controlled_missingness(engine, calibrator, val_samples: list, mode: str = "12h", missing_rates: list = [0.0, 0.10, 0.20, 0.30, 0.40]):
    """
    Evaluates model resilience under controlled artificial missingness (0% to 40%).
    Preserves missingness mask mechanics and evaluates at locked calibrated threshold.
    """
    lookback_hours = 12 if mode == "12h" else 6
    cal_threshold = calibrator.calibrated_threshold
    y_true = np.array([s['label'] for s in val_samples])
    
    results_by_rate = {}
    baseline_metrics = None
    
    for rate in missing_rates:
        rng = np.random.RandomState(RANDOM_SEED)
        perturbed_windows = []
        
        for s in val_samples:
            w_copy = s['vitals_raw'].copy()
            if rate > 0.0:
                # Identify currently observed entries
                obs_mask = ~np.isnan(w_copy)
                rand_mask = (rng.rand(*w_copy.shape) < rate) & obs_mask
                w_copy[rand_mask] = np.nan
            perturbed_windows.append(w_copy)
            
        raw_probs, raw_logits = run_model_inference_on_windows(engine, perturbed_windows, lookback_hours=lookback_hours)
        
        # Apply locked Platt calibration
        cal_probs = np.array([calibrator.calibrate_probability(p, l) for p, l in zip(raw_probs, raw_logits)])
        
        metrics = compute_binary_metrics(y_true, cal_probs, threshold=cal_threshold)
        metrics['mean_predicted_probability'] = round(float(np.mean(cal_probs)), 4)
        metrics['mean_raw_probability'] = round(float(np.mean(raw_probs)), 4)
        metrics['missing_rate_applied'] = rate
        metrics['calibrated_threshold_used'] = cal_threshold
        
        if rate == 0.0:
            baseline_metrics = metrics
            metrics['relative_auroc_degradation'] = 0.0
            metrics['relative_auprc_degradation'] = 0.0
            metrics['relative_f1_degradation'] = 0.0
        else:
            b_auroc = baseline_metrics.get('auroc') or 0.001
            b_auprc = baseline_metrics.get('auprc') or 0.001
            b_f1 = baseline_metrics.get('f1_score') or 0.001
            
            m_auroc = metrics.get('auroc') or 0.0
            m_auprc = metrics.get('auprc') or 0.0
            m_f1 = metrics.get('f1_score') or 0.0
            
            metrics['relative_auroc_degradation'] = round(float(m_auroc - b_auroc), 4)
            metrics['relative_auprc_degradation'] = round(float(m_auprc - b_auprc), 4)
            metrics['relative_f1_degradation'] = round(float(m_f1 - b_f1), 4)
            
        results_by_rate[f"{int(rate*100)}%_missingness"] = metrics
        
    return results_by_rate


def evaluate_structured_missingness(engine, calibrator, val_samples: list, mode: str = "12h"):
    """
    Evaluates structured missingness scenarios:
    A. Remove Temp
    B. Remove DBP
    C. Remove O2Sat
    D. Remove intermediate time slice
    E. Remove earlier observation hours
    F. Remove latest observation hour
    """
    lookback_hours = 12 if mode == "12h" else 6
    cal_threshold = calibrator.calibrated_threshold
    y_true = np.array([s['label'] for s in val_samples])
    
    # Baseline 0%
    raw_windows_base = [s['vitals_raw'].copy() for s in val_samples]
    raw_p_base, raw_l_base = run_model_inference_on_windows(engine, raw_windows_base, lookback_hours=lookback_hours)
    cal_p_base = np.array([calibrator.calibrate_probability(p, l) for p, l in zip(raw_p_base, raw_l_base)])
    base_metrics = compute_binary_metrics(y_true, cal_p_base, threshold=cal_threshold)
    
    scenarios = {
        'Scenario_A_Remove_Temp': {'vital_drop': 'Temp'},
        'Scenario_B_Remove_DBP': {'vital_drop': 'DBP'},
        'Scenario_C_Remove_O2Sat': {'vital_drop': 'O2Sat'},
        'Scenario_D_Remove_Time_Slice': {'time_drop': lookback_hours // 2},
        'Scenario_E_Remove_Early_Window': {'early_drop': 3 if lookback_hours == 12 else 2},
        'Scenario_F_Remove_Latest_Window': {'latest_drop': 1}
    }
    
    scenario_results = {'Baseline_Full_Observations': base_metrics}
    
    for s_name, s_cfg in scenarios.items():
        w_perturbed = []
        for s in val_samples:
            w = s['vitals_raw'].copy()
            if 'vital_drop' in s_cfg:
                v_idx = VITAL_SIGNS.index(s_cfg['vital_drop'])
                w[:, v_idx] = np.nan
            elif 'time_drop' in s_cfg:
                t_idx = s_cfg['time_drop']
                w[t_idx, :] = np.nan
            elif 'early_drop' in s_cfg:
                k = s_cfg['early_drop']
                w[:k, :] = np.nan
            elif 'latest_drop' in s_cfg:
                k = s_cfg['latest_drop']
                w[-k:, :] = np.nan
            w_perturbed.append(w)
            
        r_p, r_l = run_model_inference_on_windows(engine, w_perturbed, lookback_hours=lookback_hours)
        c_p = np.array([calibrator.calibrate_probability(p, l) for p, l in zip(r_p, r_l)])
        m = compute_binary_metrics(y_true, c_p, threshold=cal_threshold)
        
        m['relative_auroc_degradation'] = round(float(m['auroc'] - base_metrics['auroc']), 4) if m['auroc'] else None
        m['relative_auprc_degradation'] = round(float(m['auprc'] - base_metrics['auprc']), 4) if m['auprc'] else None
        scenario_results[s_name] = m
        
    return scenario_results


def evaluate_subgroups(engine, calibrator, val_samples: list, patient_meta_df: pd.DataFrame, mode: str = "12h"):
    """
    Evaluates locked model performance across Age, Sex, and ICU Unit strata.
    Preserves patient-level grouping and includes small sample safeguards.
    """
    lookback_hours = 12 if mode == "12h" else 6
    cal_threshold = calibrator.calibrated_threshold
    
    # Map sample index to patient metadata
    sample_pids = [s['patient_id'] for s in val_samples]
    val_windows = [s['vitals_raw'] for s in val_samples]
    y_true = np.array([s['label'] for s in val_samples])
    
    raw_p, raw_l = run_model_inference_on_windows(engine, val_windows, lookback_hours=lookback_hours)
    cal_p = np.array([calibrator.calibrate_probability(p, l) for p, l in zip(raw_p, raw_l)])
    
    df_eval = pd.DataFrame({
        'sample_idx': range(len(val_samples)),
        'patient_id': sample_pids,
        'label': y_true,
        'cal_prob': cal_p,
        'raw_prob': raw_p
    })
    
    # Merge patient metadata
    meta_dict = patient_meta_df.set_index('Patient_ID').to_dict(orient='index')
    df_eval['Age'] = df_eval['patient_id'].map(lambda pid: meta_dict.get(pid, {}).get('Age', np.nan))
    df_eval['Gender'] = df_eval['patient_id'].map(lambda pid: meta_dict.get(pid, {}).get('Gender', np.nan))
    df_eval['Unit1'] = df_eval['patient_id'].map(lambda pid: meta_dict.get(pid, {}).get('Unit1', np.nan))
    df_eval['Unit2'] = df_eval['patient_id'].map(lambda pid: meta_dict.get(pid, {}).get('Unit2', np.nan))
    
    # 1. Age Bins
    def assign_age_group(age):
        if pd.isna(age): return "Unknown"
        if age < 50: return "Age < 50 (Younger Adults)"
        elif age < 65: return "Age 50-64 (Middle-Aged)"
        elif age < 75: return "Age 65-74 (Older Adults)"
        else: return "Age >= 75 (Elderly)"
        
    df_eval['Age_Group'] = df_eval['Age'].apply(assign_age_group)
    
    # 2. Sex Groups
    def assign_sex_group(g):
        if pd.isna(g): return "Unknown"
        if g == 0.0: return "Female"
        elif g == 1.0: return "Male"
        return "Unknown"
        
    df_eval['Sex_Group'] = df_eval['Gender'].apply(assign_sex_group)
    
    # 3. ICU Unit Groups
    def assign_icu_unit(row):
        u1, u2 = row['Unit1'], row['Unit2']
        if u1 == 1.0 and u2 == 0.0: return "Medical ICU (MICU)"
        elif u1 == 0.0 and u2 == 1.0: return "Surgical ICU (SICU)"
        elif pd.isna(u1) and pd.isna(u2): return "Hospital B / Unit Unrecorded"
        return "Other / Mixed ICU"
        
    df_eval['ICU_Group'] = df_eval.apply(assign_icu_unit, axis=1)
    
    subgroup_reports = {
        'age_subgroups': {},
        'sex_subgroups': {},
        'icu_unit_subgroups': {}
    }
    
    # Evaluate Age Subgroups
    for grp_name, grp_df in df_eval.groupby('Age_Group'):
        pids_in_grp = grp_df['patient_id'].nunique()
        m = compute_binary_metrics(grp_df['label'].values, grp_df['cal_prob'].values, threshold=cal_threshold)
        m['patient_count'] = pids_in_grp
        subgroup_reports['age_subgroups'][grp_name] = m
        
    # Evaluate Sex Subgroups
    for grp_name, grp_df in df_eval.groupby('Sex_Group'):
        pids_in_grp = grp_df['patient_id'].nunique()
        m = compute_binary_metrics(grp_df['label'].values, grp_df['cal_prob'].values, threshold=cal_threshold)
        m['patient_count'] = pids_in_grp
        subgroup_reports['sex_subgroups'][grp_name] = m
        
    # Evaluate ICU Subgroups
    for grp_name, grp_df in df_eval.groupby('ICU_Group'):
        pids_in_grp = grp_df['patient_id'].nunique()
        m = compute_binary_metrics(grp_df['label'].values, grp_df['cal_prob'].values, threshold=cal_threshold)
        m['patient_count'] = pids_in_grp
        subgroup_reports['icu_unit_subgroups'][grp_name] = m
        
    return subgroup_reports


def evaluate_input_perturbations(engine, val_samples: list, mode: str = "12h", n_samples: int = 25):
    """
    Applies small controlled perturbations to each of the 7 vital signs on validation samples.
    Measures output response stability and direction of shift.
    """
    lookback_hours = 12 if mode == "12h" else 6
    rng = np.random.RandomState(RANDOM_SEED)
    sample_indices = rng.choice(len(val_samples), size=min(n_samples, len(val_samples)), replace=False)
    
    # Clinically standard perturbation amplitudes
    perturb_specs = {
        'HR': {'delta': 5.0, 'unit': 'bpm'},
        'O2Sat': {'delta': -2.0, 'unit': '%'},
        'Temp': {'delta': 0.5, 'unit': 'degC'},
        'SBP': {'delta': -10.0, 'unit': 'mmHg'},
        'MAP': {'delta': -5.0, 'unit': 'mmHg'},
        'DBP': {'delta': -5.0, 'unit': 'mmHg'},
        'Resp': {'delta': 2.0, 'unit': 'breaths/min'}
    }
    
    perturb_results = {}
    
    for v_name, spec in perturb_specs.items():
        v_idx = VITAL_SIGNS.index(v_name)
        d_val = spec['delta']
        
        abs_prob_changes = []
        signed_prob_changes = []
        
        for idx in sample_indices:
            w_orig = val_samples[idx]['vitals_raw'].copy()
            df_orig = pd.DataFrame(w_orig, columns=VITAL_SIGNS)
            res_orig = engine.predict(df_orig, explain=False)
            p_orig = res_orig['risk_probability']
            
            w_pert = w_orig.copy()
            # Apply perturbation to all observed entries of this vital
            obs_mask = ~np.isnan(w_pert[:, v_idx])
            w_pert[obs_mask, v_idx] += d_val
            
            df_pert = pd.DataFrame(w_pert, columns=VITAL_SIGNS)
            res_pert = engine.predict(df_pert, explain=False)
            p_pert = res_pert['risk_probability']
            
            abs_prob_changes.append(abs(p_pert - p_orig))
            signed_prob_changes.append(p_pert - p_orig)
            
        perturb_results[v_name] = {
            'vital_sign': v_name,
            'perturbation_applied': f"{'+' if d_val > 0 else ''}{d_val} {spec['unit']}",
            'mean_absolute_probability_change': round(float(np.mean(abs_prob_changes)), 4),
            'max_absolute_probability_change': round(float(np.max(abs_prob_changes)), 4),
            'mean_signed_probability_shift': round(float(np.mean(signed_prob_changes)), 4),
            'stability_status': "Stable Response (< 0.05 mean shift)" if np.mean(abs_prob_changes) < 0.05 else "Sensitive"
        }
        
    return perturb_results


def plot_missingness_robustness(missing_dict: dict, out_path: str, title: str):
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    
    rates = [0, 10, 20, 30, 40]
    keys = [f"{r}%_missingness" for r in rates]
    
    aurocs = [missing_dict[k]['auroc'] for k in keys]
    auprcs = [missing_dict[k]['auprc'] for k in keys]
    f1s = [missing_dict[k]['f1_score'] for k in keys]
    
    ax1.plot(rates, aurocs, marker='o', color='#3b82f6', linewidth=2.2, label='AUROC')
    ax1.plot(rates, auprcs, marker='s', color='#10b981', linewidth=2.2, label='AUPRC')
    ax1.plot(rates, f1s, marker='^', color='#f59e0b', linewidth=2.2, label='F1-Score')
    
    ax1.set_xlabel('Artificial Missingness Injected (%)', fontsize=10, fontweight='bold')
    ax1.set_ylabel('Performance Metric Value', fontsize=10, fontweight='bold')
    ax1.set_title(title, fontsize=11, fontweight='bold', pad=10)
    ax1.set_ylim([0.0, 0.85])
    ax1.set_xticks(rates)
    ax1.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_input_perturbations(perturb_dict: dict, out_path: str):
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    
    vitals = list(perturb_dict.keys())
    shifts = [perturb_dict[v]['mean_signed_probability_shift'] * 100.0 for v in vitals]
    abs_shifts = [perturb_dict[v]['mean_absolute_probability_change'] * 100.0 for v in vitals]
    
    x = np.arange(len(vitals))
    bars = ax.bar(x, abs_shifts, width=0.5, color='#8b5cf6', edgecolor='black', alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}\n({perturb_dict[v]['perturbation_applied']})" for v in vitals], fontsize=8.5)
    ax.set_ylabel('Mean Absolute Risk Shift (Percentage Points)', fontsize=9.5, fontweight='bold')
    ax.set_title('Model Output Responsiveness to Controlled Clinical Perturbations', fontsize=11, fontweight='bold')
    
    for b, v in zip(bars, abs_shifts):
        ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}%", ha='center', fontsize=8, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_subgroup_chart(subgroup_dict: dict, out_path: str, title: str):
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    
    labels = [k.replace(" (Younger Adults)", "").replace(" (Middle-Aged)", "").replace(" (Older Adults)", "").replace(" (Elderly)", "") for k in subgroup_dict.keys()]
    aurocs = [subgroup_dict[k].get('auroc') or 0.0 for k in subgroup_dict.keys()]
    auprcs = [subgroup_dict[k].get('auprc') or 0.0 for k in subgroup_dict.keys()]
    
    x = np.arange(len(labels))
    width = 0.35
    
    b1 = ax.bar(x - width/2, aurocs, width, label='AUROC', color='#3b82f6', edgecolor='black', alpha=0.85)
    b2 = ax.bar(x + width/2, auprcs, width, label='AUPRC', color='#10b981', edgecolor='black', alpha=0.85)
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight='bold')
    ax.set_ylabel('Metric Value', fontsize=9.5, fontweight='bold')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylim([0.0, 0.9])
    ax.legend(loc='upper right', frameon=True)
    
    for b, v in zip(b1, aurocs):
        if v > 0: ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha='center', fontsize=7.5)
    for b, v in zip(b2, auprcs):
        if v > 0: ax.text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha='center', fontsize=7.5)
        
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_all_robustness_validation():
    print("=" * 80)
    print("PHASE S: ROBUSTNESS & SUBGROUP VALIDATION ENGINE")
    print("=" * 80)
    
    # Check SHA256 integrity
    h12 = compute_file_sha256(CHECKPOINT_12H_PATH)
    h6 = compute_file_sha256(CHECKPOINT_6H_PATH)
    assert h12 == EXPECTED_SHA256_12H, f"12h Checkpoint modified! {h12}"
    assert h6 == EXPECTED_SHA256_6H, f"6h Checkpoint modified! {h6}"
    print("[INTEGRITY] Production checkpoints SHA256 hashes verified unmodified.")
    
    # 1. Dataset Column Audit
    print("\n[STEP 1] Auditing Dataset.csv Subgroup Variables...")
    dataset_path = os.path.join(PROJECT_ROOT, "Dataset.csv")
    audit_report = audit_dataset_subgroup_variables(dataset_path)
    
    with open(os.path.join(RESULTS_DIR, "available_subgroup_variables.json"), "w") as f:
        json.dump(audit_report, f, indent=2)
    print("  -> Saved results/available_subgroup_variables.json.")
    
    # 2. Extract Validation Cohort & Patient Metadata
    print("\n[STEP 2] Loading Validation Cohort & Patient Metadata...")
    df_raw = pd.read_csv(dataset_path)
    # Filter boundary row
    df_clean = df_raw.dropna(subset=['Patient_ID', 'ICULOS']).copy()
    df_clean['Patient_ID'] = df_clean['Patient_ID'].astype(int)
    df_clean['SepsisLabel'] = df_clean['SepsisLabel'].astype(int)
    
    patient_meta = df_clean.groupby('Patient_ID').agg({
        'Age': 'first',
        'Gender': 'first',
        'Unit1': 'first',
        'Unit2': 'first',
        'SepsisLabel': 'max'
    }).reset_index()
    
    df_vitals_only = load_and_clean_dataset(dataset_path)
    train_pids, val_pids, test_pids, _ = split_patient_cohort(
        df_vitals_only, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
    )
    
    df_val = df_vitals_only[df_vitals_only['Patient_ID'].isin(val_pids)]
    val_samples_12h = extract_temporal_sample_windows(df_val, lookback_hours=12, horizon_hours=6)
    val_samples_6h = extract_temporal_sample_windows(df_val, lookback_hours=6, horizon_hours=6)
    
    print(f"  - Validation 12h Samples: {len(val_samples_12h):,}")
    print(f"  - Validation 6h Samples:  {len(val_samples_6h):,}")
    
    # 3. Initialize Engines & Calibrators
    print("\n[STEP 3] Initializing Production Engines & Calibrators...")
    engine_12h = ProductionInferenceEngine(checkpoint_path=CHECKPOINT_12H_PATH, device=DEVICE)
    engine_6h = ProductionInferenceEngine6H(checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE)
    calibrator_12h = get_calibrator("12h")
    calibrator_6h = get_calibrator("6h")
    
    # 4. Missingness Robustness (12h & 6h)
    print("\n[STEP 4] Evaluating Controlled Missingness (0%, 10%, 20%, 30%, 40%)...")
    missing_12h = evaluate_controlled_missingness(engine_12h, calibrator_12h, val_samples_12h, mode="12h")
    missing_6h = evaluate_controlled_missingness(engine_6h, calibrator_6h, val_samples_6h, mode="6h")
    
    with open(os.path.join(RESULTS_DIR, "missingness_robustness_12h.json"), "w") as f:
        json.dump(missing_12h, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "missingness_robustness_6h.json"), "w") as f:
        json.dump(missing_6h, f, indent=2)
        
    plot_missingness_robustness(missing_12h, os.path.join(RESULTS_DIR, "missingness_robustness_12h.png"), "12-Hour Model: Robustness to Controlled Artificial Missingness")
    plot_missingness_robustness(missing_6h, os.path.join(RESULTS_DIR, "missingness_robustness_6h.png"), "6-Hour Model: Robustness to Controlled Artificial Missingness")
    print("  -> Saved missingness robustness JSONs and PNG charts.")
    
    # 5. Structured Missingness
    print("\n[STEP 5] Evaluating Structured Clinical Missingness Scenarios...")
    structured_12h = evaluate_structured_missingness(engine_12h, calibrator_12h, val_samples_12h, mode="12h")
    
    # 6. Demographic & Clinical Subgroup Analysis
    print("\n[STEP 6] Evaluating Demographic & Subgroup Stratifications (Age, Sex, ICU Unit)...")
    subgroups_12h = evaluate_subgroups(engine_12h, calibrator_12h, val_samples_12h, patient_meta, mode="12h")
    
    with open(os.path.join(RESULTS_DIR, "subgroup_robustness.json"), "w") as f:
        json.dump(subgroups_12h, f, indent=2)
        
    plot_subgroup_chart(subgroups_12h['age_subgroups'], os.path.join(RESULTS_DIR, "age_robustness.png"), "12-Hour Model: Performance Across Age Subgroups")
    plot_subgroup_chart(subgroups_12h['sex_subgroups'], os.path.join(RESULTS_DIR, "sex_robustness.png"), "12-Hour Model: Performance Across Sex Subgroups")
    plot_subgroup_chart(subgroups_12h['icu_unit_subgroups'], os.path.join(RESULTS_DIR, "icu_robustness.png"), "12-Hour Model: Performance Across ICU Unit Subgroups")
    print("  -> Saved subgroup robustness JSON and PNG charts.")
    
    # 7. Input Perturbation Sensitivity
    print("\n[STEP 7] Performing Input Perturbation Analysis...")
    perturb_12h = evaluate_input_perturbations(engine_12h, val_samples_12h, mode="12h", n_samples=30)
    
    with open(os.path.join(RESULTS_DIR, "input_perturbation_robustness.json"), "w") as f:
        json.dump(perturb_12h, f, indent=2)
        
    plot_input_perturbations(perturb_12h, os.path.join(RESULTS_DIR, "input_perturbation_robustness.png"))
    print("  -> Saved input perturbation JSON and PNG chart.")
    
    # 8. Master Robustness Summary Report
    print("\n[STEP 8] Compiling Master Robustness Summary Report...")
    robustness_summary = {
        'phase': "Phase S — Robustness & Subgroup Validation",
        'checkpoints_verified': {
            '12h_sha256': h12,
            '6h_sha256': h6,
            'unmodified': True
        },
        'dataset_audit': audit_report,
        'missingness_robustness_12h': missing_12h,
        'missingness_robustness_6h': missing_6h,
        'structured_missingness_12h': structured_12h,
        'subgroup_stratification_12h': subgroups_12h,
        'input_perturbation_robustness': perturb_12h
    }
    
    with open(os.path.join(RESULTS_DIR, "robustness_summary.json"), "w") as f:
        json.dump(robustness_summary, f, indent=2)
    print("  -> Saved results/robustness_summary.json.")
    
    # Final Integrity Check
    h12_post = compute_file_sha256(CHECKPOINT_12H_PATH)
    h6_post = compute_file_sha256(CHECKPOINT_6H_PATH)
    assert h12_post == EXPECTED_SHA256_12H, "FATAL: 12h Checkpoint was modified!"
    assert h6_post == EXPECTED_SHA256_6H, "FATAL: 6h Checkpoint was modified!"
    print("\n[FINAL INTEGRITY] Production checkpoints verified 100% untouched.")
    
    print("\n" + "=" * 80)
    print("PHASE S ROBUSTNESS VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_all_robustness_validation()
