"""
X-VitalGNN Patient-Level Statistical Validation & Uncertainty Estimation (Phase P)
Provides reproducible patient-level cluster bootstrapping and 95% percentile confidence intervals.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

def compute_cohort_metrics(y_true, y_prob, y_pred):
    """
    Computes standard clinical performance metrics for a cohort:
    - Accuracy, Sensitivity, Specificity, Precision, F1-Score, AUROC, AUPRC, Brier Score.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = np.asarray(y_pred)
    
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2))
    
    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))
    else:
        auroc = np.nan
        auprc = np.nan
        
    prev = float(np.mean(y_true)) if len(y_true) > 0 else 0.0
    auprc_lift = auprc / prev if (prev > 0 and not np.isnan(auprc)) else np.nan
    
    return {
        'accuracy': acc,
        'sensitivity': sens,
        'specificity': spec,
        'precision': prec,
        'f1_score': f1,
        'auroc': auroc,
        'auprc': auprc,
        'brier': brier,
        'prevalence': prev,
        'auprc_lift': auprc_lift,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

def confidence_interval(values, alpha=0.05):
    """
    Computes empirical percentile confidence interval:
    Lower = 100 * (alpha / 2) percentile (2.5%)
    Upper = 100 * (1 - alpha / 2) percentile (97.5%)
    """
    vals = np.asarray(values)
    vals_clean = vals[~np.isnan(vals)]
    if len(vals_clean) == 0:
        return np.nan, np.nan
    lower = float(np.percentile(vals_clean, 100 * (alpha / 2.0)))
    upper = float(np.percentile(vals_clean, 100 * (1.0 - alpha / 2.0)))
    return lower, upper

def patient_level_bootstrap(
    pids_all, y_true_all, y_prob_all, y_pred_all, unique_pids,
    n_bootstrap=2000, random_seed=42, alpha=0.05
):
    """
    Performs patient-level cluster bootstrapping with replacement.
    Ensures that all temporal observation windows from a sampled patient stay clustered together.
    """
    rng = np.random.RandomState(random_seed)
    unique_pids = np.asarray(unique_pids)
    n_patients = len(unique_pids)
    
    pids_all = np.asarray(pids_all)
    y_true_all = np.asarray(y_true_all)
    y_prob_all = np.asarray(y_prob_all)
    y_pred_all = np.asarray(y_pred_all)
    
    # Pre-index patient window locations for O(1) clustering
    pid_to_indices = {}
    for idx, pid in enumerate(pids_all):
        if pid not in pid_to_indices:
            pid_to_indices[pid] = []
        pid_to_indices[pid].append(idx)
        
    bootstrap_records = []
    invalid_replicates = 0
    
    for b in range(n_bootstrap):
        sampled_pids = rng.choice(unique_pids, size=n_patients, replace=True)
        sampled_indices = []
        for pid in sampled_pids:
            if pid in pid_to_indices:
                sampled_indices.extend(pid_to_indices[pid])
                
        if len(sampled_indices) == 0:
            invalid_replicates += 1
            continue
            
        b_y_true = y_true_all[sampled_indices]
        b_y_prob = y_prob_all[sampled_indices]
        b_y_pred = y_pred_all[sampled_indices]
        
        # Guard against single-class bootstrap resamples
        if len(np.unique(b_y_true)) < 2 or np.sum(b_y_true == 1) == 0:
            invalid_replicates += 1
            continue
            
        metrics = compute_cohort_metrics(b_y_true, b_y_prob, b_y_pred)
        if not np.isnan(metrics['auroc']) and not np.isnan(metrics['auprc']):
            bootstrap_records.append(metrics)
        else:
            invalid_replicates += 1
            
    df_boot = pd.DataFrame(bootstrap_records)
    point_est = compute_cohort_metrics(y_true_all, y_prob_all, y_pred_all)
    
    summary = {}
    metric_keys = [
        'accuracy', 'sensitivity', 'specificity', 'precision',
        'f1_score', 'auroc', 'auprc', 'brier', 'prevalence', 'auprc_lift'
    ]
    
    for k in metric_keys:
        vals = df_boot[k].values
        ci_lo, ci_hi = confidence_interval(vals, alpha=alpha)
        summary[k] = {
            'point_estimate': float(point_est[k]),
            'ci_lower': ci_lo,
            'ci_upper': ci_hi,
            'std_error': float(np.std(vals)),
            'bootstrap_mean': float(np.mean(vals)),
            'bootstrap_median': float(np.median(vals))
        }
        
    return summary, df_boot, point_est, invalid_replicates
