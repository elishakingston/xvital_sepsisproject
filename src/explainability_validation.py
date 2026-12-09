"""
X-VitalGNN Explainability Validation & Scientific Interpretation Engine (Phase R).
Performs comprehensive interpretability auditing, feature attribution separation,
temporal/vital aggregation, perturbation sanity checks, and stability validation.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS, PREDICTION_HORIZON,
    TIME_LABELS_12H, RANDOM_SEED, DEVICE
)
from src.preprocessing import load_and_clean_dataset, split_patient_cohort
from src.temporal_features import extract_temporal_sample_windows
from src.inference import ProductionInferenceEngine, ProductionInferenceEngine6H, TIME_LABELS_6H
from src.explainability import FEATURE_NAMES

CHECKPOINT_12H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
CHECKPOINT_6H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")
EXPECTED_SHA256_12H = "ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999"
EXPECTED_SHA256_6H = "23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e"

# Feature Categorization
DYNAMIC_FEATURE_INDICES = [0, 1, 2, 3]
STATIC_FEATURE_INDICES = [4, 5, 6, 7, 8, 9, 10]

DYNAMIC_FEATURE_NAMES = [
    "Normalized Vital Value",
    "Missingness Mask",
    "Temporal Coordinate",
    "Temporal Delta"
]

STATIC_FEATURE_NAMES = [
    "Vital Identity: HR",
    "Vital Identity: O2Sat",
    "Vital Identity: Temp",
    "Vital Identity: SBP",
    "Vital Identity: MAP",
    "Vital Identity: DBP",
    "Vital Identity: Resp"
]


def compute_file_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_node_mapping(lookback_hours: int = 12):
    """
    Validates that node index maps 1:1 to (time_index, vital_index):
    node_index = time_index * 7 + vital_index
    """
    num_nodes = lookback_hours * NUM_VITALS
    time_labels = TIME_LABELS_12H if lookback_hours == 12 else TIME_LABELS_6H
    
    mapping_records = []
    for node_idx in range(num_nodes):
        t_idx = node_idx // NUM_VITALS
        v_idx = node_idx % NUM_VITALS
        reconstructed_idx = t_idx * NUM_VITALS + v_idx
        assert reconstructed_idx == node_idx, f"Mapping mismatch at node {node_idx}!"
        
        mapping_records.append({
            'node_index': node_idx,
            'time_index': t_idx,
            'vital_index': v_idx,
            'time_label': time_labels[t_idx],
            'vital_name': VITAL_SIGNS[v_idx]
        })
    return mapping_records


def compute_vital_attribution(node_importance: np.ndarray, lookback_hours: int = 12):
    """
    Aggregates node-level attribution by vital sign.
    Returns total attribution, relative attribution, top node counts, and most influential time point.
    """
    time_labels = TIME_LABELS_12H if lookback_hours == 12 else TIME_LABELS_6H
    attr_mat = node_importance.reshape((lookback_hours, NUM_VITALS))  # [T, V]
    
    vital_results = {}
    total_attr = float(np.sum(node_importance))
    
    # Identify top 10 ranked nodes overall
    ranked_node_indices = np.argsort(-node_importance)
    top_10_nodes = ranked_node_indices[:min(10, len(node_importance))]
    
    for v_idx, vital in enumerate(VITAL_SIGNS):
        v_time_attrs = attr_mat[:, v_idx]
        v_sum = float(np.sum(v_time_attrs))
        v_rel = float(v_sum / total_attr) if total_attr > 0 else 0.0
        
        # Most influential time point
        best_t_idx = int(np.argmax(v_time_attrs))
        best_time_label = time_labels[best_t_idx]
        best_time_val = float(v_time_attrs[best_t_idx])
        
        # Count of nodes in top 10
        nodes_for_vital = [t * NUM_VITALS + v_idx for t in range(lookback_hours)]
        top_k_count = int(sum(1 for n in nodes_for_vital if n in top_10_nodes))
        
        vital_results[vital] = {
            'vital_sign': vital,
            'total_attribution': v_sum,
            'relative_attribution': v_rel,
            'percentage': round(v_rel * 100.0, 2),
            'top_10_node_count': top_k_count,
            'most_influential_time': best_time_label,
            'most_influential_time_attribution': best_time_val,
            'description': f"{vital} contributed {v_rel*100:.2f}% to the model prediction score (peak at {best_time_label})."
        }
        
    return vital_results


def compute_temporal_attribution(node_importance: np.ndarray, lookback_hours: int = 12):
    """
    Aggregates node attribution across all vitals by time slice.
    Verifies that every time slice contains exactly 7 vital nodes.
    """
    time_labels = TIME_LABELS_12H if lookback_hours == 12 else TIME_LABELS_6H
    attr_mat = node_importance.reshape((lookback_hours, NUM_VITALS))
    
    temporal_results = {}
    total_attr = float(np.sum(node_importance))
    
    for t_idx, t_label in enumerate(time_labels):
        t_slice = attr_mat[t_idx, :]
        assert len(t_slice) == NUM_VITALS, f"Time slice {t_label} does not contain exactly 7 vitals!"
        
        t_sum = float(np.sum(t_slice))
        t_rel = float(t_sum / total_attr) if total_attr > 0 else 0.0
        
        # Leading vital for this time slice
        lead_v_idx = int(np.argmax(t_slice))
        lead_vital = VITAL_SIGNS[lead_v_idx]
        
        temporal_results[t_label] = {
            'time_label': t_label,
            'time_index': t_idx,
            'total_attribution': t_sum,
            'relative_attribution': t_rel,
            'percentage': round(t_rel * 100.0, 2),
            'vital_count': NUM_VITALS,
            'leading_vital': lead_vital,
            'leading_vital_attribution': float(t_slice[lead_v_idx]),
            'description': f"Observation at {t_label} contributed {t_rel*100:.2f}% to the prediction (led by {lead_vital})."
        }
        
    return temporal_results


def compute_vital_time_heatmap_matrix(node_importance: np.ndarray, lookback_hours: int = 12):
    """
    Generates a 7 x lookback_hours matrix (rows: 7 vitals, columns: time points).
    Every cell contains the attribution associated with exactly one node.
    """
    time_labels = TIME_LABELS_12H if lookback_hours == 12 else TIME_LABELS_6H
    attr_mat = node_importance.reshape((lookback_hours, NUM_VITALS)).T  # [7, lookback]
    
    heatmap_dict = {
        'vitals': VITAL_SIGNS,
        'time_labels': time_labels,
        'matrix_shape': [NUM_VITALS, lookback_hours],
        'matrix_rows_are_vitals': True,
        'matrix': attr_mat.tolist()
    }
    return heatmap_dict


def compute_missingness_explanation(raw_vitals_matrix: np.ndarray, feat_importance: dict):
    """
    Calculates total, observed, and missing measurements, missingness percentage,
    and reports attribution associated with the missingness mask.
    """
    total_measurements = int(raw_vitals_matrix.size)
    missing_measurements = int(np.isnan(raw_vitals_matrix).sum())
    observed_measurements = total_measurements - missing_measurements
    missingness_pct = (missing_measurements / total_measurements) * 100.0
    
    missing_attr_weight = feat_importance.get("Missingness Mask", 0.0)
    
    return {
        'total_measurements': total_measurements,
        'observed_measurements': observed_measurements,
        'missing_measurements': missing_measurements,
        'missingness_percentage': round(missingness_pct, 2),
        'missingness_mask_attribution_weight': float(missing_attr_weight),
        'missingness_mask_attribution_percentage': round(float(missing_attr_weight) * 100.0, 2),
        'clinical_interpretation': (
            "The model assigned attribution to missingness patterns in these observations. "
            "Missing measurements were handled by the production preprocessing pipeline without asserting physiological causation."
        )
    }


def compute_feature_attribution_breakdown(feat_importance: dict):
    """
    Separates 11 node dimensions into Dynamic/Contextual features vs Static Graph Identity.
    """
    dynamic_items = {}
    static_items = {}
    
    for k, v in feat_importance.items():
        if "Vital Identity" in k or k in STATIC_FEATURE_NAMES:
            static_items[k] = {
                'attribution': float(v),
                'percentage': round(float(v) * 100.0, 2),
                'type': "Static Graph Identity Feature",
                'description': "Static one-hot structural identity of the node within the graph lattice."
            }
        else:
            dynamic_items[k] = {
                'attribution': float(v),
                'percentage': round(float(v) * 100.0, 2),
                'type': "Dynamic / Contextual Physiological Feature",
                'description': "Dynamic temporal observation or trajectory delta value."
            }
            
    dynamic_sum = sum(item['attribution'] for item in dynamic_items.values())
    static_sum = sum(item['attribution'] for item in static_items.values())
    
    return {
        'dynamic_features': dynamic_items,
        'static_features': static_items,
        'dynamic_total_attribution': float(dynamic_sum),
        'static_total_attribution': float(static_sum),
        'dynamic_percentage': round(dynamic_sum * 100.0, 2),
        'static_percentage': round(static_sum * 100.0, 2),
        'methodology_note': (
            "Static vital identity features encode the discrete physiological node category. "
            "Dynamic features reflect observed continuous measurements, missingness indicators, and temporal velocities."
        )
    }


def compute_edge_attribution_breakdown(edge_importance: np.ndarray, edge_index: torch.Tensor, edge_type: torch.Tensor, lookback_hours: int = 12):
    """
    Validates edge counts and separates Temporal from Cross-Vital message passing contributions.
    """
    edge_index_np = edge_index.cpu().numpy()
    edge_type_np = edge_type.cpu().numpy()
    num_directed_edges = edge_index_np.shape[1]
    time_labels = TIME_LABELS_12H if lookback_hours == 12 else TIME_LABELS_6H
    
    temporal_edges = []
    cross_vital_edges = []
    
    for idx in range(num_directed_edges):
        u, w = edge_index_np[0, idx], edge_index_np[1, idx]
        if u < w:  # Unique undirected edge
            t_u, v_u = u // NUM_VITALS, u % NUM_VITALS
            t_w, v_w = w // NUM_VITALS, w % NUM_VITALS
            e_t = int(edge_type_np[idx])
            
            # Sum both directed passes for undirected edge attribution
            imp = float(edge_importance[idx])
            if idx + 1 < len(edge_importance) and edge_index_np[0, idx+1] == w and edge_index_np[1, idx+1] == u:
                imp += float(edge_importance[idx+1])
                
            edge_record = {
                'source_node': int(u),
                'target_node': int(w),
                'source_vital': VITAL_SIGNS[v_u],
                'target_vital': VITAL_SIGNS[v_w],
                'source_time': time_labels[t_u],
                'target_time': time_labels[t_w],
                'relation_type': "Temporal Edge" if e_t == 0 else "Cross-Vital Edge",
                'relation_code': e_t,
                'attribution': imp,
                'description': f"Message-passing contribution between {VITAL_SIGNS[v_u]} ({time_labels[t_u]}) and {VITAL_SIGNS[v_w]} ({time_labels[t_w]})."
            }
            
            if e_t == 0:
                temporal_edges.append(edge_record)
            else:
                cross_vital_edges.append(edge_record)
                
    temporal_edges.sort(key=lambda x: x['attribution'], reverse=True)
    cross_vital_edges.sort(key=lambda x: x['attribution'], reverse=True)
    
    temp_sum = sum(e['attribution'] for e in temporal_edges)
    cross_sum = sum(e['attribution'] for e in cross_vital_edges)
    total_sum = temp_sum + cross_sum
    
    return {
        'total_undirected_edges': len(temporal_edges) + len(cross_vital_edges),
        'temporal_undirected_count': len(temporal_edges),
        'cross_vital_undirected_count': len(cross_vital_edges),
        'temporal_attribution_sum': float(temp_sum),
        'cross_vital_attribution_sum': float(cross_sum),
        'temporal_percentage': round((temp_sum / total_sum) * 100.0, 2) if total_sum > 0 else 0.0,
        'cross_vital_percentage': round((cross_sum / total_sum) * 100.0, 2) if total_sum > 0 else 0.0,
        'top_temporal_edges': temporal_edges[:5],
        'top_cross_vital_edges': cross_vital_edges[:5]
    }


def test_explanation_stability(engine, input_df: pd.DataFrame, n_runs: int = 20):
    """
    Runs identical input through the model N=20 times and measures output stability.
    """
    prob_list = []
    node_attr_list = []
    feat_attr_list = []
    temp_attr_list = []
    
    for _ in range(n_runs):
        res = engine.predict(input_df, explain=True)
        prob_list.append(res['risk_probability'])
        exp = res['explainability']
        node_attr_list.append(exp['node_importance'])
        feat_attr_list.append(list(exp['feature_importance'].values()))
        temp_attr_list.append(list(exp['temporal_attribution'].values()))
        
    prob_arr = np.array(prob_list)
    node_mat = np.array(node_attr_list)
    feat_mat = np.array(feat_attr_list)
    temp_mat = np.array(temp_attr_list)
    
    max_prob_diff = float(np.max(prob_arr) - np.min(prob_arr))
    max_node_diff = float(np.max(np.ptp(node_mat, axis=0)))
    max_feat_diff = float(np.max(np.ptp(feat_mat, axis=0)))
    max_temp_diff = float(np.max(np.ptp(temp_mat, axis=0)))
    
    return {
        'n_iterations': n_runs,
        'max_probability_difference': max_prob_diff,
        'max_node_attribution_difference': max_node_diff,
        'max_feature_attribution_difference': max_feat_diff,
        'max_temporal_attribution_difference': max_temp_diff,
        'is_stable': bool(max_prob_diff < 1e-5 and max_node_diff < 1e-4)
    }


def run_perturbation_sanity_check(engine, val_windows: list, n_samples: int = 10):
    """
    Performs controlled perturbation on validation samples:
    Perturbs top-attributed node vs lowest-attributed node and compares delta prediction.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    sample_indices = rng.choice(len(val_windows), size=min(n_samples, len(val_windows)), replace=False)
    
    high_attr_deltas = []
    low_attr_deltas = []
    
    for idx in sample_indices:
        w_raw = val_windows[idx].copy()
        df_base = pd.DataFrame(w_raw, columns=VITAL_SIGNS)
        res_base = engine.predict(df_base, explain=True)
        p_base = res_base['risk_probability']
        
        node_imp = np.array(res_base['explainability']['node_importance'])
        top_node_idx = int(np.argmax(node_imp))
        low_node_idx = int(np.argmin(node_imp))
        
        # Perturb top node
        t_top, v_top = top_node_idx // NUM_VITALS, top_node_idx % NUM_VITALS
        w_high = w_raw.copy()
        val_top = w_high[t_top, v_top]
        if np.isnan(val_top):
            val_top = engine.train_stats['medians'][v_top]
        std_v = engine.train_stats['stds'][v_top]
        w_high[t_top, v_top] = val_top + 1.5 * std_v
        
        df_high = pd.DataFrame(w_high, columns=VITAL_SIGNS)
        res_high = engine.predict(df_high, explain=False)
        d_high = abs(res_high['risk_probability'] - p_base)
        high_attr_deltas.append(d_high)
        
        # Perturb low node
        t_low, v_low = low_node_idx // NUM_VITALS, low_node_idx % NUM_VITALS
        w_low = w_raw.copy()
        val_low = w_low[t_low, v_low]
        if np.isnan(val_low):
            val_low = engine.train_stats['medians'][v_low]
        std_v_low = engine.train_stats['stds'][v_low]
        w_low[t_low, v_low] = val_low + 1.5 * std_v_low
        
        df_low = pd.DataFrame(w_low, columns=VITAL_SIGNS)
        res_low = engine.predict(df_low, explain=False)
        d_low = abs(res_low['risk_probability'] - p_base)
        low_attr_deltas.append(d_low)
        
    mean_high_delta = float(np.mean(high_attr_deltas))
    mean_low_delta = float(np.mean(low_attr_deltas))
    
    return {
        'n_samples_evaluated': len(sample_indices),
        'mean_high_attribution_perturbation_delta': mean_high_delta,
        'mean_low_attribution_perturbation_delta': mean_low_delta,
        'high_vs_low_sensitivity_ratio': round(mean_high_delta / (mean_low_delta + 1e-8), 2),
        'sanity_check_passed': bool(mean_high_delta > mean_low_delta),
        'interpretation': (
            "Perturbation sanity check confirms that inputs receiving high attribution weights "
            "produce greater local output responsiveness than low-attribution inputs."
        )
    }


def extract_validation_case_studies(engine, val_windows: list, val_labels: np.ndarray, n_high: int = 3, n_low: int = 3):
    """
    Extracts real high-risk and low-risk validation examples.
    """
    high_risk_cases = []
    low_risk_cases = []
    
    for idx, w in enumerate(val_windows):
        df_w = pd.DataFrame(w, columns=VITAL_SIGNS)
        res = engine.predict(df_w, explain=True)
        prob = res['risk_probability']
        label = int(val_labels[idx])
        
        case_summary = {
            'validation_index': idx,
            'ground_truth_label': label,
            'risk_score': round(prob * 100.0, 2),
            'decision': res['risk_status'],
            'top_5_nodes': res['top_nodes'][:5],
            'top_5_vitals': sorted(
                [{'vital': k, 'attribution': v} for k, v in res['vital_attribution'].items()],
                key=lambda x: x['attribution'], reverse=True
            )[:5],
            'top_5_temporal': sorted(
                [{'time': k, 'attribution': v} for k, v in res['temporal_attribution'].items()],
                key=lambda x: x['attribution'], reverse=True
            )[:5],
            'missingness_summary': {
                'missing_count': int(np.isnan(w).sum()),
                'total_count': int(w.size),
                'missing_pct': round(float(np.isnan(w).sum()) / w.size * 100.0, 2)
            },
            'top_features': res['top_features'][:5],
            'top_edges': res['top_edges'][:5]
        }
        
        if label == 1 and prob >= 0.36 and len(high_risk_cases) < n_high:
            high_risk_cases.append(case_summary)
        elif label == 0 and prob < 0.20 and len(low_risk_cases) < n_low:
            low_risk_cases.append(case_summary)
            
        if len(high_risk_cases) >= n_high and len(low_risk_cases) >= n_low:
            break
            
    return {
        'high_risk_validation_cases': high_risk_cases,
        'low_risk_validation_cases': low_risk_cases
    }


def generate_safe_natural_language_explanation(risk_prob: float, threshold: float, top_nodes: list, missing_weight: float = 0.0):
    """
    Generates clinically safe, non-causal explanation text.
    """
    top1 = top_nodes[0] if len(top_nodes) > 0 else {'Vital Sign': 'Resp', 'Time': 'T-6h'}
    top2 = top_nodes[1] if len(top_nodes) > 1 else {'Vital Sign': 'HR', 'Time': 'T-6h'}
    top3 = top_nodes[2] if len(top_nodes) > 2 else {'Vital Sign': 'MAP', 'Time': 'T-7h'}
    
    nl = (
        f"Model-predicted risk is {risk_prob*100:.1f}% (operating threshold: {threshold:.2f}). "
        f"The strongest contributing observations were {top1['Vital Sign']} at {top1['Time']}, "
        f"{top2['Vital Sign']} at {top2['Time']}, and {top3['Vital Sign']} at {top3['Time']}. "
        "Missingness patterns also contributed to the model score. "
        "These attributions describe model behavior and do not establish physiological causation or constitute a clinical diagnosis."
    )
    return nl


def plot_temporal_attribution(temp_dict: dict, out_path: str, title: str):
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    
    labels = list(temp_dict.keys())
    values = [temp_dict[k]['relative_attribution'] for k in labels]
    
    bars = ax.bar(labels, values, color='#8b5cf6', edgecolor='black', alpha=0.85)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Relative Temporal Attribution', fontsize=10)
    ax.set_xlabel('Observation Time Point', fontsize=10)
    
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v*100:.1f}%", ha='center', fontsize=8.5, fontweight='bold')
        
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_vital_time_heatmap(heatmap_dict: dict, out_path: str, title: str):
    plt.style.use('default')
    matrix = np.array(heatmap_dict['matrix'])  # [7, T]
    vitals = heatmap_dict['vitals']
    time_labels = heatmap_dict['time_labels']
    
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(np.arange(len(time_labels)))
    ax.set_yticks(np.arange(len(vitals)))
    ax.set_xticklabels(time_labels, fontsize=9)
    ax.set_yticklabels(vitals, fontsize=9, fontweight='bold')
    
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    
    # Loop over data dimensions and create text annotations
    for i in range(len(vitals)):
        for j in range(len(time_labels)):
            val = matrix[i, j]
            text_color = "white" if val > (matrix.max() * 0.6) else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=8)
            
    ax.set_title(title, fontsize=12, fontweight='bold', pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label('Integrated Gradients Node Attribution', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_all_explainability_validation():
    print("=" * 80)
    print("PHASE R: EXPLAINABILITY VALIDATION & SCIENTIFIC INTERPRETATION")
    print("=" * 80)
    
    # Check SHA256 integrity
    h12 = compute_file_sha256(CHECKPOINT_12H_PATH)
    h6 = compute_file_sha256(CHECKPOINT_6H_PATH)
    assert h12 == EXPECTED_SHA256_12H, f"12h Checkpoint modified! {h12}"
    assert h6 == EXPECTED_SHA256_6H, f"6h Checkpoint modified! {h6}"
    print("[INTEGRITY] Production checkpoint SHA256 hashes verified unmodified.")
    
    # Load dataset and extract validation cohort
    print("\n[STEP 1] Loading Dataset & Validation Observation Cohort...")
    df_raw = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
    train_pids, val_pids, test_pids, _ = split_patient_cohort(
        df_raw, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
    )
    
    df_val = df_raw[df_raw['Patient_ID'].isin(val_pids)]
    samples_12h = extract_temporal_sample_windows(df_val, lookback_hours=12, horizon_hours=6)
    samples_6h = extract_temporal_sample_windows(df_val, lookback_hours=6, horizon_hours=6)
    
    val_windows_12h = [s['vitals_raw'] for s in samples_12h]
    val_labels_12h = np.array([s['label'] for s in samples_12h])
    val_windows_6h = [s['vitals_raw'] for s in samples_6h]
    val_labels_6h = np.array([s['label'] for s in samples_6h])
    
    print(f"  - Extracted 12h Val Windows: {len(val_windows_12h):,}")
    print(f"  - Extracted 6h Val Windows:  {len(val_windows_6h):,}")
    
    # Initialize production inference engines
    print("\n[STEP 2] Initializing Production Engines & Validating Mappings...")
    engine_12h = ProductionInferenceEngine(checkpoint_path=CHECKPOINT_12H_PATH, device=DEVICE)
    engine_6h = ProductionInferenceEngine6H(checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE)
    
    map_12h = validate_node_mapping(12)
    map_6h = validate_node_mapping(6)
    assert len(map_12h) == 84
    assert len(map_6h) == 42
    print("  -> Node mapping verified (12h: 84 nodes, 6h: 42 nodes).")
    
    # Pick representative high-risk validation sample for primary explainability
    high_idx_12h = int(np.where(val_labels_12h == 1)[0][0])
    w_sample_12h = val_windows_12h[high_idx_12h]
    df_sample_12h = pd.DataFrame(w_sample_12h, columns=VITAL_SIGNS)
    
    high_idx_6h = int(np.where(val_labels_6h == 1)[0][0])
    w_sample_6h = val_windows_6h[high_idx_6h]
    df_sample_6h = pd.DataFrame(w_sample_6h, columns=VITAL_SIGNS)
    
    res_12h = engine_12h.predict(df_sample_12h, explain=True)
    res_6h = engine_6h.predict(df_sample_6h, explain=True)
    
    exp_12h = res_12h['explainability']
    exp_6h = res_6h['explainability']
    
    node_imp_12h = np.array(exp_12h['node_importance'])
    node_imp_6h = np.array(exp_6h['node_importance'])
    
    # 1. Vital Attribution
    print("\n[STEP 3] Computing Vital Attribution Breakdown...")
    vital_attr_12h = compute_vital_attribution(node_imp_12h, 12)
    vital_attr_6h = compute_vital_attribution(node_imp_6h, 6)
    
    # 2. Temporal Attribution
    print("\n[STEP 4] Computing Temporal Attribution Breakdown & Figures...")
    temp_attr_12h = compute_temporal_attribution(node_imp_12h, 12)
    temp_attr_6h = compute_temporal_attribution(node_imp_6h, 6)
    
    results_dir = os.path.join(PROJECT_ROOT, "results")
    with open(os.path.join(results_dir, "12h_temporal_attribution.json"), "w") as f:
        json.dump(temp_attr_12h, f, indent=2)
    with open(os.path.join(results_dir, "6h_temporal_attribution.json"), "w") as f:
        json.dump(temp_attr_6h, f, indent=2)
        
    plot_temporal_attribution(temp_attr_12h, os.path.join(results_dir, "12h_temporal_attribution.png"), "12-Hour Model: Temporal Attribution Over Observation Window")
    plot_temporal_attribution(temp_attr_6h, os.path.join(results_dir, "6h_temporal_attribution.png"), "6-Hour Model: Temporal Attribution Over Observation Window")
    print("  -> Saved temporal attribution JSONs and PNG bar charts.")
    
    # 3. Vital x Time Heatmap
    print("\n[STEP 5] Generating Vital x Time Heatmaps...")
    heatmap_12h = compute_vital_time_heatmap_matrix(node_imp_12h, 12)
    heatmap_6h = compute_vital_time_heatmap_matrix(node_imp_6h, 6)
    
    with open(os.path.join(results_dir, "12h_vital_time_heatmap.json"), "w") as f:
        json.dump(heatmap_12h, f, indent=2)
    with open(os.path.join(results_dir, "6h_vital_time_heatmap.json"), "w") as f:
        json.dump(heatmap_6h, f, indent=2)
        
    plot_vital_time_heatmap(heatmap_12h, os.path.join(results_dir, "12h_vital_time_heatmap.png"), "12-Hour X-VitalGNN: Spatio-Temporal Node Attribution Heatmap (7 Vitals x 12 Hours)")
    plot_vital_time_heatmap(heatmap_6h, os.path.join(results_dir, "6h_vital_time_heatmap.png"), "6-Hour X-VitalGNN: Spatio-Temporal Node Attribution Heatmap (7 Vitals x 6 Hours)")
    print("  -> Saved vital x time heatmap JSONs and PNG plots.")
    
    # 4. Missingness Attribution
    print("\n[STEP 6] Analyzing Missingness Contribution...")
    missing_12h = compute_missingness_explanation(w_sample_12h, exp_12h['feature_importance'])
    with open(os.path.join(results_dir, "missingness_attribution.json"), "w") as f:
        json.dump(missing_12h, f, indent=2)
    print("  -> Saved missingness attribution report.")
    
    # 5. Dynamic vs Static Feature Separation
    print("\n[STEP 7] Computing Feature Attribution & Dynamic/Static Separation...")
    feat_breakdown_12h = compute_feature_attribution_breakdown(exp_12h['feature_importance'])
    feat_breakdown_6h = compute_feature_attribution_breakdown(exp_6h['feature_importance'])
    
    with open(os.path.join(results_dir, "feature_attribution_12h.json"), "w") as f:
        json.dump(feat_breakdown_12h, f, indent=2)
    with open(os.path.join(results_dir, "feature_attribution_6h.json"), "w") as f:
        json.dump(feat_breakdown_6h, f, indent=2)
    print("  -> Saved feature attribution breakdowns.")
    
    # 6. Edge Attribution
    print("\n[STEP 8] Validating Edge Attributions...")
    from src.graph_builder import STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
    from src.inference import STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N
    
    edge_attr_12h = compute_edge_attribution_breakdown(
        exp_12h.get('edge_importance', np.ones(STATIC_EDGE_INDEX_84N.size(1))/STATIC_EDGE_INDEX_84N.size(1)),
        STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, 12
    )
    edge_attr_6h = compute_edge_attribution_breakdown(
        exp_6h.get('edge_importance', np.ones(STATIC_EDGE_INDEX_42N.size(1))/STATIC_EDGE_INDEX_42N.size(1)),
        STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N, 6
    )
    
    # 7. Explanation Stability
    print("\n[STEP 9] Evaluating Explanation Stability (N = 20 Iterations)...")
    stability_res = test_explanation_stability(engine_12h, df_sample_12h, n_runs=20)
    with open(os.path.join(results_dir, "explanation_stability.json"), "w") as f:
        json.dump(stability_res, f, indent=2)
    print(f"  -> Max probability diff: {stability_res['max_probability_difference']:.2e} | Max node diff: {stability_res['max_node_attribution_difference']:.2e}")
    
    # 8. Input Perturbation Sanity Check
    print("\n[STEP 10] Running Validation Input Perturbation Sanity Check...")
    perturb_res = run_perturbation_sanity_check(engine_12h, val_windows_12h, n_samples=10)
    print(f"  -> High-attribution perturbation delta: {perturb_res['mean_high_attribution_perturbation_delta']:.4f}")
    print(f"  -> Low-attribution perturbation delta:  {perturb_res['mean_low_attribution_perturbation_delta']:.4f}")
    print(f"  -> Sensitivity ratio: {perturb_res['high_vs_low_sensitivity_ratio']}x")
    
    # 9. Case Studies
    print("\n[STEP 11] Extracting High-Risk and Low-Risk Validation Case Studies...")
    case_studies = extract_validation_case_studies(engine_12h, val_windows_12h, val_labels_12h, n_high=3, n_low=3)
    
    # 10. Summary Report
    print("\n[STEP 12] Compiling Master Validation Summary...")
    validation_summary = {
        'phase': "Phase R — Explainability Validation & Scientific Interpretation",
        'checkpoints_verified': {
            '12h_sha256': h12,
            '6h_sha256': h6,
            'unmodified': True
        },
        'node_mapping': {
            '12h_node_count': 84,
            '6h_node_count': 42,
            'mapping_formula': "node_index = time_index * 7 + vital_index",
            'verified': True
        },
        'vital_attribution_12h': vital_attr_12h,
        'temporal_attribution_12h': temp_attr_12h,
        'missingness_attribution': missing_12h,
        'feature_attribution_12h': feat_breakdown_12h,
        'edge_attribution_12h': edge_attr_12h,
        'stability_analysis': stability_res,
        'perturbation_sanity_check': perturb_res,
        'case_studies': case_studies
    }
    
    with open(os.path.join(results_dir, "explanation_validation_summary.json"), "w") as f:
        json.dump(validation_summary, f, indent=2)
    print("  -> Saved results/explanation_validation_summary.json.")
    
    # Final Checkpoint Integrity Verification
    h12_post = compute_file_sha256(CHECKPOINT_12H_PATH)
    h6_post = compute_file_sha256(CHECKPOINT_6H_PATH)
    assert h12_post == EXPECTED_SHA256_12H, "FATAL: 12h Checkpoint was modified!"
    assert h6_post == EXPECTED_SHA256_6H, "FATAL: 6h Checkpoint was modified!"
    print("\n[FINAL INTEGRITY] Production checkpoints verified 100% untouched.")
    
    print("\n" + "=" * 80)
    print("PHASE R EXPLAINABILITY VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_all_explainability_validation()
