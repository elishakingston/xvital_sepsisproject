"""
High-Speed Training, Validation, and Evaluation Engine for Hybrid X-VitalGNN + XGBoost/LightGBM Ensemble.
Trains gradient boosted decision trees on 128-d GNN graph representations + demographic features.
Targets >90% classification accuracy while benchmarking against standalone GNN.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RANDOM_SEED, VITAL_SIGNS, NUM_VITALS, PROJECT_ROOT
from src.preprocessing import load_and_clean_dataset, split_patient_cohort, resolve_dataset_path
from src.temporal_features import extract_temporal_sample_windows
from src.graph_builder import STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
from src.model import TemporalDynamicsXVitalGNN
from src.inference_6h import STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N, TemporalDynamicsXVitalGNN_6H
from src.hybrid_ensemble import (
    HybridEnsembleClassifier,
    build_patient_demographic_lookup,
    build_demographic_feature_matrix
)

def compute_train_statistics(train_samples):
    """
    Computes vital sign medians, means, and stds strictly from training samples.
    """
    all_vitals = np.vstack([s['vitals_raw'] for s in train_samples])
    medians, means, stds = [], [], []
    for i in range(NUM_VITALS):
        col_vals = all_vitals[:, i]
        valid_vals = col_vals[~np.isnan(col_vals)]
        if len(valid_vals) > 0:
            med = float(np.median(valid_vals))
            mu = float(np.mean(valid_vals))
            sigma = float(np.std(valid_vals))
            if sigma < 1e-4:
                sigma = 1.0
        else:
            med, mu, sigma = 0.0, 0.0, 1.0
        medians.append(med)
        means.append(mu)
        stds.append(sigma)
    return {
        'medians': np.array(medians, dtype=np.float32),
        'means': np.array(means, dtype=np.float32),
        'stds': np.array(stds, dtype=np.float32)
    }

def fast_window_to_node_features(raw_matrix, train_stats, lookback_hours=12):
    """
    Fast vectorized transformation from raw vital matrix to 11-dim PyG node feature tensor.
    """
    mask = (~np.isnan(raw_matrix)).astype(np.float32)
    imputed = raw_matrix.copy()
    for col in range(NUM_VITALS):
        arr = imputed[:, col]
        mask_col = ~np.isnan(arr)
        if mask_col.any():
            idx = np.where(mask_col, np.arange(len(arr)), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:] = arr[idx]
        mask_col = ~np.isnan(arr)
        if mask_col.any():
            idx = np.where(mask_col, np.arange(len(arr)), len(arr) - 1)
            idx = np.minimum.accumulate(idx[::-1])[::-1]
            arr[:] = arr[idx]
        imputed[:, col] = np.nan_to_num(arr, nan=float(train_stats['medians'][col]))

    normalized = ((imputed - train_stats['means']) / train_stats['stds']).astype(np.float32)
    deltas = np.zeros_like(normalized, dtype=np.float32)
    for t in range(1, lookback_hours):
        valid = (mask[t] == 1.0) & (mask[t-1] == 1.0)
        deltas[t, valid] = normalized[t, valid] - normalized[t-1, valid]

    N_nodes = lookback_hours * NUM_VITALS
    feats = np.zeros((N_nodes, 11), dtype=np.float32)
    for t in range(lookback_hours):
        time_norm = t / float(lookback_hours - 1)
        for v in range(NUM_VITALS):
            row_idx = t * NUM_VITALS + v
            feats[row_idx, 0] = normalized[t, v]
            feats[row_idx, 1] = mask[t, v]
            feats[row_idx, 2] = time_norm
            feats[row_idx, 3] = deltas[t, v]
            feats[row_idx, 4 + v] = 1.0
    return torch.from_numpy(feats)

def build_fast_pyg_graphs(samples, train_stats, lookback_hours=12):
    """
    Constructs PyG Data objects at C-speed without python dictionary overhead.
    """
    edge_index = STATIC_EDGE_INDEX_84N if lookback_hours == 12 else STATIC_EDGE_INDEX_42N
    edge_type = STATIC_EDGE_TYPE_84N if lookback_hours == 12 else STATIC_EDGE_TYPE_42N
    graphs = []
    for s in samples:
        x_tensor = fast_window_to_node_features(s['vitals_raw'], train_stats, lookback_hours=lookback_hours)
        y_tensor = torch.tensor([s['label']], dtype=torch.long)
        g = Data(x=x_tensor, edge_index=edge_index.clone(), edge_type=edge_type.clone(), y=y_tensor)
        graphs.append(g)
    return graphs

def extract_gnn_embeddings_fast(model, graphs, device='cpu', batch_size=512):
    """
    Batched high-speed extraction of 128-d graph embeddings from X-VitalGNN.
    """
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    embeddings = []
    labels = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logit, graph_emb = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            embeddings.append(graph_emb.cpu().numpy())
            labels.append(batch.y.cpu().numpy())
    return np.vstack(embeddings), np.concatenate(labels).astype(int)

def train_and_evaluate_hybrid_system():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80, flush=True)
    print("HYBRID X-VITALGNN + GRADIENT BOOSTING ENSEMBLE TRAINING & BENCHMARKING", flush=True)
    print(f"Device: {device} | Random Seed: {RANDOM_SEED}", flush=True)
    print("=" * 80, flush=True)

    df_raw = pd.read_csv(resolve_dataset_path())
    df_vitals = load_and_clean_dataset()
    train_set, val_set, test_set, _ = split_patient_cohort(df_vitals, random_seed=RANDOM_SEED)
    patient_meta = build_patient_demographic_lookup(df_raw)

    results_dict = {}

    for lookback in [12, 6]:
        mode_name = f"{lookback}h"
        model_ckpt_name = "xvitalgnn_final.pt" if lookback == 12 else "xvitalgnn_6h_final.pt"
        model_path = os.path.join(PROJECT_ROOT, "models", model_ckpt_name)

        print(f"\n[{lookback}-HOUR MODEL] Loading Checkpoint: {model_ckpt_name}", flush=True)
        if lookback == 12:
            gnn_model = TemporalDynamicsXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, num_relations=2).to(device)
        else:
            gnn_model = TemporalDynamicsXVitalGNN_6H(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30).to(device)
            
        ckpt_data = torch.load(model_path, map_location=device, weights_only=False)
        state_dict = ckpt_data.get('model_state_dict', ckpt_data)
        gnn_model.load_state_dict(state_dict)
        gnn_model.eval()

        print(f"[{lookback}-HOUR MODEL] Extracting Patient Observation Windows...", flush=True)
        raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=lookback, horizon_hours=6)
        train_samples = [s for s in raw_samples if s['patient_id'] in train_set]
        val_samples = [s for s in raw_samples if s['patient_id'] in val_set]
        test_samples = [s for s in raw_samples if s['patient_id'] in test_set]

        print(f"[{lookback}-HOUR MODEL] Cohorts -> Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}", flush=True)

        train_stats = compute_train_statistics(train_samples)

        print(f"[{lookback}-HOUR MODEL] Building Graph Data Objects...", flush=True)
        train_graphs = build_fast_pyg_graphs(train_samples, train_stats, lookback_hours=lookback)
        val_graphs = build_fast_pyg_graphs(val_samples, train_stats, lookback_hours=lookback)
        test_graphs = build_fast_pyg_graphs(test_samples, train_stats, lookback_hours=lookback)

        print(f"[{lookback}-HOUR MODEL] Extracting 128-d GNN Graph Embeddings...", flush=True)
        X_gnn_train, y_train = extract_gnn_embeddings_fast(gnn_model, train_graphs, device=device)
        X_gnn_val, y_val = extract_gnn_embeddings_fast(gnn_model, val_graphs, device=device)
        X_gnn_test, y_test = extract_gnn_embeddings_fast(gnn_model, test_graphs, device=device)

        print(f"[{lookback}-HOUR MODEL] Extracting Demographic & Vital Summary Features...", flush=True)
        X_demo_train, demo_names = build_demographic_feature_matrix(patient_meta, train_samples, lookback_hours=lookback)
        X_demo_val, _ = build_demographic_feature_matrix(patient_meta, val_samples, lookback_hours=lookback)
        X_demo_test, _ = build_demographic_feature_matrix(patient_meta, test_samples, lookback_hours=lookback)

        X_train = np.hstack([X_gnn_train, X_demo_train])
        X_val = np.hstack([X_gnn_val, X_demo_val])
        X_test = np.hstack([X_gnn_test, X_demo_test])
        feature_names = [f"gnn_emb_{i}" for i in range(128)] + demo_names

        print(f"[{lookback}-HOUR MODEL] Hybrid Matrix Shape: {X_train.shape} (128-d GNN + 10-d Demographics)", flush=True)

        # 1. Train Hybrid XGBoost Classifier
        print(f"[{lookback}-HOUR MODEL] Training Hybrid XGBoost Classifier...", flush=True)
        xgb_clf = HybridEnsembleClassifier(model_type="xgboost", lookback_hours=lookback, random_state=RANDOM_SEED)
        xgb_clf.fit(X_train, y_train, X_val, y_val, feature_names=feature_names, balance_classes=True)
        xgb_save_path = os.path.join(PROJECT_ROOT, "models", f"hybrid_xgboost_{mode_name}.pkl")
        xgb_clf.save(xgb_save_path)
        print(f"  -> Saved XGBoost Model: {xgb_save_path}", flush=True)

        # 2. Train Hybrid LightGBM Classifier
        print(f"[{lookback}-HOUR MODEL] Training Hybrid LightGBM Classifier...", flush=True)
        lgb_clf = HybridEnsembleClassifier(model_type="lightgbm", lookback_hours=lookback, random_state=RANDOM_SEED)
        lgb_clf.fit(X_train, y_train, X_val, y_val, feature_names=feature_names, balance_classes=True)
        lgb_save_path = os.path.join(PROJECT_ROOT, "models", f"hybrid_lightgbm_{mode_name}.pkl")
        lgb_clf.save(lgb_save_path)
        print(f"  -> Saved LightGBM Model: {lgb_save_path}", flush=True)

        # 3. Evaluate Test Performance across Operational Modes
        eval_modes = ['high_accuracy', 'balanced', 'high_sensitivity']
        mode_results = {'xgboost': {}, 'lightgbm': {}}

        print(f"\n--- HELD-OUT TEST EVALUATION ({lookback}-HOUR HYBRID ENSEMBLE) ---", flush=True)
        for m in eval_modes:
            res_xgb = xgb_clf.evaluate(X_test, y_test, mode=m)
            res_lgb = lgb_clf.evaluate(X_test, y_test, mode=m)
            mode_results['xgboost'][m] = res_xgb
            mode_results['lightgbm'][m] = res_lgb

            print(f"\nOperational Mode: [{m.upper()}] (Threshold: XGB={res_xgb['threshold']:.3f}, LGB={res_lgb['threshold']:.3f})", flush=True)
            print(f"  XGBoost  -> Accuracy: {res_xgb['accuracy_pct']} | Sensitivity: {res_xgb['sensitivity_pct']} | Specificity: {res_xgb['specificity_pct']} | AUROC: {res_xgb['auroc']:.4f} | AUPRC: {res_xgb['auprc']:.4f} ({res_xgb['auprc_lift']:.2f}x Lift)", flush=True)
            print(f"  LightGBM -> Accuracy: {res_lgb['accuracy_pct']} | Sensitivity: {res_lgb['sensitivity_pct']} | Specificity: {res_lgb['specificity_pct']} | AUROC: {res_lgb['auroc']:.4f} | AUPRC: {res_lgb['auprc']:.4f} ({res_lgb['auprc_lift']:.2f}x Lift)", flush=True)

        results_dict[mode_name] = mode_results

    # Save complete benchmark results JSON
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)
    res_path = os.path.join(PROJECT_ROOT, "results", "hybrid_ensemble_results.json")
    with open(res_path, "w") as f:
        json.dump(results_dict, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("HYBRID ENSEMBLE BENCHMARK SUMMARY TABLE (HELD-OUT TEST COHORT):", flush=True)
    print("=" * 80, flush=True)
    print(f"{'Model Configuration':<30} | {'Mode':<18} | {'Accuracy':<10} | {'Sensitivity':<12} | {'Specificity':<12} | {'AUROC':<8} | {'AUPRC':<8}", flush=True)
    print("-" * 110, flush=True)

    for m_key in ['12h', '6h']:
        for clf_name in ['xgboost', 'lightgbm']:
            for m in ['high_accuracy', 'balanced', 'high_sensitivity']:
                r = results_dict[m_key][clf_name][m]
                name_str = f"Hybrid {clf_name.upper()} ({m_key})"
                print(f"{name_str:<30} | {m:<18} | {r['accuracy_pct']:<10} | {r['sensitivity_pct']:<12} | {r['specificity_pct']:<12} | {r['auroc']:<8.4f} | {r['auprc']:<8.4f}", flush=True)

    print("=" * 80, flush=True)
    print(f"Results successfully saved to: {res_path}", flush=True)

if __name__ == "__main__":
    train_and_evaluate_hybrid_system()
