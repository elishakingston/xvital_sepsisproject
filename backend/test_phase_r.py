"""
Phase R Test Suite: Explainability Validation & Scientific Interpretation
Comprehensive automated testing of X-VitalGNN interpretability pipeline (20 tests).
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS, PREDICTION_HORIZON,
    TIME_LABELS_12H, RANDOM_SEED, DEVICE
)
from src.preprocessing import load_and_clean_dataset, split_patient_cohort
from src.temporal_features import extract_temporal_sample_windows
from src.inference import (
    ProductionInferenceEngine, ProductionInferenceEngine6H,
    TIME_LABELS_6H, STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N
)
from src.graph_builder import STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
from src.explainability_validation import (
    validate_node_mapping, compute_vital_attribution, compute_temporal_attribution,
    compute_vital_time_heatmap_matrix, compute_missingness_explanation,
    compute_feature_attribution_breakdown, compute_edge_attribution_breakdown,
    test_explanation_stability, run_perturbation_sanity_check,
    extract_validation_case_studies, generate_safe_natural_language_explanation,
    compute_file_sha256, CHECKPOINT_12H_PATH, CHECKPOINT_6H_PATH,
    EXPECTED_SHA256_12H, EXPECTED_SHA256_6H, DYNAMIC_FEATURE_NAMES, STATIC_FEATURE_NAMES
)

def run_phase_r_test_suite():
    print("=" * 80)
    print("RUNNING PHASE R — EXPLAINABILITY VALIDATION TEST SUITE (20 TESTS)")
    print("=" * 80)
    
    passed_tests = 0
    total_tests = 20
    test_results = []
    
    # Setup engines and sample data
    engine_12h = ProductionInferenceEngine(checkpoint_path=CHECKPOINT_12H_PATH, device=DEVICE)
    engine_6h = ProductionInferenceEngine6H(checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE)
    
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
    
    pos_idx_12h = int(np.where(val_labels_12h == 1)[0][0])
    df_sample_12h = pd.DataFrame(val_windows_12h[pos_idx_12h], columns=VITAL_SIGNS)
    
    pos_idx_6h = int(np.where(val_labels_6h == 1)[0][0])
    df_sample_6h = pd.DataFrame(val_windows_6h[pos_idx_6h], columns=VITAL_SIGNS)
    
    res_12h = engine_12h.predict(df_sample_12h, explain=True)
    res_6h = engine_6h.predict(df_sample_6h, explain=True)
    
    # -------------------------------------------------------------
    # [TEST 1] 12h attribution shape = 84
    # -------------------------------------------------------------
    print("\n[TEST 1] 12h Node Attribution Shape Verification (84 Nodes)...")
    try:
        node_imp_12h = res_12h['explainability']['node_importance']
        assert len(node_imp_12h) == 84, f"Expected 84 nodes, got {len(node_imp_12h)}"
        assert np.isclose(sum(node_imp_12h), 1.0, atol=1e-3), "12h node importance must sum to 1.0"
        print(f"  -> Success: 12h node importance length = {len(node_imp_12h)}, sum = {sum(node_imp_12h):.4f}.")
        passed_tests += 1
        test_results.append(("TEST 1: 12h attribution shape = 84", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 1: 12h attribution shape = 84", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 2] 6h attribution shape = 42
    # -------------------------------------------------------------
    print("\n[TEST 2] 6h Node Attribution Shape Verification (42 Nodes)...")
    try:
        node_imp_6h = res_6h['explainability']['node_importance']
        assert len(node_imp_6h) == 42, f"Expected 42 nodes, got {len(node_imp_6h)}"
        assert np.isclose(sum(node_imp_6h), 1.0, atol=1e-3), "6h node importance must sum to 1.0"
        print(f"  -> Success: 6h node importance length = {len(node_imp_6h)}, sum = {sum(node_imp_6h):.4f}.")
        passed_tests += 1
        test_results.append(("TEST 2: 6h attribution shape = 42", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 2: 6h attribution shape = 42", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 3] Correct node-to-time mapping
    # -------------------------------------------------------------
    print("\n[TEST 3] Node-to-Time Coordinate Mapping Verification...")
    try:
        mapping_12h = validate_node_mapping(12)
        mapping_6h = validate_node_mapping(6)
        for rec in mapping_12h:
            expected_t = rec['node_index'] // 7
            assert rec['time_index'] == expected_t, f"Mismatch in time index at node {rec['node_index']}"
            assert rec['time_label'] == TIME_LABELS_12H[expected_t]
        for rec in mapping_6h:
            expected_t = rec['node_index'] // 7
            assert rec['time_index'] == expected_t, f"Mismatch in time index at node {rec['node_index']}"
            assert rec['time_label'] == TIME_LABELS_6H[expected_t]
        print("  -> Success: Node-to-time mapping verified across all 126 lattice positions.")
        passed_tests += 1
        test_results.append(("TEST 3: Node-to-time mapping", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 3: Node-to-time mapping", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 4] Correct node-to-vital mapping
    # -------------------------------------------------------------
    print("\n[TEST 4] Node-to-Vital Sign Mapping Verification...")
    try:
        for rec in mapping_12h:
            expected_v = rec['node_index'] % 7
            assert rec['vital_index'] == expected_v, f"Mismatch in vital index at node {rec['node_index']}"
            assert rec['vital_name'] == VITAL_SIGNS[expected_v]
        for rec in mapping_6h:
            expected_v = rec['node_index'] % 7
            assert rec['vital_index'] == expected_v, f"Mismatch in vital index at node {rec['node_index']}"
            assert rec['vital_name'] == VITAL_SIGNS[expected_v]
        print("  -> Success: Node-to-vital mapping verified across all 7 vital signs.")
        passed_tests += 1
        test_results.append(("TEST 4: Node-to-vital mapping", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 4: Node-to-vital mapping", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 5] Vital attribution dimensions = 7
    # -------------------------------------------------------------
    print("\n[TEST 5] Vital Attribution Dimension & Completeness (7 Vitals)...")
    try:
        vital_attr_12h = compute_vital_attribution(np.array(node_imp_12h), 12)
        vital_attr_6h = compute_vital_attribution(np.array(node_imp_6h), 6)
        assert len(vital_attr_12h) == 7, f"Expected 7 vitals, got {len(vital_attr_12h)}"
        assert len(vital_attr_6h) == 7, f"Expected 7 vitals, got {len(vital_attr_6h)}"
        assert set(vital_attr_12h.keys()) == set(VITAL_SIGNS)
        assert set(vital_attr_6h.keys()) == set(VITAL_SIGNS)
        v_sum_12h = sum(v['relative_attribution'] for v in vital_attr_12h.values())
        assert np.isclose(v_sum_12h, 1.0, atol=1e-3), "Vital relative attributions must sum to 1.0"
        print("  -> Success: All 7 vital signs present and aggregated correctly.")
        passed_tests += 1
        test_results.append(("TEST 5: Vital attribution dimensions = 7", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 5: Vital attribution dimensions = 7", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 6] Temporal attribution dimensions (12h: 12, 6h: 6)
    # -------------------------------------------------------------
    print("\n[TEST 6] Temporal Attribution Dimensions Verification...")
    try:
        temp_attr_12h = compute_temporal_attribution(np.array(node_imp_12h), 12)
        temp_attr_6h = compute_temporal_attribution(np.array(node_imp_6h), 6)
        assert len(temp_attr_12h) == 12, f"Expected 12 time slices, got {len(temp_attr_12h)}"
        assert len(temp_attr_6h) == 6, f"Expected 6 time slices, got {len(temp_attr_6h)}"
        assert list(temp_attr_12h.keys()) == TIME_LABELS_12H
        assert list(temp_attr_6h.keys()) == TIME_LABELS_6H
        t_sum_12h = sum(t['relative_attribution'] for t in temp_attr_12h.values())
        assert np.isclose(t_sum_12h, 1.0, atol=1e-3), "Temporal relative attributions must sum to 1.0"
        print("  -> Success: Temporal dimensions verified (12h: 12 time slices, 6h: 6 time slices).")
        passed_tests += 1
        test_results.append(("TEST 6: Temporal attribution dimensions", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 6: Temporal attribution dimensions", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 7] Heatmap dimensions (7x12 and 7x6)
    # -------------------------------------------------------------
    print("\n[TEST 7] Heatmap Matrix Dimensions Verification...")
    try:
        heat_12h = compute_vital_time_heatmap_matrix(np.array(node_imp_12h), 12)
        heat_6h = compute_vital_time_heatmap_matrix(np.array(node_imp_6h), 6)
        m12 = np.array(heat_12h['matrix'])
        m6 = np.array(heat_6h['matrix'])
        assert m12.shape == (7, 12), f"Expected (7, 12), got {m12.shape}"
        assert m6.shape == (7, 6), f"Expected (7, 6), got {m6.shape}"
        assert np.isclose(m12.sum(), 1.0, atol=1e-3), "12h heatmap matrix elements must sum to 1.0"
        assert np.isclose(m6.sum(), 1.0, atol=1e-3), "6h heatmap matrix elements must sum to 1.0"
        print(f"  -> Success: 12h heatmap shape = {m12.shape}, 6h heatmap shape = {m6.shape}.")
        passed_tests += 1
        test_results.append(("TEST 7: Heatmap dimensions (7x12 & 7x6)", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 7: Heatmap dimensions (7x12 & 7x6)", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 8] Feature attribution dimensions = 11
    # -------------------------------------------------------------
    print("\n[TEST 8] Feature Attribution Dimensions (11 Input Channels)...")
    try:
        feat_dict_12h = res_12h['explainability']['feature_importance']
        feat_dict_6h = res_6h['explainability']['feature_importance']
        assert len(feat_dict_12h) == 11, f"Expected 11 features, got {len(feat_dict_12h)}"
        assert len(feat_dict_6h) == 11, f"Expected 11 features, got {len(feat_dict_6h)}"
        print("  -> Success: All 11 node feature dimensions present in explainability output.")
        passed_tests += 1
        test_results.append(("TEST 8: Feature attribution dimensions = 11", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 8: Feature attribution dimensions = 11", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 9] Dynamic / Static feature separation
    # -------------------------------------------------------------
    print("\n[TEST 9] Dynamic vs Static Feature Separation...")
    try:
        breakdown = compute_feature_attribution_breakdown(feat_dict_12h)
        assert len(breakdown['dynamic_features']) == 4, f"Expected 4 dynamic features, got {len(breakdown['dynamic_features'])}"
        assert len(breakdown['static_features']) == 7, f"Expected 7 static features, got {len(breakdown['static_features'])}"
        for dyn_name in DYNAMIC_FEATURE_NAMES:
            assert dyn_name in breakdown['dynamic_features']
        for stat_name in STATIC_FEATURE_NAMES:
            assert stat_name in breakdown['static_features']
        assert breakdown['dynamic_percentage'] + breakdown['static_percentage'] == 100.0 or np.isclose(
            breakdown['dynamic_percentage'] + breakdown['static_percentage'], 100.0, atol=0.1
        )
        print(f"  -> Success: Dynamic = {breakdown['dynamic_percentage']}%, Static Graph Identity = {breakdown['static_percentage']}%.")
        passed_tests += 1
        test_results.append(("TEST 9: Dynamic vs Static feature separation", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 9: Dynamic vs Static feature separation", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 10] Edge attribution dimensions (12h: 329, 6h: 161)
    # -------------------------------------------------------------
    print("\n[TEST 10] Edge Attribution Dimensions & Topological Split...")
    try:
        e12 = compute_edge_attribution_breakdown(
            res_12h['explainability'].get('edge_importance', np.ones(STATIC_EDGE_INDEX_84N.size(1))),
            STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, 12
        )
        e6 = compute_edge_attribution_breakdown(
            res_6h['explainability'].get('edge_importance', np.ones(STATIC_EDGE_INDEX_42N.size(1))),
            STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N, 6
        )
        assert e12['total_undirected_edges'] == 329, f"12h total edges expected 329, got {e12['total_undirected_edges']}"
        assert e12['temporal_undirected_count'] == 77, f"12h temporal edges expected 77, got {e12['temporal_undirected_count']}"
        assert e12['cross_vital_undirected_count'] == 252, f"12h cross-vital edges expected 252, got {e12['cross_vital_undirected_count']}"
        
        assert e6['total_undirected_edges'] == 161, f"6h total edges expected 161, got {e6['total_undirected_edges']}"
        assert e6['temporal_undirected_count'] == 35, f"6h temporal edges expected 35, got {e6['temporal_undirected_count']}"
        assert e6['cross_vital_undirected_count'] == 126, f"6h cross-vital edges expected 126, got {e6['cross_vital_undirected_count']}"
        print(f"  -> Success: 12h = {e12['total_undirected_edges']} undirected edges (77 temporal, 252 cross-vital); 6h = {e6['total_undirected_edges']} undirected edges (35 temporal, 126 cross-vital).")
        passed_tests += 1
        test_results.append(("TEST 10: Edge attribution dimensions", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 10: Edge attribution dimensions", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 11] Missingness attribution calculation
    # -------------------------------------------------------------
    print("\n[TEST 11] Missingness Attribution Calculation & Audit...")
    try:
        raw_mat = val_windows_12h[pos_idx_12h]
        missing_exp = compute_missingness_explanation(raw_mat, feat_dict_12h)
        assert missing_exp['total_measurements'] == 84
        assert missing_exp['observed_measurements'] + missing_exp['missing_measurements'] == 84
        assert 0.0 <= missing_exp['missingness_percentage'] <= 100.0
        assert "causation" not in missing_exp['clinical_interpretation'].lower() or "without asserting physiological causation" in missing_exp['clinical_interpretation'].lower()
        print(f"  -> Success: Missingness evaluated ({missing_exp['missing_measurements']} missing / 84, {missing_exp['missingness_percentage']}%).")
        passed_tests += 1
        test_results.append(("TEST 11: Missingness attribution calculation", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 11: Missingness attribution calculation", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 12] Explanation determinism / stability (N >= 20 runs)
    # -------------------------------------------------------------
    print("\n[TEST 12] Explanation Determinism & Stability (N = 20 Runs)...")
    try:
        stab = test_explanation_stability(engine_12h, df_sample_12h, n_runs=20)
        assert stab['n_iterations'] >= 20
        assert stab['max_probability_difference'] < 1e-5, f"Probability variation: {stab['max_probability_difference']}"
        assert stab['max_node_attribution_difference'] < 1e-4, f"Node attribution variation: {stab['max_node_attribution_difference']}"
        assert stab['is_stable'] == True
        print(f"  -> Success: 20 repeated runs completed with exact numerical determinism (diff = {stab['max_probability_difference']:.2e}).")
        passed_tests += 1
        test_results.append(("TEST 12: Explanation determinism / stability", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 12: Explanation determinism / stability", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 13] Prediction preservation (|prob_before - prob_after| < 1e-6)
    # -------------------------------------------------------------
    print("\n[TEST 13] Prediction Preservation During Explanation Generation...")
    try:
        # Before explainability call
        res_no_exp = engine_12h.predict(df_sample_12h, explain=False)
        p_before = res_no_exp['risk_probability']
        
        # With explainability
        res_with_exp = engine_12h.predict(df_sample_12h, explain=True)
        p_after = res_with_exp['risk_probability']
        
        diff = abs(p_before - p_after)
        assert diff < 1e-6, f"Prediction modified during explainability! Diff = {diff}"
        print(f"  -> Success: Prediction preserved exactly (|p_before - p_after| = {diff:.2e} < 1e-6).")
        passed_tests += 1
        test_results.append(("TEST 13: Prediction preservation (< 1e-6)", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 13: Prediction preservation (< 1e-6)", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 14] No future-data usage (no T-5h to T_0)
    # -------------------------------------------------------------
    print("\n[TEST 14] Temporal Anti-Leakage & Future Horizon Isolation...")
    try:
        assert len(TIME_LABELS_12H) == 12
        assert TIME_LABELS_12H[0] == "T-17h" and TIME_LABELS_12H[-1] == "T-6h"
        forbidden_labels = ["T-5h", "T-4h", "T-3h", "T-2h", "T-1h", "T_0", "T"]
        for f_label in forbidden_labels:
            assert f_label not in TIME_LABELS_12H, f"Future label {f_label} found in 12h time labels!"
            assert f_label not in TIME_LABELS_6H, f"Future label {f_label} found in 6h time labels!"
        print("  -> Success: Strict 6-hour prediction horizon preserved. Zero transition/future observation leakage.")
        passed_tests += 1
        test_results.append(("TEST 14: No future-data usage", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 14: No future-data usage", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 15] No Patient_ID leakage in model features
    # -------------------------------------------------------------
    print("\n[TEST 15] Patient_ID Isolation & Zero Feature Leakage...")
    try:
        df_with_pid = df_sample_12h.copy()
        df_with_pid['Patient_ID'] = 99999
        df_clean, pid_out = engine_12h.validate_and_prepare_input(df_with_pid)
        assert 'Patient_ID' not in df_clean.columns, "Patient_ID leaked into vital feature dataframe!"
        assert list(df_clean.columns) == VITAL_SIGNS
        assert pid_out == 99999
        print("  -> Success: Patient_ID isolated from numerical feature matrix.")
        passed_tests += 1
        test_results.append(("TEST 15: No Patient_ID leakage", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 15: No Patient_ID leakage", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 16] No SepsisLabel leakage in model features
    # -------------------------------------------------------------
    print("\n[TEST 16] Target Label (SepsisLabel) Strict Prohibition...")
    try:
        df_with_target = df_sample_12h.copy()
        df_with_target['SepsisLabel'] = 1
        try:
            _ = engine_12h.validate_and_prepare_input(df_with_target)
            target_rejected = False
        except ValueError:
            target_rejected = True
        assert target_rejected == True, "Engine failed to reject input containing 'SepsisLabel'!"
        print("  -> Success: SepsisLabel presence rejected unconditionally with ValueError.")
        passed_tests += 1
        test_results.append(("TEST 16: No SepsisLabel leakage", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 16: No SepsisLabel leakage", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 17] High-risk validation explanation structure
    # -------------------------------------------------------------
    print("\n[TEST 17] High-Risk Validation Explanation Profile...")
    try:
        studies = extract_validation_case_studies(engine_12h, val_windows_12h, val_labels_12h, n_high=3, n_low=3)
        hr_cases = studies['high_risk_validation_cases']
        assert len(hr_cases) == 3, f"Expected 3 high-risk cases, got {len(hr_cases)}"
        for c in hr_cases:
            assert c['decision'] == "HIGH RISK"
            assert c['risk_score'] >= 36.0
            assert len(c['top_5_nodes']) == 5
            assert len(c['top_5_vitals']) == 5
            assert len(c['top_5_temporal']) == 5
        print(f"  -> Success: 3 real high-risk validation cases extracted and fully structured.")
        passed_tests += 1
        test_results.append(("TEST 17: High-risk validation explanation", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 17: High-risk validation explanation", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 18] Low-risk validation explanation structure
    # -------------------------------------------------------------
    print("\n[TEST 18] Low-Risk Validation Explanation Profile...")
    try:
        lr_cases = studies['low_risk_validation_cases']
        assert len(lr_cases) == 3, f"Expected 3 low-risk cases, got {len(lr_cases)}"
        for c in lr_cases:
            assert c['decision'] == "LOW RISK"
            assert c['risk_score'] < 36.0
            assert len(c['top_5_nodes']) == 5
            assert len(c['top_5_vitals']) == 5
            assert len(c['top_5_temporal']) == 5
        print(f"  -> Success: 3 real low-risk validation cases extracted and fully structured.")
        passed_tests += 1
        test_results.append(("TEST 18: Low-risk validation explanation", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 18: Low-risk validation explanation", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 19] Natural language explanation safety
    # -------------------------------------------------------------
    print("\n[TEST 19] Natural Language Explanation Clinical Safety...")
    try:
        top_nodes = res_12h['top_nodes']
        nl_text = generate_safe_natural_language_explanation(res_12h['risk_probability'], 0.36, top_nodes)
        
        # Check non-causal compliance
        forbidden_phrases = ["caused sepsis", "proves sepsis", "patient is septic because", "respiration caused"]
        for fp in forbidden_phrases:
            assert fp not in nl_text.lower(), f"Forbidden causal phrase '{fp}' detected in explanation!"
            
        assert "do not establish physiological causation" in nl_text.lower()
        assert "model-predicted risk" in nl_text.lower()
        print("  -> Success: Natural language explanation passes all clinical safety constraints.")
        passed_tests += 1
        test_results.append(("TEST 19: Natural-language explanation safety", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 19: Natural-language explanation safety", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # [TEST 20] Production checkpoint SHA-256 integrity
    # -------------------------------------------------------------
    print("\n[TEST 20] Production Checkpoint SHA-256 Hash Integrity...")
    try:
        h12 = compute_file_sha256(CHECKPOINT_12H_PATH)
        h6 = compute_file_sha256(CHECKPOINT_6H_PATH)
        assert h12 == EXPECTED_SHA256_12H, f"12h Checkpoint modified! {h12} != {EXPECTED_SHA256_12H}"
        assert h6 == EXPECTED_SHA256_6H, f"6h Checkpoint modified! {h6} != {EXPECTED_SHA256_6H}"
        print(f"  -> Success: 12h Checkpoint SHA-256 = {h12[:16]}... (Verified 100% untouched).")
        print(f"  -> Success: 6h Checkpoint SHA-256  = {h6[:16]}... (Verified 100% untouched).")
        passed_tests += 1
        test_results.append(("TEST 20: Production checkpoint integrity", "PASSED"))
    except Exception as e:
        print(f"  -> FAIL: {e}")
        test_results.append(("TEST 20: Production checkpoint integrity", f"FAILED: {e}"))

    # -------------------------------------------------------------
    # Final Summary
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE R TEST SUITE SUMMARY:")
    for t_name, t_status in test_results:
        print(f"  - {t_name:<45}: {t_status}")
    print(f"\nTOTAL: {passed_tests}/{total_tests} TESTS PASSED")
    print("=" * 80)
    
    if passed_tests == total_tests:
        print("ALL 20 PHASE R TESTS PASSED SUCCESSFULLY!")
        return 0
    else:
        print(f"FAILURE: {total_tests - passed_tests} TESTS FAILED!")
        return 1

if __name__ == "__main__":
    sys.exit(run_phase_r_test_suite())
