# X-VitalGNN Stage 1 — Reproducible Journal Experimental Protocol

**Status:** Stage 1 implemented, verified via automated unit & integration tests (`8/8 OK`), and logged in [`DATA_LEAKAGE_VERIFICATION.json`](DATA_LEAKAGE_VERIFICATION.json) & [`COHORT_STATISTICS.csv`](COHORT_STATISTICS.csv).  
**Preservation Guarantee:** Original conference code (`src/`, `scripts/`, `models/`, `results/`, `main`) remains completely unmodified. All new pipeline code resides under [`journal_research/`](.).

---

## 1. Unified Patient-Level Data Partitioning

Implemented in [`splitting.py`](splitting.py) (`create_unified_patient_splits`):
- **Ratios:** `70%` Train / `15%` Validation / `15%` Test (`RANDOM_SEED = 42`).
- **Stratification Key:** Joint 9-bucket stratification `(SepsisLabel_max, ICU_Unit, control_len > 58)`:
  - `0_HospB_0`: `5,866` | `0_HospB_1`: `93` | `0_MICU_0`: `3,214` | `0_MICU_1`: `40` | `0_SICU_0`: `3,584` | `0_SICU_1`: `21`
  - `1_HospB_0`: `710` | `1_MICU_0`: `386` | `1_SICU_0`: `143`
- **Verified Partition Sizes & Zero Overlap:**
  - **Train:** `9,839` patients (`867` septic, `8,972` non-septic, `8.8119%`, SHA-256 prefix `ee2716ebebe0`)
  - **Validation:** `2,109` patients (`186` septic, `1,923` non-septic, `8.8193%`, SHA-256 prefix `98005355ee6e`)
  - **Test:** `2,109` patients (`186` septic, `1,923` non-septic, `8.8193%`, SHA-256 prefix `e1136a833ce7`)
  - Pairwise intersections (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`) are verified empty (`all_pairwise_disjoint = true`).
- **Cross-Model Consistency:** Every deep graph model (6h RGCN, 12h RGCN), tabular baseline (LR, RF, XGBoost, LightGBM), hybrid model, and calibration fit MUST consume these exact patient splits.

---

## 2. Prediction Target & Comparable 6h vs. 12h Window Construction

Implemented in [`sampling.py`](sampling.py) and [`graph_builder.py`](graph_builder.py):
- **Aligned Prediction Target (`y = 1`):** Given verified PhysioNet 2019 semantics (`SepsisLabel == 1` starts at $t_{\text{sepsis}} - 6\text{ h}$), positive prediction timestamps are set to $T_{\text{pred}} = \text{first\_pos\_idx}$ (`TARGET_ADDITIONAL_SHIFT = 0`), eliminating the conference double shift to $t_{\text{sepsis}} - 12\text{ h}$.
- **Nested Paired Window Alignment:** For every sampled coordinate `(Patient_ID, T_pred)`:
  - **12-hour historical lookback (`W=12`):** raw slice `[T_pred - 11 .. T_pred]` inclusive (`84` nodes = `12 x 7`, `329` undirected / `658` directed edges = `154` temporal + `504` cross-vital).
  - **6-hour historical lookback (`W=6`):** raw slice `[T_pred - 5 .. T_pred]` inclusive (`42` nodes = `6 x 7`, `161` undirected / `322` directed edges = `70` temporal + `252` cross-vital).
  - Because `end_idx == T_pred` is identical for both `W=6` and `W=12` (`3,520 / 3,520` Train, `847 / 847` Val, `726 / 726` Test paired exactly), any performance difference isolates historical lookback context cleanly without shifting label horizon or cohort composition.
  - All `11`-dimensional node features `[norm_val, mask, time_norm, delta, vital_one_hot(7)]` contain zero NaN/Inf values and strictly exclude `FORBIDDEN_FEATURE_COLS = ('Patient_ID', 'SepsisLabel', 'ICULOS', 'Hour', 'HospAdmTime', 'Unnamed: 0')`.

---

## 3. Dual Evaluation Regimes (Controlling for `ICULOS` Confounding)

| Regime | Purpose | Train Windows (`Pos / Total`) | Val Windows (`Pos / Total`) | Test Windows (`Pos / Total`) | Test `AUROC(pred_idx)` | Test `AUROC(ICULOS)` |
|---|---|---:|---:|---:|---:|---:|
| **Primary: Risk-Set Matched (`[11..58]`, `K=10`)** | Balanced training & confounding-free head-to-head comparison | `320 / 3,520` (`9.09%`, `1` shortfall) | `77 / 847` (`9.09%`, `2` shortfalls) | `66 / 726` (`9.09%`, `0` shortfalls, `726` unique pts) | `0.5000` | `0.4926` (`AUPRC=0.1043`) |
| **Secondary A: Causal Rolling Common Support (`[11..58]`, stride `1h`)** | Realistic continuous clinical deployment score & false-alarm burden | `320 / 250,799` (`0.1276%`) | `77 / 54,347` (`0.1417%`) | `66 / 54,233` (`0.1217%`) | `0.5209` | `0.5118` (`AUPRC=0.0023`) |
| **Secondary B: Causal Rolling Unrestricted (`>= 11`, stride `1h`)** | Sensitivity check including `>= 59h` septic stays (documents censoring effect) | `584 / 267,874` (`0.2180%`) | `135 / 57,824` (`0.2335%`) | `132 / 57,974` (`0.2277%`) | `0.7284` | `0.7241` (`AUPRC=0.0117`) |

In both rolling regimes, rows strictly **after** `first_pos_idx` on septic patients are excluded so post-alert hours never inflate sensitivity.

---

## 4. Strictly Causal Preprocessing Specification

Implemented in [`preprocessing.py`](preprocessing.py):
1. **Training-Only Statistics (`fit_causal_training_stats`):** Medians, means, and standard deviations are estimated exclusively on `train_pids` (`9,839` patients, `381,526` rows; `stats_sha256 = 2f592e3a8a9d5a902f12edad932cb0c79be9835af553e45f1ee010cb4f19cfd4`). Perturbing all non-training rows to `9999.0` leaves `train_stats` bit-identical (`val_test_perturbation_invariance_passed = true`).
2. **Forward-Only Imputation (`preprocess_window_causal`):** Replaces conference `.ffill().bfill()` with **`.ffill()` only**, followed by training-median imputation for any leading unobserved hours in a window.
3. **Causal Velocity Deltas:** `delta[t, v] = norm[t, v] - norm[t-1, v]` only when both `(t-1, v)` and `(t, v)` were observed (`mask == 1.0`), else `0.0`.
4. **Prefix-Invariance Verification:** Truncating 12-hour windows across `75` sampled cases (`25` per split) to `prefix_len = 6` yields `0.0` maximum discrepancy across imputed, normalized, and delta tensors (`prefix_invariance_all_passed = true`).
5. **Tabular Lab/Clinical Snapshots (`extract_causal_clinical_snapshot`):** Reads strictly `patient_df.iloc[:pred_idx + 1]` with forward-fill and forbidden-column blocking.

---

## 5. Verification Artifacts & Automated Tests

- **Validation Script:** `python -u -m journal_research.run_stage1_validation` -> exited `0`, `overall_all_checks_passed = true`
  - Generated [`COHORT_STATISTICS.csv`](COHORT_STATISTICS.csv) (`25` rows)
  - Generated [`DATA_LEAKAGE_VERIFICATION.json`](DATA_LEAKAGE_VERIFICATION.json) (`274` lines)
- **Automated Test Suite:** `python -m unittest discover -s journal_research/tests -v` (`8` tests across [`TestStage1SyntheticProtocol`](tests/test_stage1_protocol.py) and `TestStage1RealDatasetIntegration`) -> `Ran 8 tests in 5.304s — OK` (`0` failures, `0` skipped).
