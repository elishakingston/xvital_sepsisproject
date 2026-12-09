# X-VitalGNN Stage 2 — Experiment Execution Plan

**Branch:** `journal-development`  
**Central Config:** [`configs/baseline_config.yaml`](configs/baseline_config.yaml)  
**Colab Notebook:** [`notebooks/XVitalGNN_Journal_Training.ipynb`](notebooks/XVitalGNN_Journal_Training.ipynb)

---

## 1. Execution Governance Rules

1. **Test-Set Lock:** During all baseline runs, hyperparameter searches, threshold tuning, and shortcut audits, omit `--eval-locked-test`. Model selection optimizes strictly on **`val_auprc`**.
2. **Threshold & Hyperparameter Selection:** Thresholds (`f1`, `youden`, `balanced_accuracy`, or `high_sensitivity`) are fitted strictly on Validation probabilities (`select_optimal_threshold_on_val`).
3. **Prevalence Separation:** Always report `risk_set_matched` (`9.09%` prevalence) and `causal_rolling` (`~0.12%` hourly prevalence) results in separate tables. Never interpret matched-prevalence Brier/ECE probabilities as unadjusted clinical ICU incidence.
4. **Fresh From-Scratch Training:** All journal models train strictly from random initialization under seed `42` (plus multi-seed robustness `[42, 123, 456]` for final paper variance); legacy conference checkpoints (`models/*.pt`, `models/*.joblib`) are NEVER reused for journal claims.

---

## 2. Exact Command-Line Execution Sequence

### Step 0: Environment & Pre-Flight Verification
```bash
pip install -r journal_research/requirements.txt
python -m journal_research.run_stage1_validation
python -m unittest discover -s journal_research/tests -v
```

### Step 1: Primary Matched-Cohort Baselines (`W=12h`, Validation Only)
First invocation builds and saves the disk tensor cache in `journal_research/artifacts/cache/` so all subsequent runs load in seconds:
```bash
python -m journal_research.training.run_baseline_suite --model logistic_regression --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model random_forest       --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model xgboost             --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model lightgbm            --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model gru                 --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model lstm                --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn                --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_xgboost        --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_lightgbm       --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
```

### Step 2: Comparable 6-Hour Horizon Models (`W=6h` on Identical Targets)
```bash
python -m journal_research.training.run_baseline_suite --model rgcn          --horizon 6 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_xgboost  --horizon 6 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_lightgbm --horizon 6 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
```

### Step 3: Leakage & Shortcut Control Suite
```bash
python -m journal_research.training.run_baseline_suite --model shortcut_missingness      --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model shortcut_time_only        --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model shortcut_vital_values     --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model shortcut_clinical_summary --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
```
Note: Pure physiological RGCN (`use_demographic_fusion: false` in `baseline_config.yaml`) provides the 5th control (physiological graph without demographic fusion).

### Step 4: Dense Causal Rolling Clinical Utility Evaluation (`stride=1h`, `[11..58]`)
```bash
python -m journal_research.training.run_baseline_suite --model xgboost      --horizon 12 --regime causal_rolling --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn         --horizon 12 --regime causal_rolling --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_xgboost --horizon 12 --regime causal_rolling --cache-dir journal_research/artifacts/cache
```

### Step 5: Resuming Interrupted GPU Runs
```bash
python -m journal_research.training.run_baseline_suite --model rgcn --horizon 12 --regime risk_set_matched --resume journal_research/artifacts/checkpoints/rgcn_w12_risk_set_matched_seed42_latest.pt
```

### Step 6: One-Shot Locked Test Unsealing (ONLY After Architecture & Hyperparameters Freeze)
Append `--eval-locked-test` once all validation choices are locked in `journal_research/configs/baseline_config.yaml`:
```bash
python -m journal_research.training.run_baseline_suite --model <FROZEN_MODEL> --horizon <6|12> --regime risk_set_matched --eval-locked-test --cache-dir journal_research/artifacts/cache
```

---

## 3. Estimated Computational Requirements

| Component / Workload | Google Colab T4 GPU (`16 GB VRAM`) | CPU Workstation (`>= 8 GB RAM`) |
|---|---|---|
| Stage 1 dataset audit + graph tensor cache build (`risk_set_matched`, `3,520` Train / `847` Val) | `~15–25s` once per horizon | `~15–25s` once per horizon |
| Tabular baselines (`LR`, `RF`, `XGBoost`, `LightGBM`) & shortcut controls | `< 10s` per run | `< 15s` per run |
| `GRU` / `LSTM` / `RGCN` (`40` epochs, `batch_size=256`, `risk_set_matched`) | `~15–45s` per run | `~2–6 min` per run |
| Dense `causal_rolling` graph cache (`250,799` Train / `54,347` Val) | `~2–4 min` cache build; `~2–5 min` per 40-epoch RGCN | `~30–90 min` per 40-epoch RGCN (GPU strongly recommended) |
| Patient cluster bootstrap (`n_boot = 2,000`) | `< 5s` (`risk_set_matched`), `~20s` (`causal_rolling`) | Same |
