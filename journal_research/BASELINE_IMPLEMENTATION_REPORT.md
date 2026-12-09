# X-VitalGNN Stage 2 — Reproducible Baseline Implementation Report

**Status:** Infrastructure complete, smoke-verified (`13/13` automated tests passed; CLI `rgcn_xgboost` smoke run exited `0` with `test_locked=True`), ready for full validation-driven training on cloud GPU / workstation.  
**Notice:** No full model training or locked test evaluation was conducted in Stage 2; smoke tests verify pipeline correctness only and do not constitute experimental research findings.

---

## 1. Completed Architecture & Infrastructure Components

### 1.1 Centralized Configuration & Dependencies
- [`configs/baseline_config.yaml`](configs/baseline_config.yaml): Single source of truth for seed (`42`), protocol settings (`[11..58]` common support, `K=10` risk-set matching, `W ∈ {6, 12}`), RGCN (`hidden_dim=64`, `2` layers, `dropout=0.30`, `use_demographic_fusion=false`), GRU/LSTM (`in_channels=21`, `hidden_dim=64`, `2` layers), training (`AdamW`, `lr=1e-3`, `FocalLoss(alpha=0.75, gamma=2.0)`, early stopping on `val_auprc`), GBDT hyperparameters, and official PhysioNet utility parameters.
- [`configs/loader.py`](configs/loader.py): YAML config loader.
- [`requirements.txt`](requirements.txt): Dependency specification compatible with Python `3.10–3.14` and Google Colab GPUs.

### 1.2 Baseline, Temporal, Graph, and Hybrid Models (`models/`)
All models share identical unified `70/15/15` patient partitions (`Train=9,839 / Val=2,109 / Test=2,109`), identical `T_pred = first_pos_idx` target alignment (`TARGET_ADDITIONAL_SHIFT = 0`), and strictly causal Train-fitted normalization & imputation:

1. **Tabular ML Baselines ([`models/tabular_baselines.py`](models/tabular_baselines.py)):**
   - `LogisticRegressionBaseline`: `StandardScaler` + `LogisticRegression(class_weight="balanced")`
   - `RandomForestBaseline`: `RandomForestClassifier(class_weight="balanced_subsample")`
   - `StandaloneXGBoostBaseline`: `XGBClassifier` with `scale_pos_weight` & validation `aucpr` early stopping
   - `StandaloneLightGBMBaseline`: `LGBMClassifier` with `scale_pos_weight` & validation `average_precision` early stopping
2. **Causal Sequence Baselines ([`models/temporal_rnn.py`](models/temporal_rnn.py)):**
   - `VitalTemporalRNN`: Unidirectional (strictly causal) 2-layer `GRU` or `LSTM` over `[B, W, 21]` sequences (`[norm_7, mask_7, delta_7]`), returning logits and `128`-d sequence embeddings (`last_step + mean_pool`).
3. **Graph Neural Network ([`models/rgcn.py`](models/rgcn.py)):**
   - `JournalXVitalRGCN`: 2-layer `RGCNConv` (`2` relations: temporal + cross-vital) with dual pooling (`global_mean_pool` + `global_max_pool` -> `128`-d embedding) supporting comparable `6h` (`42`-node) and `12h` (`84`-node) windows, operating strictly on physiological vital graphs by default (`demo_dim=0`).
4. **Leak-Free Hybrid Classifiers ([`models/hybrid.py`](models/hybrid.py)):**
   - `HybridRGCNGBDT`: Concatenates frozen `128`-d RGCN embeddings with `9` leak-free causal clinical/vital-summary features (`demo_age_norm`, `demo_gender`, `demo_unit1_micu`, `demo_unit2_sicu`, `stat_hr_max`, `stat_map_min`, `stat_temp_max`, `stat_resp_max`, `stat_o2_min` -> `137` dimensions total, **removing** the conference pipeline's `demo_iculos_norm` leak), feeding `XGBoost` or `LightGBM`.

### 1.3 Leakage & Shortcut Controls (`models/features.py`)
Five dedicated diagnostic controls isolate shortcut signals:
1. `missingness_only`: Vital observation rates only (`8` features) to detect clinical ordering/measurement bias.
2. `time_only`: Explicit negative-control detector (`[pred_idx, ICULOS]`, `2` features) verifying near-random performance (`AUROC <= 0.65`, ideal `~0.50`) under `risk_set_matched`.
3. `vital_values_only`: Normalized vital summary & delta features (`42` features) with masks and demographics stripped.
4. `clinical_summary_only`: Causal demographics + 5 vital summaries + 7 causal labs & lab indicators (`23` features).
5. **Physiological Graph Only:** Default `JournalXVitalRGCN` without demographic/lab fusion.

### 1.4 Training Infrastructure & Colab Workflow (`training/`, `notebooks/`)
- [`training/dataset_cache.py`](training/dataset_cache.py): Deterministic Train/Val/Test bundle builder with disk tensor caching (`torch.save`), `test_locked=True` safety lock by default, and support for `risk_set_matched` and `causal_rolling` regimes.
- [`training/trainer.py`](training/trainer.py): `PyTorchTrainer` implementing `set_reproducible_seed`, `resolve_device` (`cuda`/`cpu`), gradient clipping, `ReduceLROnPlateau` + early stopping strictly on `val_auprc`, checkpoint save/restore (`resume_from_checkpoint`), JSON epoch logging, and `select_best_by_val_auprc`.
- [`training/run_baseline_suite.py`](training/run_baseline_suite.py): Unified CLI supporting all models, horizons (`6`, `12`), regimes, resuming, and gated `--eval-locked-test`.
- [`notebooks/XVitalGNN_Journal_Training.ipynb`](notebooks/XVitalGNN_Journal_Training.ipynb): Validated `7`-cell Google Colab GPU workflow.

### 1.5 Evaluation, Calibration, Utility & Bootstrap (`evaluation/`)
- [`evaluation/metrics.py`](evaluation/metrics.py): Computes AUROC, AUPRC, Accuracy, Balanced Accuracy, Precision, Sensitivity, Specificity, F1-score, Brier score, ECE, patient-level sensitivity, false alarms per patient-day, mean/median advance warning time, and official **PhysioNet Challenge 2019 normalized utility score** (`dt_early=-12, dt_optimal=-6, dt_late=3, max_u_tp=1.0, min_u_fn=-2.0, u_fp=-0.05`). Explicitly flags `calibration_interpretation_warning = True` on matched-prevalence evaluations.
- [`evaluation/bootstrap.py`](evaluation/bootstrap.py): Stratified patient-level cluster bootstrap (`patient_bootstrap_ci`, default `n_boot = 2000`).

---

## 2. Lightweight Smoke Verification Results

| Check | Command | Scope & Outcome |
|---|---|---|
| Stage 1 + Stage 2 Unit & Smoke Suite | `python -m unittest discover -s journal_research/tests -v` | **`13/13 OK` in `21.157s`** (`0` failures, `0` skipped): verified synthetic + `Dataset.csv` splits, zero overlap, disk cache reload parity, `time_only` shortcut bound, finite GRU/LSTM/RGCN loss, 6h & 12h batching, checkpoint save + epoch resume (`epoch 1-2` -> `3-4`), RGCN+XGBoost/LightGBM (`137`-d), exact reproducibility, oracle PhysioNet utility (`1.0`), calibration warning guards, and patient bootstrap CIs. |
| CLI Hybrid Smoke Run | `run_single_experiment('rgcn_xgboost', horizon=12, regime='risk_set_matched', epochs=2, smoke_test=True)` against `Dataset.csv` subsample | **Exited `0`** (`42s`), produced finite metrics & checkpoints in temporary storage, verified `test_locked=True` and `epochs_ran=2`. |
| Colab Notebook Schema | `nbformat.validate(...)` on `XVitalGNN_Journal_Training.ipynb` | **Exited `0`**, valid `nbformat 4` schema with `7` cells. |

---

## 3. Exact Training Commands (Quick Reference)

See [`EXPERIMENT_EXECUTION_PLAN.md`](EXPERIMENT_EXECUTION_PLAN.md) for the complete sequence. Example Validation-only runs:
```bash
python -m journal_research.training.run_baseline_suite --model rgcn --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
python -m journal_research.training.run_baseline_suite --model rgcn_xgboost --horizon 12 --regime risk_set_matched --cache-dir journal_research/artifacts/cache
```

---

## 4. Known Limitations & Next Stage Scope

1. **Preliminary Subset:** Local environment holds `14,057` patients (`Dataset.csv`), not the full `40,336` official Challenge cohort (acquisition steps documented in [`DATASET_ACQUISITION.md`](DATASET_ACQUISITION.md)).
2. **Excluded Septic Subgroups:** Common-support windowing (`[11..58]`) excludes `776` septic stays (`388` `< 11h`, `388` `> 58h`), requiring dedicated sensitivity analyses in Stage 3+ (e.g., masked/padded early-hour models and full Set A+B replication).
3. **Local Hardware:** Local machine verified CPU execution (`torch 2.13.0+cpu`); full dense `causal_rolling` training across `250,799` training graphs is recommended on Google Colab GPU via [`notebooks/XVitalGNN_Journal_Training.ipynb`](notebooks/XVitalGNN_Journal_Training.ipynb).
