# Temporal-Dynamics X-VitalGNN: Explainable Spatio-Temporal Relational Graph Neural Network for Early Sepsis Prediction in Intensive Care Units

> **Repository Status:** Journal-Extension Baseline Preparation (`conference-baseline-v1.0` candidate).  
> **License Status:** All rights reserved by the authors; **no open-source license has been granted**. Do not redistribute restricted clinical datasets or unpublished materials without permission.

---

## 1. Project Overview

**Temporal-Dynamics X-VitalGNN** is a clinical AI research prototype for predicting ICU sepsis onset **6 hours prior to clinical recognition** ($T_{\text{pred}} = T_{\text{onset}} - 6\text{h}$) using routinely collected bedside vital signs (`HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`), explicit observation missingness masks, and missingness-aware temporal velocity deltas.

The workspace includes:
1. **Core 2-Layer R-GCN Backbone (`src/`):** Models `12`-hour (`84`-node) and `6`-hour (`42`-node) observation trajectories as bi-relational graphs with temporal persistence and cross-vital coupling edges, paired with Focal Loss training modules, Platt scaling calibration, patient-level bootstrap validation, and Integrated Gradients explainability.
2. **Clinical Decision-Support Web App (`backend/`, `frontend/`):** Production FastAPI REST API + interactive HTML5/Canvas dashboard serving calibrated 6h/12h predictions and attribution visualizations.
3. **Experimental Offline Hybrid Extension (`src/hybrid_ensemble.py`, `scripts/`):** An offline XGBoost/LightGBM meta-classifier (`138` features concatenating `128`-d GNN embeddings with `10` demographic/window statistics) **not** integrated into the FastAPI web app and currently affected by a documented `ICULOS` sampling artifact.

---

## 2. Research Objectives

- Represent sparse, irregularly sampled ICU vital signs in a unified spatio-temporal multi-relational graph (`RGCNConv`) that preserves measurement missingness patterns rather than erasing them during imputation.
- Compare `12`-hour vs. `6`-hour historical lookback context widths ($W \in \{12, 6\}$) for predicting sepsis **6 hours in advance** (`PREDICTION_HORIZON = 6`).
- Provide post-hoc probability calibration (Platt scaling), patient-cluster bootstrap confidence intervals ($B = 2,000$), comparative sequence/graph baselines, and Integrated Gradients explanations.
- Preserve the complete conference-stage codebase and outputs in a clean, audited baseline prior to resolving methodological issues for peer-reviewed journal submission.

---

## 3. Existing Architecture

### Core RGCN (`TemporalDynamicsXVitalGNN`, `src/model.py`, `22,849` parameters)
- **Graph Construction (`src/graph_builder.py`, `src/inference_6h.py`):**
  - **Nodes:** $N = 7W$ (`84` nodes for `12h` lookback $[T-17\text{h} \dots T-6\text{h}]$; `42` nodes for `6h` lookback $[T-11\text{h} \dots T-6\text{h}]$).
  - **Node Features ($11$-d):** `[Z_norm_vital, obs_mask, t/(W-1), missingness_aware_delta, one_hot(7)]`.
  - **Edges:** **Relation 0 (Temporal):** consecutive hourly vital links $(t,v) \leftrightarrow (t+1,v)$ (`77` undirected 12h / `35` 6h); **Relation 1 (Cross-Vital):** complete within-hour $K_7$ cliques (`252` undirected 12h / `126` 6h). Total directed edges: `658` (`12h`) / `322` (`6h`).
- **Network Forward Pass:**
  - `RGCNConv(11 -> 64, num_relations=2)` -> `ReLU` -> `Dropout(0.30)`
  - `RGCNConv(64 -> 64, num_relations=2)` -> `ReLU` -> `Dropout(0.30)`
  - Dual Readout `[global_mean_pool || global_max_pool]` -> `[B, 128]`
  - MLP Classifier `Linear(128 -> 64) -> ReLU -> Dropout(0.30) -> Linear(64 -> 1)` -> raw logit -> sigmoid / Platt sigmoid.
- **Platt Calibration (`src/calibration.py`):** `models/xvitalgnn_12h_calibrator.pkl` (`w=3.5305, c=-1.9111`, threshold `0.02`) and `models/xvitalgnn_6h_calibrator.pkl` (`w=4.5950, c=-0.8032`, threshold `0.01`).
- **Explainability (`src/explainability.py`):** 20-step Integrated Gradients from an all-zero baseline (`torch.zeros_like(x)`) for node and feature channel attributions. *(See Section 10 regarding the disconnected edge mask bug.)*
- **Baselines & Ablations (`src/baselines.py`, `src/ablations.py`):** `Clinical Baseline` (49-feat LogReg), `LSTMSequenceModel`, `GRUSequenceModel`, `HomogeneousGCN`, `SingleRelationRGCN`, and structural/feature `AblationXVitalGNN`.

---

## 4. Technology Stack

| Layer | Libraries / Runtime (Verified Workspace Versions) |
| :--- | :--- |
| **Language / OS** | Python `3.14.6` (Windows CPU execution verified; `RANDOM_SEED = 42` in `src/config.py`) |
| **Deep Learning & Graphs** | `torch 2.13.0`, `torch-geometric 2.8.0.post1` |
| **Classical ML & Stats** | `scikit-learn 1.9.0`, `scipy`, `xgboost 3.4.1`*, `lightgbm 4.7.0`*, `joblib 1.5.3`* |
| **Data & Plotting** | `pandas 3.0.5`, `numpy 2.5.2`, `matplotlib`, `seaborn`, `networkx`, `pyyaml` |
| **Web API & Frontend** | `fastapi 0.141.1`, `uvicorn`, `pydantic v2`, Vanilla HTML5/CSS3/JS + Canvas + Chart.js CDN |

\* `xgboost`, `lightgbm`, and `joblib` are used by offline hybrid scripts (`src/hybrid_ensemble.py`, `scripts/train_hybrid_ensemble.py`) and are currently missing from `requirements.txt`. `backend/requirements.txt` omits `scikit-learn` and `scipy` needed by `src/calibration.py`.

---

## 5. Directory Structure

```text
project/
├── .gitignore                        # Excludes Dataset.csv, caches, temp files, secrets (preserves small files)
├── README.md                         # Repository & reproducibility documentation
├── requirements.txt                  # Top-level pip spec (omits xgboost, lightgbm, joblib)
├── X-VitalGNN.ipynb                  # Static/unexecuted 17-cell notebook (Method 2 demonstration)
├── conference_paper_manuscript.md    # Draft IEEE BHI manuscript (requires revision before submission)
├── XVITALGNN_PHASE_1_INVENTORY.md    # Phase 1 inventory & external backup audit report
├── GITHUB_UPLOAD_REPORT.md           # GitHub preparation, security audit & upload status report
├── configs/
│   └── model_config.yaml             # Passive YAML hyperparameters & Phases O–S summary
├── src/                              # Core ML, graph, XAI, calibration & validation modules (19 files)
│   ├── config.py                     # Hyperparameters, seed=42, lookback/horizon constants
│   ├── preprocessing.py              # Dataset loader, boundary cleaner & Method 1 cohort split
│   ├── temporal_features.py          # Window slicing, ffill/bfill, Z-score norm & velocity deltas
│   ├── graph_builder.py              # 84-node bi-relational graph constructor (12h)
│   ├── model.py                      # TemporalDynamicsXVitalGNN (2-layer RGCNConv)
│   ├── losses.py                     # FocalLoss (alpha=0.90, gamma=1.0)
│   ├── training.py                   # Library trainer (val_auroc stopping; standalone runner missing)
│   ├── evaluation.py                 # Evaluation helper metrics (unused standalone)
│   ├── explainability.py             # 20-step IG node/feature XAI + broken edge mask optimizer
│   ├── calibration.py                # Platt scaling calibrator loader
│   ├── statistical_validation.py     # 2,000-iteration patient-level cluster bootstrap engine
│   ├── baselines.py                  # LSTM, GRU, GCN, SingleRelationRGCN & 49-feat extractor
│   ├── ablations.py                  # AblationXVitalGNN & graph topology ablations
│   ├── inference.py                  # ProductionInferenceEngine (12h) + embedded 6h engine
│   ├── inference_6h.py               # Standalone 6h/42-node engine (hardcoded Windows path L16)
│   ├── explainability_validation.py  # Phase R validation runner
│   ├── robustness.py                 # Phase S validation robustness & subgroup runner
│   └── hybrid_ensemble.py            # Offline 138-d Hybrid XGBoost/LightGBM classifier wrapper
├── scripts/
│   ├── train_hybrid_ensemble.py      # Offline trainer for hybrid XGBoost/LightGBM (12h & 6h)
│   └── generate_paper_figures.py     # Offline matplotlib figure script (fig3 & fig5 synthetic)
├── backend/                          # FastAPI app (`main.py`), `schemas.py`, `verify_server.py`, Phase N2–T tests
├── frontend/                         # Clinical HTML5/CSS3/JS dashboard (unused `package.json`)
├── models/                           # Saved weights & pickles (`xvitalgnn_*.pt`, calibrators, baselines, hybrid)
├── results/                          # 63 JSON/CSV evaluation tables & PNG diagnostic/XAI/robustness plots
├── figures/                          # 5 IEEE-style manuscript figures (`fig1..fig5.png`)
└── audit_reports/                    # Deep forensic audit reports & 70-row `EXPERIMENT_RESULTS_MASTER.csv`
```

*(Excluded from Git: `Dataset.csv` [54.5 MB clinical data], `~$ataset.csv`, `__pycache__/`.)*

---

## 6. Environment Setup Instructions

```powershell
# 1. Create and activate a Python 3.10+ virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install base dependencies (install torch / torch-geometric matching your CPU/CUDA platform)
pip install -r requirements.txt

# 3. Optional: install tabular gradient-boosting packages if running scripts/train_hybrid_ensemble.py
pip install xgboost lightgbm joblib
```

---

## 7. Dataset Acquisition & Preprocessing Instructions

- **Source Dataset:** **PhysioNet / Computing in Cardiology Challenge 2019 Early Prediction of Sepsis from Clinical Data** (`https://physionet.org/content/challenge-2019/1.0.0/`).
- **Redistribution Restriction:** `Dataset.csv` contains patient-level clinical hourly ICU time series derived from PhysioNet Challenge 2019 (governed by PhysioNet / CinC attribution & data use terms) and is **strictly excluded from Git**, even in private repositories.
- **Expected Local Placement:** `c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv` (`54,525,952 bytes`, `44` columns, `546,123` raw hourly rows -> `546,122` valid rows after `src/preprocessing.py:load_and_clean_dataset` drops 1 trailing corrupt `NaN` row, `14,057` patients, `1,239` septic admissions).
- **Preprocessing Sequence:**
  1. `src/preprocessing.py`: drops invalid boundary row and splits `14,057` patients (`70/15/15` -> `9,839 / 2,109 / 2,109`) in **Method 1** (`split_patient_cohort`). *(Note: core `.pt` checkpoints were originally trained under Method 2 window-first splitting via `X-VitalGNN.ipynb`.)*
  2. `src/temporal_features.py`: extracts 1 window per late-onset septic patient (`[onset_idx - 6 - W : onset_idx - 6]`) and non-overlapping stride-$W$ windows from index `0` for non-septic controls; applies intra-window `ffill().bfill()`, training median fallback, Z-score standardization, and missingness-aware deltas.

---

## 8. Training & Evaluation Instructions (With Missing-Script Disclosures)

### What Is Runnable Today
1. **Launch Web Dashboard & API Server (`backend/main.py`):**
   ```powershell
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/`. While running, execute live endpoint checks via `python backend/verify_server.py`.
2. **Run Current Verification Test Suites:**
   ```powershell
   python backend/test_hybrid_ensemble.py
   python backend/test_phase_o.py
   python backend/test_phase_p.py
   python backend/test_phase_q.py
   python backend/test_phase_r.py
   python backend/test_phase_s.py
   python backend/test_phase_t.py
   ```
   *(Legacy tests `backend/test_phase_n2.py`–`n5.py` are broken against the Phase O/T API schema.)*
3. **Programmatic Inference (`src/inference.py`):**
   Use `run_inference(df_12h)` (`12` rows × `7` vitals) or `run_inference_6h(df_6h)` (`6` rows × `7` vitals; `run_xvitalgnn_inference` is an alias for `run_inference`).
4. **Offline Validation / Hybrid Scripts (Caution: Overwrites Existing `results/` & `models/` Files):**
   - `python src/explainability_validation.py` (Phase R XAI checks; imports `src/inference_6h.py` with Windows path on line `16`).
   - `python src/robustness.py` (Phase S missingness/subgroup checks on Method 1 **Validation**).
   - `python scripts/train_hybrid_ensemble.py` (trains `models/hybrid_*.pkl` and writes `results/hybrid_ensemble_results.json`).

### Missing Scripts & Unverified Components (Not Fabricated)
- **Missing Training Runners:** No standalone runner script exists in the workspace for **training the 12h or 6h RGCN checkpoints** (`src/training.py` is a library function stopping on `val_auroc`, whereas `results/*training_curves.png` stopped on Best `val_auprc` at Ep `10/20` and Ep `9/19`), fitting **Phase O calibrators**, running **Phase P bootstrap**, or training **Phase Q baselines/ablations**.
- **Missing Checkpoints:** Four Phase Q ablation checkpoints (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`) are absent from `models/`; only CSV/JSON summary metrics exist in `results/ablation_comparison.csv`.
- **Notebook Compatibility:** `X-VitalGNN.ipynb` is unexecuted (`execution_count=None`) and omits `weights_only=False` in Cell 6 `torch.load(...)` (fails under PyTorch `>= 2.6`).

---

## 9. Model Checkpoint Information & Verified Benchmarks

All 13 serialized model artifacts in `models/` are tracked (largest: `626,985 B`, ~612 KB; total `models/` size `2.74 MiB`, well within standard GitHub limits without Git LFS):

| File (`models/`) | Size (B) | Architecture / Type | Recorded Benchmark |
| :--- | :---: | :--- | :--- |
| `xvitalgnn_final.pt` | `97,029` | 12h/84-node RGCN (`22,849` params) | M2 Test (`N=5,184`): AUROC **`0.7517`**, AUPRC **`0.0652`** |
| `xvitalgnn_6h_final.pt` | `97,077` | 6h/42-node RGCN (`22,849` params) | M2 Test (`N=11,112`): AUROC **`0.7057`**, AUPRC **`0.0376`** |
| `xvitalgnn_12h_calibrator.pkl` | `1,538` | Platt `LogisticRegression` (th `0.02`) | M1 Val (`N=5,135`): ECE `0.3118 -> 0.0043`, Brier `0.0216` |
| `xvitalgnn_6h_calibrator.pkl` | `1,537` | Platt `LogisticRegression` (th `0.01`) | M1 Val (`N=11,102`): ECE `0.2755 -> 0.0003`, Brier `0.0115` |
| `baselines/clinical_logistic_regression.pkl` | `2,390` | 49-feat `LogReg` + `StandardScaler` | M1 Test (`N=5,107`): AUROC `0.6929`, AUPRC `0.0459` |
| `baselines/lstm.pt` | `218,773` | 2-layer LSTM (`53,825` params) | M1 Test (`N=5,107`): AUROC `0.7230`, AUPRC `0.0692` |
| `baselines/gru.pt` | `164,997` | 2-layer GRU (`40,385` params) | M1 Test (`N=5,107`): AUROC `0.7400`, AUPRC `0.0716` |
| `baselines/gcn.pt` | `56,341` | Homogeneous 2-layer GCN (`13,249`) | M1 Test (`N=5,107`): AUROC `0.6999`, AUPRC `0.0574` |
| `baselines/single_relation_rgcn.pt` | `76,757` | Single-Relation RGCN (`18,049`) | M1 Test (`N=5,107`): AUROC `0.7244`, AUPRC `0.0683` |
| `hybrid_{xgboost,lightgbm}_{12h,6h}.pkl` | `466k–627k` | Experimental 138-d GBDT ensemble | **Scientifically invalidated by `demo_iculos_norm` sampling leak** |

---

## 10. Known Research Limitations & Scientific Validity Notes

Forensic auditing documented in [`audit_reports/`](audit_reports/) and [`XVITALGNN_PHASE_1_INVENTORY.md`](XVITALGNN_PHASE_1_INVENTORY.md) identified critical issues that must be resolved before journal submission:
1. **`demo_iculos_norm` Sampling Leak in Hybrid Models:** Stride-$W$ negative window slicing from `ICULOS = 0` places `63.58%` of 12h control windows at `% 12 == 0` (mean `25.95h`) vs. late positive onset windows (mean `72.88h`). Removing `demo_iculos_norm` drops 138-d Hybrid XGBoost from `0.9705` -> **`0.7654` AUROC** (`0.8935` -> **`0.7245`** for 6h).
2. **Method 2 ↔ Method 1 Cross-Split Overlap:** Core `.pt` RGCN weights were trained on Method 2 splits while Phases O–S & Hybrid evaluated Method 1 splits, yielding **`68.5%` (`1,375/2,008`)** patient overlap with 12h Test and **`69.1%`** with 12h Validation.
3. **Broken Edge Explainability:** In `src/explainability.py:76-109`, learned edge weights `m = torch.sigmoid(edge_mask)` never enter `RGCNConv` computations, returning uniform `0.001520` directed (`0.0030` undirected) importances across every sample.
4. **Lookback vs. Horizon Terminology:** `12h` vs `6h` models vary historical lookback duration; both share `PREDICTION_HORIZON = 6` (`T_onset - 6h`). Filtering out `< 17h` / `< 11h` stays excludes `39.55%` (`12h`) / `31.32%` (`6h`) of septic admissions.
5. **Phase S Evaluation Scope & `auc()` Bug:** `src/robustness.py` evaluates Validation (not Test) and uses trapezoidal `auc(recall, precision)`, inflating baseline AUPRC (`0.1328` 12h / `0.0822` 6h).
6. **Manuscript / Figure Deficiencies:** `conference_paper_manuscript.md` cites nonexistent baselines (`Random Forest`, `Standalone XGBoost`) and relies on synthetic figures generated by `scripts/generate_paper_figures.py` (`figures/fig3_roc_prc_curves.png` and `figures/fig5_xai_attribution_heatmap.png`).

---

## 11. Current Publication Status & Clinical Disclaimer

- **Publication Status:** **Draft Conference Manuscript Present — Not Ready for Peer-Reviewed Submission.** A clean journal-extension baseline is preserved here prior to re-running strictly leak-free splits, fixing edge XAI, redesigning control window sampling, and replacing synthetic figures.
- **Clinical Disclaimer:** X-VitalGNN is an **experimental retrospective research prototype**. Predictions and attributions indicate model sensitivity rather than causal physiology and **must not be used for clinical diagnosis or patient treatment**.
