# X-VitalGNN Complete Project File Inventory

**Audit Scope:** Complete recursive file-by-file inventory of `c:\Users\srikr\OneDrive\Desktop\project` prior to generation of `audit_reports/`.  
**Total Cataloged Repository Files:** **128 files** (excluding Python `__pycache__/` bytecode artifacts).  
**Version Control Status:** `.git/` directory **not found**; chronological history reconstructed strictly from filesystem `LastWriteTime` metadata.

---

## 1. Directory Summary

| Directory | File Count | Total Bytes (Observed) | Primary Role | Active Production Use |
| :--- | :---: | :---: | :--- | :--- |
| Root (`.`) | 6 | 54,601,717 | Raw dataset (`Dataset.csv`), docs, requirements, notebook, lock file | `Dataset.csv` (offline eval/train) |
| `configs/` | 1 | 10,945 | Declarative YAML summary configuration | Documentation/audit reference only |
| `src/` | 19 | 177,059 | Core ML, GNN, preprocessing, XAI, calibration, validation, inference | `config`, `model`, `temporal_features`, `graph_builder`, `explainability`, `calibration`, `inference`, `inference_6h` |
| `scripts/` | 2 | 29,521 | Offline hybrid ensemble trainer & manuscript figure generator | Offline research scripts only |
| `backend/` | 15 | 183,855 | FastAPI web service, schemas, server check, Phase N2–T & hybrid test suites | `main.py`, `schemas.py` |
| `frontend/` | 4 | 78,991 | Clinical Decision-Support HTML5/CSS3/JS browser dashboard | `index.html`, `style.css`, `app.js` |
| `models/` & `models/baselines/` | 13 | 2,877,502 | Saved PyTorch RGCN/RNN/GCN checkpoints & sklearn/XGB/LGBM pickles | 4 runtime artifacts (`xvitalgnn*_final.pt`, `*_calibrator.pkl`) |
| `results/` | 63 | 4,769,489 | Saved metrics JSON/CSV files and PNG evaluation/XAI/robustness plots | `final_metrics.json`, `6h_final_metrics.json` served by `/api/model-info` |
| `figures/` | 5 | 1,763,312 | IEEE-style manuscript figures (`fig1`–`fig5`) | Paper manuscript visuals only (`fig3`, `fig5` synthetic) |
| **Total** | **128** | **64,492,391** | Complete workspace (~61.50 MiB, ~84.5% in `Dataset.csv`) | Runtime API requires `src/`, `backend/`, `frontend/`, 4 `models/`, 2 `results/` |

---

## 2. True Project Entry Points

| Entry Point | Command / Trigger | Purpose | Runtime Dependencies |
| :--- | :--- | :--- | :--- |
| **Web API & CDSS Server** | `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` | Production FastAPI backend serving UI (`/`), `/api/predict`, `/api/model-info`, `/api/upload-csv`, `/api/demo-data/{type}`, `/api/health` | `backend/main.py`, `src/inference.py`, `src/inference_6h.py`, `src/calibration.py`, `models/xvitalgnn_*.pt`, `models/xvitalgnn_*_calibrator.pkl`, `results/*final_metrics.json`, `frontend/*` |
| **Programmatic 12h Inference** | `src.inference.run_inference(df, explain=True)` | Runs 84-node RGCN inference + Integrated Gradients | `models/xvitalgnn_final.pt`, `src/temporal_features.py`, `src/graph_builder.py`, `src/model.py`, `src/explainability.py` |
| **Programmatic 6h Inference** | `src.inference_6h.run_inference_6h(df, explain=True)` | Runs 42-node RGCN inference + Integrated Gradients | `models/xvitalgnn_6h_final.pt` (Note: hardcoded Windows path in `src/inference_6h.py:16`), `src/config.py`, `src/temporal_features.py` |
| **Phase R Validation Runner** | `python src/explainability_validation.py` | Recomputes validation XAI breakdowns, stability, perturbation sanity check, heatmaps | `Dataset.csv`, `models/xvitalgnn_*.pt`, `src/preprocessing.py`, `src/temporal_features.py`, `src/inference*.py` |
| **Phase S Validation Runner** | `python src/robustness.py` | Runs missingness stress tests, subgroup stratification, perturbation checks on val cohort | `Dataset.csv`, `models/xvitalgnn_*.pt`, `models/xvitalgnn_*_calibrator.pkl`, `src/inference*.py`, `src/calibration.py` |
| **Hybrid Ensemble Trainer** | `python scripts/train_hybrid_ensemble.py` | Extracts 128-d GNN embeddings + 10 demo/vital stats and fits XGBoost/LightGBM (12h & 6h) | `Dataset.csv`, `models/xvitalgnn_*.pt`, `src/hybrid_ensemble.py`, `xgboost`, `lightgbm`, `joblib` |
| **Paper Figure Generator** | `python scripts/generate_paper_figures.py` | Generates `figures/fig1..fig5.png` | `matplotlib`, `numpy` (hardcoded arrays & synthetic curves; no data/model reads) |
| **Research Notebook (Static)** | `X-VitalGNN.ipynb` | Unexecuted 17-cell notebook presenting narrative and loading precomputed JSON results | Does NOT train models; Cell 6 calls `torch.load` without `weights_only=False` |

**Missing Entry Points:** No standalone runner script exists in the workspace for **12h/6h GNN training** (`src/training.py` defines `train_xvitalgnn` as a library function only), **Phase O calibration fitting**, **Phase P bootstrap execution**, or **Phase Q baseline/ablation training**.

---

## 3. Root Directory (`./`) — 6 Files

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `Dataset.csv` | CSV Dataset | 54,525,952 | 546,124 | 2026-08-19 10:08:42 | Raw PhysioNet/CinC 2019 ICU subset (546,123 data rows, 14,057 patients, 44 columns + 1 corrupt boundary row) | Offline train/eval | `src/preprocessing.py`, `src/explainability_validation.py`, `src/robustness.py`, `scripts/train_hybrid_ensemble.py`, `backend/test_phase_p..t.py` | Dataset | **Essential** |
| `~$ataset.csv` | Lock File | 162 | N/A (binary) | 2026-09-11 11:04:16 | Hidden Microsoft Excel owner lock file created when `Dataset.csv` was opened in Excel | Unused | None | Temporary artifact | **Outdated / Junk** |
| `X-VitalGNN.ipynb` | Jupyter Notebook | 22,249 | 411 | 2026-08-22 10:44:19 | 17-cell notebook demonstrating Method 2 split-after-windowing & reading precomputed JSON metrics (`exec=None`) | Offline reference | Reads `results/*final_metrics.json`, `models/xvitalgnn_final.pt` | Implementation + Docs | **Outdated / Unexecuted** |
| `README.md` | Markdown | 36,965 | 544 | 2026-08-22 15:56:43 | Comprehensive standalone-RGCN documentation covering architecture & Phases O–T | Documentation | Self-contained (`results/` PNG refs) | Documentation | **Essential (Pre-Hybrid)** |
| `conference_paper_manuscript.md` | Markdown | 16,080 | 216 | 2026-08-24 19:11:22 | Draft IEEE BHI paper reporting Hybrid Ensemble 98.55% / 0.9705 AUROC & linking `figures/fig1..5.png` | Draft manuscript | References `figures/fig1..5.png` | Documentation | **Experimental / Disputed Claims** |
| `requirements.txt` | Text Config | 309 | 18 | 2026-08-22 11:40:57 | Top-level pip dependency spec (omits `xgboost`, `lightgbm`, `joblib`, `scikit-learn` upper bounds) | Environment setup | Installation reference | Configuration | **Incomplete / Outdated** |

---

## 4. Configuration (`configs/`) — 1 File

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `configs/model_config.yaml` | YAML Config | 10,945 | 245 | 2026-08-22 15:42:47 | Declarative spec & Phases O–S benchmark summary for 12h & 6h models | Passive reference | None at runtime (`src/config.py` is Python truth; YAML is unparsed) | Configuration + Results Summary | **Duplicated / Passive** |

---

## 5. Core Python Package (`src/`) — 19 Files

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `src/__init__.py` | Python Package | 111 | 3 | 2026-08-20 14:27:49 | Package marker with version `1.0.0` | Active | All `src.*` imports | Implementation | **Essential** |
| `src/config.py` | Python Config | 1,981 | 58 | 2026-08-20 14:27:42 | Defines `RANDOM_SEED=42`, `DEVICE`, `VITAL_SIGNS`, `LOOKBACK_HOURS=12`, `PREDICTION_HORIZON=6`, hyperparameters, project paths | Active | Most `src/` and `backend/` modules | Implementation + Configuration | **Essential** |
| `src/preprocessing.py` | Python Module | 3,740 | 100 | 2026-08-20 14:27:58 | `resolve_dataset_path`, `load_and_clean_dataset`, patient-level `split_patient_cohort` (Method 1), `fit_training_statistics` | Offline pipeline | `explainability_validation.py`, `robustness.py`, `scripts/train_hybrid_ensemble.py`, `test_phase_p/q/s.py` | Implementation | **Essential (Method 1 Split)** |
| `src/temporal_features.py` | Python Module | 4,494 | 102 | 2026-08-20 14:28:08 | `extract_temporal_sample_windows` (1 pos per septic pt, stride `W` for controls), `compute_missingness_aware_deltas`, `preprocess_window` (ffill/bfill + median + Z-score) | Active | `src/inference.py`, `src/inference_6h.py`, validation & training scripts | Implementation | **Essential** |
| `src/graph_builder.py` | Python Module | 4,264 | 112 | 2026-08-22 16:27:48 | `build_84node_graph_topology` (329 undirected / 658 directed edges) & `build_graph_from_preprocessed_window` | Active | `src/inference.py`, `X-VitalGNN.ipynb` | Implementation | **Essential** |
| `src/model.py` | Python Module | 3,163 | 85 | 2026-08-20 14:35:11 | `TemporalDynamicsXVitalGNN`: 2-layer `RGCNConv` (11→64→64) + dual mean/max pool (128-d) + MLP (128→64→1) | Active | `src/inference.py`, `src/training.py`, `src/explainability_validation.py`, `src/robustness.py`, `scripts/train_hybrid_ensemble.py` | Implementation | **Essential** |
| `src/losses.py` | Python Module | 1,129 | 33 | 2026-08-20 14:29:22 | `FocalLoss` (`alpha=0.90`, `gamma=1.0`) for imbalanced binary classification | Library only | None (no training caller remains in workspace) | Implementation | **Orphaned / Essential Library** |
| `src/training.py` | Python Module | 3,188 | 84 | 2026-08-20 14:29:31 | `train_xvitalgnn` loop (`AdamW`, early stopping on `val_auroc`) — differs from PNG curves (which stopped Ep 19/20 by AUPRC) | Library only | Calls `src/evaluation.py`; no active caller in repo | Implementation | **Orphaned / Outdated vs Checkpoints** |
| `src/evaluation.py` | Python Module | 2,331 | 67 | 2026-08-20 14:29:41 | `evaluate_loader`: computes loss, acc, prec, rec, spec, f1, AUROC, AUPRC, confusion matrix | Library only | Imported by `src/training.py` | Implementation | **Orphaned Library** |
| `src/explainability.py` | Python Module | 6,890 | 173 | 2026-08-20 14:29:51 | `explain_graph` (20-step IG node/feature attribution; **broken** edge-mask optimizer never passed into RGCN), `format_*_table` | Active | `src/inference.py`, `backend/test_phase_n3.py` | Implementation | **Essential (Edge XAI Broken)** |
| `src/calibration.py` | Python Module | 5,147 | 122 | 2026-08-22 11:50:42 | `XVitalGNNCalibrator`, `get_calibrator`: loads `models/xvitalgnn_*_calibrator.pkl` and maps raw probs/logits via Platt sigmoid | Active | `backend/main.py`, `src/robustness.py`, `backend/test_phase_o.py`, `test_phase_s.py` | Implementation | **Essential** |
| `src/statistical_validation.py` | Python Module | 5,110 | 143 | 2026-08-22 11:55:52 | `compute_cohort_metrics`, `confidence_interval`, `patient_level_bootstrap` (2,000-iter cluster bootstrap) | Test/Offline | `backend/test_phase_p.py` | Implementation | **Essential (No Standalone Runner)** |
| `src/baselines.py` | Python Module | 6,544 | 181 | 2026-08-22 11:59:11 | `extract_clinical_temporal_summary_features` (49-d), `LSTMSequenceModel`, `GRUSequenceModel`, `HomogeneousGCN`, `SingleRelationRGCN` | Test/Model defs | `backend/test_phase_q.py` (state dict loading) | Implementation | **Essential (Phase Q Defs)** |
| `src/ablations.py` | Python Module | 4,103 | 100 | 2026-08-22 12:10:28 | `build_ablation_graph_topology` (`full`, `no_temporal`, `no_cross_vital`, `single_relation`), `AblationXVitalGNN` | Test/Model defs | `backend/test_phase_q.py` | Implementation | **Essential (Phase Q Defs)** |
| `src/inference.py` | Python Module | 26,497 | 578 | 2026-08-22 16:27:31 | `ProductionInferenceEngine` (12h) & **embedded** `ProductionInferenceEngine6H` (6h, duplicated from `inference_6h.py`), IG 20-step XAI | Active | `backend/main.py`, `src/explainability_validation.py`, `src/robustness.py`, `test_phase_n2..t.py` | Implementation | **Essential (Duplicated 6h Engine)** |
| `src/inference_6h.py` | Python Module | 18,496 | 418 | 2026-08-22 11:18:53 | Standalone 6h/42-node engine with hardcoded `CHECKPOINT_6H_PATH = r"c:\Users\..."` and duplicate `TemporalDynamicsXVitalGNN_6H` | Legacy / Test | `src/explainability_validation.py`, `src/robustness.py`, `backend/test_phase_n3/o.py` | Implementation | **Duplicated / Superseded by `inference.py`** |
| `src/explainability_validation.py` | Python Module | 31,813 | 724 | 2026-08-22 14:40:08 | Phase R suite: validates node mapping, vital/temporal/feature/edge/missingness attributions, stability (`n=20`), perturbation sanity, case studies | Offline script | Generated 13 Phase R `results/` artifacts; verified by `backend/test_phase_r.py` | Implementation + Validation Runner | **Essential (Phase R)** |
| `src/robustness.py` | Python Module | 33,829 | 766 | 2026-08-22 15:34:13 | Phase S suite: audits `Dataset.csv` columns, evaluates val cohort artificial/structured missingness, subgroups, perturbations (uses `auc()` bug) | Offline script | Generated 11 Phase S `results/` artifacts; verified by `backend/test_phase_s.py` | Implementation + Validation Runner | **Essential (Phase S)** |
| `src/hybrid_ensemble.py` | Python Module | 13,180 | 337 | 2026-08-24 15:31:54 | `HybridEnsembleClassifier` (XGB/LGB wrapper + val sweep), `extract_gnn_embeddings_from_dataset`, `build_demographic_feature_matrix` (10 demo/stat feats w/ `ICULOS/100`) | Offline experimental | `scripts/train_hybrid_ensemble.py`, `backend/test_hybrid_ensemble.py` | Implementation | **Experimental / Disconnected from App** |

---

## 6. Standalone Scripts (`scripts/`) — 2 Files

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `scripts/train_hybrid_ensemble.py` | Python Script | 12,457 | 244 | 2026-08-24 15:39:25 | Trains & evaluates 12h & 6h Hybrid XGBoost/LightGBM on Method 1 splits using M2-trained RGCN embeddings + demographics; saves `.pkl` & JSON | Offline experimental | Generated 4 `models/hybrid_*.pkl` + `results/hybrid_ensemble_results.json` | Implementation + Experiment Runner | **Experimental (Leakage Artifact)** |
| `scripts/generate_paper_figures.py` | Python Script | 17,064 | 317 | 2026-08-24 19:10:22 | Renders `figures/fig1..5.png` for manuscript using Matplotlib diagrams, hardcoded CM arrays (`fig4`), and **synthetic** curves/matrices (`fig3`, `fig5`) | Offline visual script | Generated `figures/fig1..fig5.png` | Implementation + Visualization Generator | **Experimental / Partially Synthetic** |

---

## 7. Backend API & Test Suites (`backend/`) — 15 Files

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `backend/main.py` | Python FastAPI | 31,593 | 604 | 2026-08-22 16:21:53 | REST server (`/`, `/static`, `/api/health`, `/api/model-info`, `/api/demo-data/{type}`, `/api/predict`, `/api/upload-csv`), CORS `*`, Platt calibration integration | Active | Primary backend runtime serving `frontend/*` & tested by `test_phase_*` | Implementation | **Essential** |
| `backend/schemas.py` | Python Pydantic | 1,749 | 37 | 2026-08-22 11:10:15 | `VitalSignRow`, `PredictionRequest` (accepts `vitals` or `observations`, validates `model in {'6h','12h'}`), `HealthResponse` | Active | Imported by `backend/main.py` | Implementation | **Essential** |
| `backend/requirements.txt` | Text Config | 138 | 8 | 2026-08-21 08:50:02 | Minimal backend pip list (`fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `torch`, `torch-geometric`, `pandas`, `numpy`; omits `scikit-learn`, `scipy`) | Reference | Outpaced by Phase O `scikit-learn`/`pickle` calibration import | Configuration | **Outdated** |
| `backend/verify_server.py` | Python Script | 1,681 | 36 | 2026-09-11 11:21:26 | Live HTTP smoke script probing `http://127.0.0.1:8000/` (`GET /`, demo low/high, `POST /api/predict` 12h/6h) | Manual smoke test | Requires running `uvicorn` on port 8000 | Test Suite | **Active Utility** |
| `backend/test_phase_n2.py` | Python Test | 11,038 | 225 | 2026-08-22 11:11:00 | 14 API `TestClient` tests (asserts pre-Phase-O response schema `d['model']['threshold']` & `0.30/0.36`, mismatched to Phase T) | Broken/Stale | Uses `backend.main.app` | Test Suite | **Outdated (Stale Schema)** |
| `backend/test_phase_n3.py` | Python Test | 10,835 | 206 | 2026-08-22 11:20:20 | 12 XAI integration tests against inference engines & `/api/predict` (pre-Phase-O/T schema mismatches possible) | Stale | Uses `src/inference.py`, `src/inference_6h.py`, `backend.main` | Test Suite | **Outdated (Pre-Phase O)** |
| `backend/test_phase_n4.py` | Python Test | 10,944 | 225 | 2026-08-22 11:28:20 | 14 UI & API integration checks validating HTML IDs and `/api/predict` responses | Stale | Uses `backend.main`, `frontend/index.html` | Test Suite | **Outdated (Pre-Phase O/T)** |
| `backend/test_phase_n5.py` | Python Test | 16,072 | 341 | 2026-08-22 11:42:16 | 20 pre-calibration scientific audit tests checking splits, leakage, UI/API contracts | Stale | Uses `backend.main`, `src/*` | Test Suite | **Outdated (Pre-Phase O/T)** |
| `backend/test_phase_o.py` | Python Test | 9,194 | 194 | 2026-08-22 11:50:53 | 14 Phase O calibration tests verifying calibrator `.pkl` loading, determinism, Brier/ECE improvement, test-set isolation | Validation test | `src/calibration.py`, `src/inference*.py`, `models/*_calibrator.pkl` | Test Suite | **Essential (Phase O)** |
| `backend/test_phase_p.py` | Python Test | 10,321 | 218 | 2026-08-22 11:56:28 | 15 Phase P tests verifying `patient_level_bootstrap`, JSON outputs, `invalid_replicates == 0`, checkpoint SHA256s | Validation test | `src/statistical_validation.py`, `src/preprocessing.py`, `results/*bootstrap*` | Test Suite | **Essential (Phase P)** |
| `backend/test_phase_q.py` | Python Test | 13,756 | 272 | 2026-08-22 12:34:54 | 16 Phase Q tests checking `models/baselines/*` exist, test window counts `5107`, SHA256s, and CSV/JSON consistency | Validation test | `src/baselines.py`, `src/ablations.py`, `results/*comparison*` | Test Suite | **Essential (Phase Q)** |
| `backend/test_phase_r.py` | Python Test | 26,824 | 482 | 2026-08-22 14:41:15 | 20 Phase R checks validating attribution JSONs, lattice dimensions, stability JSON, case studies, PNG artifacts | Validation test | `src/explainability_validation.py`, Phase R `results/` | Test Suite | **Essential (Phase R)** |
| `backend/test_phase_s.py` | Python Test | 13,889 | 290 | 2026-08-22 15:36:32 | 20 Phase S checks verifying subgroup audit JSON, missingness robustness JSONs/PNGs, perturbation stability | Validation test | `src/robustness.py`, Phase S `results/` | Test Suite | **Essential (Phase S)** |
| `backend/test_phase_t.py` | Python Test | 17,517 | 373 | 2026-08-22 15:54:46 | 20 Phase T tests checking SHA256 immutability, FastAPI calibrated responses, UI files, health/model-info endpoints | Active integration test | `backend/main.py`, `frontend/*`, `models/*` | Test Suite | **Essential (Latest UI/API)** |
| `backend/test_hybrid_ensemble.py` | Python Unittest | 4,766 | 109 | 2026-08-24 15:18:05 | 6 `unittest` tests on synthetic 138-d arrays verifying `HybridEnsembleClassifier` fit/predict/save & GNN SHA256 immutability | Active unit test | `src/hybrid_ensemble.py`, `models/xvitalgnn_*.pt` | Test Suite | **Essential (Hybrid Unit)** |

---

## 8. Frontend Dashboard (`frontend/`) — 4 Files

| Relative Path | File Type | Size (Bytes) | Lines | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `frontend/index.html` | HTML5 | 29,223 | 520 | 2026-08-22 15:53:17 | CDSS UI with 6h/12h toggle, editable vital grid, CSV upload, risk gauge, vitals chart (Chart.js CDN), heatmap & canvas graph lattice | Active | Served by `backend/main.py:/` | Implementation | **Essential** |
| `frontend/style.css` | CSS3 | 10,879 | 554 | 2026-08-22 15:53:58 | Light clinical design system styling dashboard cards, risk badges, and heatmap grids | Active | Loaded by `frontend/index.html` via `/static/style.css` | Implementation | **Essential** |
| `frontend/app.js` | JavaScript | 38,512 | 1,038 | 2026-08-22 16:22:38 | Interactive UI logic, REST calls (`/api/*`), 42/84-node canvas lattice renderer, Chart.js trend lines, JSON export | Active | Loaded by `frontend/index.html` via `/static/app.js` | Implementation | **Essential** |
| `frontend/package.json` | JSON Config | 377 | 18 | 2026-08-21 08:50:29 | Unused Vite/Node scaffold manifest (`chart.js` is actually loaded via CDN in `index.html`, no `node_modules/` present) | Unused | None (`index.html` served statically via FastAPI) | Configuration | **Outdated / Unused Scaffold** |

---

## 9. Saved Model Checkpoints & Artifacts (`models/`) — 13 Files

| Relative Path | File Type | Size (Bytes) | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `models/xvitalgnn_final.pt` | PyTorch Checkpoint | 97,029 | 2026-08-20 15:13:21 | Primary 12h/84-node RGCN weights (`22,849` params), Method 2 `training_stats`, `threshold=0.36`, `best_epoch=10` | Active | `src/inference.py`, `backend/main.py`, Phase O/P/Q/R/S, `train_hybrid_ensemble.py` | Checkpoint + Train Metadata | **Essential (Immutable Core)** |
| `models/xvitalgnn_6h_final.pt` | PyTorch Checkpoint | 97,077 | 2026-08-22 07:58:53 | 6h/42-node RGCN weights (`22,849` params), Method 2 `training_stats`, `threshold=0.30`, `best_epoch=9` (`76,666.5s` runtime logged) | Active | `src/inference.py`, `src/inference_6h.py`, `backend/main.py`, Phase O/P/R/S, Hybrid 6h | Checkpoint + Train Metadata | **Essential (Immutable Core)** |
| `models/xvitalgnn_12h_calibrator.pkl` | Pickle (`dict`) | 1,538 | 2026-08-22 11:50:32 | Platt Scaling `LogisticRegression` (`coef=3.5305`, `intercept=-1.9111`) fitted on Method 1 12h Val (`5,135` windows), calibrated thresh `0.02` | Active | `src/calibration.py`, `backend/main.py`, `src/robustness.py`, Phase P | Model Artifact | **Essential** |
| `models/xvitalgnn_6h_calibrator.pkl` | Pickle (`dict`) | 1,537 | 2026-08-22 11:50:32 | Platt Scaling `LogisticRegression` (`coef=4.5950`, `intercept=-0.8032`) fitted on Method 1 6h Val (`11,102` windows), calibrated thresh `0.01` | Active | `src/calibration.py`, `backend/main.py`, `src/robustness.py`, Phase P | Model Artifact | **Essential** |
| `models/baselines/clinical_logistic_regression.pkl` | Joblib Pickle | 2,390 | 2026-08-22 12:13:59 | `LogisticRegression(class_weight='balanced')` + `StandardScaler()` (49 clinical features, thresh `0.40`) | Phase Q archive | `backend/test_phase_q.py` | Model Artifact | **Essential (Phase Q Baseline)** |
| `models/baselines/lstm.pt` | PyTorch Checkpoint | 218,773 | 2026-08-22 12:14:34 | 2-layer LSTM baseline (`53,825` params, thresh `0.31`) | Phase Q archive | `backend/test_phase_q.py` | Model Checkpoint | **Essential (Phase Q Baseline)** |
| `models/baselines/gru.pt` | PyTorch Checkpoint | 164,997 | 2026-08-22 12:15:42 | 2-layer GRU baseline (`40,385` params, thresh `0.31`) | Phase Q archive | `backend/test_phase_q.py` | Model Checkpoint | **Essential (Phase Q Baseline)** |
| `models/baselines/gcn.pt` | PyTorch Checkpoint | 56,341 | 2026-08-22 12:20:14 | Homogeneous 2-layer GCN (`13,249` params, thresh `0.35`) | Phase Q archive | `backend/test_phase_q.py` | Model Checkpoint | **Essential (Phase Q Baseline)** |
| `models/baselines/single_relation_rgcn.pt` | PyTorch Checkpoint | 76,757 | 2026-08-22 12:23:01 | Single-Relation RGCN (`18,049` params, thresh `0.36`, shared across Baseline & Ablation #4) | Phase Q archive | `backend/test_phase_q.py` | Model Checkpoint | **Essential (Phase Q Baseline)** |
| `models/hybrid_xgboost_12h.pkl` | Joblib Pickle | 478,935 | 2026-08-24 15:41:38 | 138-d `HybridEnsembleClassifier` (`XGBClassifier`, `n_estimators=200`, `spw=45.27`, #1 feat `demo_iculos_norm`) | Offline experimental | None at runtime; generated by `scripts/train_hybrid_ensemble.py` | Experimental Model | **Experimental (Sampling Artifact)** |
| `models/hybrid_lightgbm_12h.pkl` | Joblib Pickle | 589,481 | 2026-08-24 15:41:42 | 138-d `HybridEnsembleClassifier` (`LGBMClassifier`, `n_estimators=200`, #1 feat `demo_iculos_norm` 734/4844 splits) | Offline experimental | None at runtime; generated by `scripts/train_hybrid_ensemble.py` | Experimental Model | **Experimental (Sampling Artifact)** |
| `models/hybrid_xgboost_6h.pkl` | Joblib Pickle | 466,763 | 2026-08-24 15:43:40 | 138-d 6h `HybridEnsembleClassifier` (`XGBClassifier`, `spw=86.57`, top `gnn_emb_117`, `demo_iculos_norm`) | Offline experimental | None at runtime; generated by `scripts/train_hybrid_ensemble.py` | Experimental Model | **Experimental (Sampling Artifact)** |
| `models/hybrid_lightgbm_6h.pkl` | Joblib Pickle | 626,985 | 2026-08-24 15:43:47 | 138-d 6h `HybridEnsembleClassifier` (`LGBMClassifier`, #1 `demo_iculos_norm` 716/5186 splits) | Offline experimental | None at runtime; generated by `scripts/train_hybrid_ensemble.py` | Experimental Model | **Experimental (Sampling Artifact)** |

---

## 10. Results & Experimental Artifacts (`results/`) — 63 Files

| Relative Path | File Type | Size (Bytes) | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `results/final_metrics.json` | JSON | 1,622 | 2026-08-20 15:13:34 | 12h Method 2 raw eval & training summary + legacy `baseline_6h` / `previous_12h` dicts | Active (API `/api/model-info`) | `backend/main.py`, `X-VitalGNN.ipynb` | Evaluation Evidence | **Essential** |
| `results/confusion_matrix.png` | PNG Image | 31,815 | 2026-08-20 15:13:33 | 12h Method 2 test confusion matrix (`TP=89, TN=3036, FP=2035, FN=24`) | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/training_curves.png` | PNG Image | 148,903 | 2026-08-20 15:13:33 | 12h training loss & Val AUROC/AUPRC curves (Epochs 1–20, Best Ep 10 by AUPRC) | Evidence of training | Visual proof of Ep 10/20 run | Training Evidence | **Essential (Sole Train Log)** |
| `results/pr_curve.png` | PNG Image | 46,788 | 2026-08-20 15:13:34 | 12h Method 2 test Precision-Recall curve (`AUPRC=0.0652`) | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/roc_curve.png` | PNG Image | 60,657 | 2026-08-20 15:13:34 | 12h Method 2 test ROC curve (`AUROC=0.7517`) | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/explainability_summary.json` | JSON | 6,619 | 2026-08-20 15:21:08 | 12h `explain_graph` pos/neg samples (pt 188 vs pt 19) showing uniform `0.0030` edge weights | Offline XAI | `test_phase_r.py` (reference) | Generated Output | **Essential (Shows Edge Bug)** |
| `results/explainability_positive.png` | PNG Image | 144,783 | 2026-08-20 15:21:07 | 12h Patient 188 IG node/feature/edge plot | Documentation | Visual archive | Generated Output | **Essential** |
| `results/explainability_negative.png` | PNG Image | 145,206 | 2026-08-20 15:21:08 | 12h Patient 19 IG node/feature/edge plot | Documentation | Visual archive | Generated Output | **Essential** |
| `results/global_attribution_heatmap.png` | PNG Image | 146,770 | 2026-08-20 15:21:08 | 12h cohort mean IG heatmap across `[T-17h..T-6h]` | Documentation | Visual archive | Generated Output | **Essential** |
| `results/6h_final_metrics.json` | JSON | 1,078 | 2026-08-22 07:59:19 | 6h Method 2 raw test (`N=11,112`, AUROC `0.7057`, CM `90/6529/4455/38`) & val stats | Active (API `/api/model-info`) | `backend/main.py`, `X-VitalGNN.ipynb` | Evaluation Evidence | **Essential** |
| `results/6h_confusion_matrix.png` | PNG Image | 31,684 | 2026-08-22 07:58:56 | 6h Method 2 test confusion matrix | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/6h_pr_curve.png` | PNG Image | 46,890 | 2026-08-22 07:58:56 | 6h Method 2 test PR curve (`AUPRC=0.0376`) | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/6h_roc_curve.png` | PNG Image | 66,526 | 2026-08-22 07:58:56 | 6h Method 2 test ROC curve (`AUROC=0.7057`) | Documentation | `X-VitalGNN.ipynb` | Generated Output | **Essential** |
| `results/6h_training_curves.png` | PNG Image | 150,622 | 2026-08-22 07:58:56 | 6h training loss & Val AUROC/AUPRC curves (Epochs 1–19, Best Ep 9 by AUPRC) | Evidence of training | Visual proof of Ep 9/19 run | Training Evidence | **Essential (Sole Train Log)** |
| `results/6h_explainability_summary.json` | JSON | 3,291 | 2026-08-22 07:59:19 | 6h pos/neg sample IG outputs (pt 188 vs pt 2) | Offline XAI | Visual/audit reference | Generated Output | **Essential** |
| `results/6h_explainability_positive.png` | PNG Image | 89,440 | 2026-08-22 07:59:15 | 6h Patient 188 IG node & feature attribution bar chart | Documentation | Visual archive | Generated Output | **Essential** |
| `results/6h_explainability_negative.png` | PNG Image | 86,837 | 2026-08-22 07:59:16 | 6h Patient 2 IG node & feature attribution bar chart | Documentation | Visual archive | Generated Output | **Essential** |
| `results/6h_global_attribution_heatmap.png` | PNG Image | 85,070 | 2026-08-22 07:59:19 | 6h global IG vital x time heatmap (`[T-11h..T-6h]`) | Documentation | Visual archive | Generated Output | **Essential** |
| `results/12h_calibration_metrics.json` | JSON | 8,259 | 2026-08-22 11:50:32 | Phase O 12h Val calibration metrics (raw vs Platt vs Isotonic, 10-bin reliability stats) | Phase O verification | `backend/test_phase_o.py` | Evaluation Evidence | **Essential** |
| `results/6h_calibration_metrics.json` | JSON | 8,162 | 2026-08-22 11:50:32 | Phase O 6h Val calibration metrics (raw vs Platt vs Isotonic) | Phase O verification | `backend/test_phase_o.py` | Evaluation Evidence | **Essential** |
| `results/calibration_comparison.json` | JSON | 1,142 | 2026-08-22 11:50:32 | Phase O combined summary of selected Platt Scaling metrics (`12h` & `6h`) | Phase O verification | `backend/test_phase_o.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/12h_calibration_curve.png` | PNG Image | 240,320 | 2026-08-22 11:50:32 | 12h reliability diagram (raw vs Platt vs Isotonic) | Documentation | `README.md` | Generated Output | **Essential** |
| `results/6h_calibration_curve.png` | PNG Image | 236,029 | 2026-08-22 11:50:32 | 6h reliability diagram (raw vs Platt vs Isotonic) | Documentation | `README.md` | Generated Output | **Essential** |
| `results/12h_bootstrap_results.json` | JSON | 3,524 | 2026-08-22 11:55:43 | Phase P 12h patient-level 2,000-bootstrap CIs (`N=5,107`, AUROC `0.7629`) | Phase P verification | `backend/test_phase_p.py` | Evaluation Evidence | **Essential** |
| `results/6h_bootstrap_results.json` | JSON | 3,544 | 2026-08-22 11:55:43 | Phase P 6h patient-level 2,000-bootstrap CIs (`N=11,095`, AUROC `0.7235`) | Phase P verification | `backend/test_phase_p.py` | Evaluation Evidence | **Essential** |
| `results/bootstrap_comparison.json` | JSON | 10,788 | 2026-08-22 11:55:43 | Combined Phase P summary + `comparison_table` (`12h` vs `6h` deltas) | Phase P verification | `backend/test_phase_p.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/12h_bootstrap_metrics.png` | PNG Image | 310,287 | 2026-08-22 11:55:41 | 12h bootstrap distribution histograms (`AUROC`, `AUPRC`, `Sens`, `Spec`, `F1`, `Brier`) | Documentation | `README.md` | Generated Output | **Essential** |
| `results/6h_bootstrap_metrics.png` | PNG Image | 330,397 | 2026-08-22 11:55:42 | 6h bootstrap distribution histograms | Documentation | `README.md` | Generated Output | **Essential** |
| `results/bootstrap_model_comparison.png` | PNG Image | 140,315 | 2026-08-22 11:55:43 | Side-by-side 12h vs 6h 95% CI error-bar plot | Documentation | `README.md` | Generated Output | **Essential** |
| `results/baseline_comparison.csv` | CSV Table | 1,223 | 2026-08-22 12:33:17 | Phase Q 6-baseline test table (`N=5,107` Method 1 Test) | Phase Q verification | `backend/test_phase_q.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/baseline_comparison.json` | JSON | 2,880 | 2026-08-22 12:33:17 | JSON mirror of `baseline_comparison.csv` (omits paired bootstrap CIs) | Phase Q verification | `backend/test_phase_q.py` | Evaluation Evidence | **Duplicated / Essential** |
| `results/ablation_comparison.csv` | CSV Table | 1,308 | 2026-08-22 12:33:17 | Phase Q 6-ablation test table (`N=5,107` Method 1 Test) | Phase Q verification | `backend/test_phase_q.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/ablation_comparison.json` | JSON | 2,965 | 2026-08-22 12:33:17 | JSON mirror of `ablation_comparison.csv` | Phase Q verification | `backend/test_phase_q.py` | Evaluation Evidence | **Duplicated / Essential** |
| `results/baseline_auroc_comparison.png` | PNG Image | 133,540 | 2026-08-22 12:34:15 | Horizontal bar chart of Phase Q baseline AUROC values | Documentation | `README.md` | Generated Output | **Essential** |
| `results/baseline_auprc_comparison.png` | PNG Image | 139,370 | 2026-08-22 12:34:15 | Bar chart of Phase Q baseline AUPRC values | Documentation | `README.md` | Generated Output | **Essential** |
| `results/baseline_f1_comparison.png` | PNG Image | 119,957 | 2026-08-22 12:34:16 | Bar chart of Phase Q baseline F1 values | Documentation | `README.md` | Generated Output | **Essential** |
| `results/ablation_comparison.png` | PNG Image | 192,344 | 2026-08-22 12:34:17 | Dual-panel AUROC/AUPRC chart of Phase Q ablations | Documentation | `README.md` | Generated Output | **Essential** |
| `results/12h_temporal_attribution.json` | JSON | 4,723 | 2026-08-22 14:40:28 | Phase R 12h validation sample temporal attribution (`T-17h` 20.86% .. `T-6h` 3.71%) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/6h_temporal_attribution.json` | JSON | 2,348 | 2026-08-22 14:40:28 | Phase R 6h validation sample temporal attribution (`T-11h`..`T-6h`, peak `T-10h` 28.90%) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/12h_temporal_attribution.png` | PNG Image | 139,613 | 2026-08-22 14:40:29 | Bar plot of `12h_temporal_attribution.json` | Phase R visual | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/6h_temporal_attribution.png` | PNG Image | 106,020 | 2026-08-22 14:40:30 | Bar plot of `6h_temporal_attribution.json` | Phase R visual | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/12h_vital_time_heatmap.json` | JSON | 2,932 | 2026-08-22 14:40:30 | 7 x 12 single-patient IG node matrix (`val_labels_12h == 1` index 0) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/6h_vital_time_heatmap.json` | JSON | 1,614 | 2026-08-22 14:40:30 | 7 x 6 single-patient IG node matrix | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/12h_vital_time_heatmap.png` | PNG Image | 249,450 | 2026-08-22 14:40:31 | Annotated 7 x 12 IG heatmap plot | Phase R visual | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/6h_vital_time_heatmap.png` | PNG Image | 179,176 | 2026-08-22 14:40:32 | Annotated 7 x 6 IG heatmap plot | Phase R visual | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/feature_attribution_12h.json` | JSON | 3,211 | 2026-08-22 14:40:32 | 12h dynamic (`71.35%`) vs static (`28.65%`) IG breakdown (Missingness Mask `37.54%`) | Phase R verification | `backend/test_phase_r.py`, `README.md` | Generated Output | **Essential** |
| `results/feature_attribution_6h.json` | JSON | 3,210 | 2026-08-22 14:40:32 | 6h dynamic (`67.18%`) vs static (`32.82%`) IG breakdown (Missingness Mask `33.04%`) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/missingness_attribution.json` | JSON | 475 | 2026-08-22 14:40:32 | 12h sample missingness attribution (`15/84` = `17.86%` missing, `37.54%` IG weight) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/explanation_stability.json` | JSON | 222 | 2026-08-22 14:40:36 | 20-run determinism check (`0.0` diff across probability & all IG arrays) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/explanation_validation_summary.json` | JSON | 44,874 | 2026-08-22 14:40:50 | Full Phase R bundle incl. perturbation sanity (`1.30x`) & 6 val case studies (with uniform `0.0030` edge weights) | Phase R verification | `backend/test_phase_r.py` | Generated Output | **Essential** |
| `results/available_subgroup_variables.json` | JSON | 5,633 | 2026-08-22 15:34:29 | Schema/missingness audit of all 44 `Dataset.csv` columns & unavailable variables | Phase S verification | `backend/test_phase_s.py` | Evaluation Evidence | **Essential** |
| `results/missingness_robustness_12h.json` | JSON | 3,103 | 2026-08-22 15:35:30 | 12h Val (`N=5,135`) 0%–40% artificial missingness stress metrics | Phase S verification | `backend/test_phase_s.py` | Evaluation Evidence | **Essential** |
| `results/missingness_robustness_6h.json` | JSON | 3,112 | 2026-08-22 15:35:30 | 6h Val (`N=11,102`) 0%–40% artificial missingness stress metrics | Phase S verification | `backend/test_phase_s.py` | Evaluation Evidence | **Essential** |
| `results/missingness_robustness_12h.png` | PNG Image | 109,475 | 2026-08-22 15:35:31 | 12h missingness stress degradation curve | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/missingness_robustness_6h.png` | PNG Image | 110,555 | 2026-08-22 15:35:31 | 6h missingness stress degradation curve | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/subgroup_robustness.json` | JSON | 3,693 | 2026-08-22 15:36:08 | 12h Val Age/Sex/ICU Unit stratification metrics (`auc()` bug affects AUPRC) | Phase S verification | `backend/test_phase_s.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/age_robustness.png` | PNG Image | 97,993 | 2026-08-22 15:36:08 | 12h Age subgroup bar chart | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/sex_robustness.png` | PNG Image | 78,045 | 2026-08-22 15:36:09 | 12h Sex subgroup bar chart | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/icu_robustness.png` | PNG Image | 94,810 | 2026-08-22 15:36:09 | 12h ICU Unit subgroup bar chart | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/input_perturbation_robustness.json` | JSON | 2054 | 2026-08-22 15:36:12 | Calibration probability sensitivity under fixed clinical perturbations (`max mean |shift| = 0.0162`) | Phase S verification | `backend/test_phase_s.py`, `README.md` | Evaluation Evidence | **Essential** |
| `results/input_perturbation_robustness.png` | PNG Image | 121,253 | 2026-08-22 15:36:13 | Dual panel plot of vital perturbation shifts | Phase S visual | `README.md` | Generated Output | **Essential** |
| `results/robustness_summary.json` | JSON | 22,571 | 2026-08-22 15:36:13 | Combined Phase S output bundle incl. `structured_missingness_12h` (Scenarios A–F) | Phase S verification | `backend/test_phase_s.py` | Evaluation Evidence | **Essential** |
| `results/hybrid_ensemble_results.json` | JSON | 9,133 | 2026-08-24 15:43:47 | Hybrid 12h & 6h XGB/LGB held-out test metrics across 3 modes (subject to `ICULOS` sampling artifact) | Experimental log | Generated by `scripts/train_hybrid_ensemble.py`; cited by `conference_paper_manuscript.md` | Experimental Output | **Experimental / Scientifically Invalidated** |

---

## 11. Paper Figures (`figures/`) — 5 Files

| Relative Path | File Type | Size (Bytes) | Last Modified | Technical Purpose | Active Use | Dependent Components | Classification | Lifecycle Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `figures/fig1_system_architecture.png` | PNG Image | 364,453 | 2026-08-24 19:10:37 | Pipeline flowchart from `generate_paper_figures.py` (right box edge clipped by Matplotlib limits) | Manuscript figure | `conference_paper_manuscript.md` | Generated Output | **Defective Layout (Clipped)** |
| `figures/fig2_graph_topology.png` | PNG Image | 396,981 | 2026-08-24 19:10:39 | 42-node schematic labeling `T-5h..T-0h` (code uses `T-11h..T-6h`) & drawing vertical lines instead of cliques | Manuscript figure | `conference_paper_manuscript.md` | Generated Output | **Inaccurate Schematic** |
| `figures/fig3_roc_prc_curves.png` | PNG Image | 572,358 | 2026-08-24 19:10:41 | Power-law / logistic **synthetic** ROC & PRC curves + nonexistent baselines (`Random Forest`, `Standalone XGBoost`) | Manuscript figure | `conference_paper_manuscript.md` | Synthetic Figure | **Synthetic / Fabricated Data** |
| `figures/fig4_confusion_matrices.png` | PNG Image | 194,550 | 2026-08-24 19:10:43 | Confusion matrices plotting authentic Method 1 Test counts (`4970/30/44/63` and `4885/115/21/86`) from Hybrid XGBoost 12h | Manuscript figure | `conference_paper_manuscript.md` | Generated Output | **Artifact Metrics Accurate (Model Invalidated)** |
| `figures/fig5_xai_attribution_heatmap.png` | PNG Image | 234,878 | 2026-08-24 19:10:44 | **Synthetic** (`np.random.seed(42)` + manual surges) 7x12 heatmap with `T-11h..T-0h` & fabricated `HR #1` chart | Manuscript figure | `conference_paper_manuscript.md` | Synthetic Figure | **Synthetic / Fabricated Data** |

