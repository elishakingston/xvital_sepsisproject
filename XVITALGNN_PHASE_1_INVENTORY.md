# X-VitalGNN Phase 1: Project Inventory and Backup Report

**Date:** 2026-12-09  
**Project Root (Absolute):** `c:\Users\srikr\OneDrive\Desktop\project`  
**Backup Location (Absolute):** `c:\Users\srikr\OneDrive\Desktop\X-VitalGNN_Backups\X-VitalGNN_backup_20261209_102659`  
**Scope:** Journal-extension readiness inventory and timestamped external preservation backup. All existing source code, datasets, checkpoints, documentation, and results remain untouched.

---

## 1. Executive Summary

A complete non-destructive inventory and external timestamped backup of the **Temporal-Dynamics X-VitalGNN** project (`c:\Users\srikr\OneDrive\Desktop\project`) has been completed. Prior to creating this report, the workspace held **157 files** total: **128** core project files (`64,492,391 B` across `Dataset.csv`, source modules, scripts, configs, notebooks, web app, models, results, and paper figures), **8** pre-existing forensic audit reports inside `audit_reports/` (`220,347 B`), and **21** Python `__pycache__/` bytecode files (`293,751 B`). No `.git/` version-control directory exists.

### Phase 1 Task Completion Matrix

| Task # | Inventory Task | Completion Status | Verification Summary & Evidence |
| :---: | :--- | :---: | :--- |
| **Task 1** | Project Folder Identification | **COMPLETE** | Enumerated full tree (`136` non-cache files + `21` `__pycache__`), entry points, unused/duplicate/broken files (`src/inference_6h.py` vs `src/inference.py`, `frontend/package.json`, `~$ataset.csv`, `backend/test_phase_n2..n5.py`). |
| **Task 2** | Original Project Backup | **COMPLETE** | Created timestamped external mirror at `c:\Users\srikr\OneDrive\Desktop\X-VitalGNN_Backups\X-VitalGNN_backup_20261209_102659` (`134` files, `9,993,810 bytes`), excluding `Dataset.csv`, `~$ataset.csv`, and `__pycache__/`. Passed **100% 1-to-1 SHA256 & byte-size check**. |
| **Task 3** | Dataset Inventory | **COMPLETE** | Audited `c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv` (`54,525,952 B`, `546,123` raw rows / `546,122` valid rows, `14,057` patients, `44` cols, `1` corrupt trailing `NaN` row); documented 2 distinct split methodologies (`Method 1` vs `Method 2`), stored normalization stats, and absence of separate split/preprocessed files. |
| **Task 4** | Source Code & Notebook Inventory | **COMPLETE** | Categorized all `19` modules in `src/`, `2` scripts in `scripts/`, `15` files in `backend/`, `4` files in `frontend/`, `1` config in `configs/`, and `X-VitalGNN.ipynb` (`execution_count=None`). Confirmed **original RGCN training & Phase O/P/Q runner scripts are missing**. |
| **Task 5** | Model Checkpoint Inventory | **COMPLETE** | Audited all `13` serialized model files (`8` in `models/`, `5` in `models/baselines/`) via non-executing byte/SHA256 checks (`zipfile.testzip()` CRC check for `.pt`, pickle magic bytes `0x8005` for `.pkl`) and cross-referenced codebase/JSON metadata. Zero `.pth`, `.ckpt`, `.onnx`, or `.ubj` files exist. |
| **Task 6** | Experimental Results Inventory | **COMPLETE** | Cataloged all `63` `results/` files, `5` `figures/` PNGs, `README.md`, `configs/model_config.yaml`, and `conference_paper_manuscript.md`. Reconciled recorded metrics against **unbacked manuscript claims**, **synthetic figures (`fig3`, `fig5`)**, **`demo_iculos_norm` sampling leakage**, and **Method 1 ↔ Method 2 split overlap (`68.5%`)**. |

---

## 2. Project Directory Structure

### Verified Non-Cache Directory Tree (`c:\Users\srikr\OneDrive\Desktop\project`)

```text
c:\Users\srikr\OneDrive\Desktop\project\   (136 non-cache files + 21 __pycache__ files before this report)
├── Dataset.csv                             (54,525,952 B)  PhysioNet/CinC 2019 ICU sepsis tabular CSV (excluded from backup)
├── ~$ataset.csv                            (162 B)         Excel temporary lock file (excluded from backup)
├── README.md                               (36,965 B)      Standalone RGCN documentation (Phases O–T)
├── X-VitalGNN.ipynb                        (22,249 B)      Unexecuted 17-cell notebook (Method 2 split + JSON reader)
├── conference_paper_manuscript.md          (16,080 B)      IEEE BHI draft manuscript (Hybrid GNN-XGBoost claims)
├── requirements.txt                        (309 B)         Top-level pip deps (omits xgboost, lightgbm, joblib)
├── audit_reports/                          (8 files, 220,347 B)  Prior forensic audit documentation & master CSV
├── configs/
│   └── model_config.yaml                   (10,945 B)      Passive YAML architecture & Phases O–S metrics summary
├── src/                                    (19 files, 177,059 B)  Core ML/GNN package (Python 3)
│   ├── __init__.py                         (111 B)
│   ├── config.py                           (1,981 B)       Canonical hyperparameters, seeds, graph dims, paths
│   ├── preprocessing.py                    (3,740 B)       Dataset loader, boundary cleaner, Method 1 patient split
│   ├── temporal_features.py                (4,494 B)       Window extraction, ffill/bfill, Z-score norm, deltas
│   ├── graph_builder.py                    (4,264 B)       84-node bi-relational graph constructor (12h lookback)
│   ├── model.py                            (3,163 B)       TemporalDynamicsXVitalGNN (2-layer RGCNConv, 22,849 params)
│   ├── losses.py                           (1,129 B)       FocalLoss (alpha=0.90, gamma=1.0)
│   ├── training.py                         (3,188 B)       Library trainer (val_auroc stopping; no caller script)
│   ├── evaluation.py                       (2,331 B)       Library metric helper (AUROC, AUPRC, confusion matrix)
│   ├── explainability.py                   (6,890 B)       20-step IG node/feature XAI + broken edge-mask optimizer
│   ├── calibration.py                      (5,147 B)       XVitalGNNCalibrator (Platt scaling loader)
│   ├── statistical_validation.py           (5,110 B)       2,000-iteration patient-level bootstrap library
│   ├── baselines.py                        (6,544 B)       LSTM, GRU, HomogeneousGCN, SingleRelationRGCN, 49-feat extractor
│   ├── ablations.py                        (4,103 B)       AblationXVitalGNN & graph topology ablations
│   ├── inference.py                        (26,497 B)      12h & duplicate 6h ProductionInferenceEngine + XAI
│   ├── inference_6h.py                     (18,496 B)      Standalone 6h/42-node engine (hardcoded Windows path L16)
│   ├── explainability_validation.py        (31,813 B)      Phase R XAI validation runner
│   ├── robustness.py                       (33,829 B)      Phase S validation missingness/subgroup runner
│   └── hybrid_ensemble.py                  (13,180 B)      Offline 138-d GNN+Demo XGBoost/LightGBM wrapper
├── scripts/                                (2 files, 29,521 B)
│   ├── train_hybrid_ensemble.py            (12,457 B)      Trains/evaluates offline Hybrid XGB/LGB (12h & 6h)
│   └── generate_paper_figures.py           (17,064 B)      Offline matplotlib generator (fig3 & fig5 synthetic)
├── backend/                                (15 files, 183,855 B)
│   ├── main.py                             (31,593 B)      Production FastAPI server & REST endpoints
│   ├── schemas.py                          (1,749 B)       Pydantic V2 request/response models
│   ├── requirements.txt                    (138 B)         Outdated minimal deps (omits scikit-learn, scipy)
│   ├── verify_server.py                    (1,681 B)       Live HTTP smoke script (port 8000)
│   ├── test_phase_n2.py .. n5.py           (48,889 B)      Stale pre-Phase-O API/XAI/UI tests (schema broken)
│   ├── test_phase_o.py .. test_phase_t.py  (91,497 B)      Phase O–T validation & integration suites
│   └── test_hybrid_ensemble.py             (4,766 B)       Synthetic 138-d unit test + GNN SHA256 check
├── frontend/                               (4 files, 78,991 B)
│   ├── index.html                          (29,223 B)      CDSS UI (6h/12h selector, vital table, Chart.js CDN)
│   ├── style.css                           (10,879 B)      Clinical dashboard styling
│   ├── app.js                              (38,512 B)      Interactive REST client + 42/84-node canvas lattice
│   └── package.json                        (377 B)         Unused Vite/Node scaffold (no node_modules/)
├── models/                                 (13 files, 2,877,502 B)
│   ├── xvitalgnn_final.pt                  (97,029 B)      12h/84-node RGCN checkpoint (Method 2 train)
│   ├── xvitalgnn_6h_final.pt               (97,077 B)      6h/42-node RGCN checkpoint (Method 2 train)
│   ├── xvitalgnn_12h_calibrator.pkl        (1,538 B)       Platt calibrator fitted on Method 1 12h Val
│   ├── xvitalgnn_6h_calibrator.pkl         (1,537 B)       Platt calibrator fitted on Method 1 6h Val
│   ├── hybrid_{xgboost,lightgbm}_{12h,6h}.pkl (2,162,164 B) 4 offline hybrid GBDT estimators
│   └── baselines/                          (5 files, 519,258 B)
│       ├── clinical_logistic_regression.pkl (2,390 B)
│       ├── lstm.pt                         (218,773 B)
│       ├── gru.pt                          (164,997 B)
│       ├── gcn.pt                          (56,341 B)
│       └── single_relation_rgcn.pt         (76,757 B)
├── results/                                (63 files, 4,769,489 B)  Metrics JSONs/CSVs & evaluation/XAI/robustness PNGs
└── figures/                                (5 files, 1,763,312 B)   fig1..fig5 IEEE manuscript visuals
```

### Key Classification Notes
- **Main Application Entry Points:** `backend/main.py` (`uvicorn backend.main:app`), `frontend/index.html`, `src/inference.py` (`run_inference`), `src/inference_6h.py` (`run_inference_6h`).
- **Offline Experiment Scripts:** `src/explainability_validation.py` (Phase R), `src/robustness.py` (Phase S), `scripts/train_hybrid_ensemble.py` (Hybrid), `scripts/generate_paper_figures.py` (Manuscript figures).
- **Duplicate / Unused / Broken Items (Preserved Untouched):**
  - **Duplicated 6h engine:** `ProductionInferenceEngine6H` appears in both `src/inference.py:312-552` (imported by `backend/main.py`) and `src/inference_6h.py` (hardcoded absolute path at L16; imported by `robustness.py` & `explainability_validation.py`).
  - **Unused / Scaffold:** `frontend/package.json` (`node_modules/` absent; Chart.js loaded via CDN), `src/losses.py` & `src/training.py` & `src/evaluation.py` (no caller training runner in workspace), `configs/model_config.yaml` (passive reference), `models/hybrid_*.pkl` (unused by web app).
  - **Temporary junk:** `~$ataset.csv` (`162 B` Excel lock file).
  - **Version control:** `.git/` **not found** (development timeline exists only via file timestamps).
  - **Broken tests:** `backend/test_phase_n2.py`..`test_phase_n5.py` assert deprecated `model.threshold` (`0.36`/`0.30`) removed in Phase O/T.

---

## 3. Backup Details and Verification

| Backup Attribute | Verified Detail |
| :--- | :--- |
| **Backup Absolute Path** | `c:\Users\srikr\OneDrive\Desktop\X-VitalGNN_Backups\X-VitalGNN_backup_20261209_102659` |
| **Timestamp** | `2026-12-09 10:26:59` (created fresh without overwriting any existing backup) |
| **Preserved File Count** | **134 files** across all directories (`src/`, `scripts/`, `backend/`, `frontend/`, `configs/`, `models/`, `results/`, `figures/`, `audit_reports/`, root docs/notebook/requirements) |
| **Verified Backup Size** | **`9,993,810 bytes`** (~9.53 MiB) |
| **Integrity Verification** | **VERIFIED (`100%` pass):** Read-back 1-to-1 file count, byte-size, and `SHA256` hash equality across all `134` files (`VERIFIED_1TO1_SHA256=True`). Note: prior `audit_reports/` docs (`220,347 B`) were also included in the backup so existing workspace docs remained preserved cleanly. |

### Documented Exclusions from Backup

| Excluded Item (Relative Path) | Category | Observed Size | Reason & Original Location |
| :--- | :--- | :---: | :--- |
| `Dataset.csv` | Large Dataset | `54,525,952 B` | Large clinical CSV avoided per backup policy; remains preserved verbatim at `c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv`. |
| `~$ataset.csv` | Temporary File | `162 B` | Microsoft Excel owner lock file. |
| `src/__pycache__/` | Dependency / Python Cache | `239,976 B` | Auto-generated `.pyc` bytecode cache. |
| `backend/__pycache__/` | Dependency / Python Cache | `35,656 B` | Auto-generated `.pyc` bytecode cache. |
| `scripts/__pycache__/` | Dependency / Python Cache | `18,119 B` | Auto-generated `.pyc` bytecode cache. |
| `.venv/`, `venv/`, `node_modules/` | Virtual Env / Node Caches | `0 B` (Absent) | Verified absent from project directory. |

---

## 4. Dataset Inventory

| Property | Verified Finding |
| :--- | :--- |
| **Dataset Name & Origin** | PhysioNet / Computing in Cardiology Challenge 2019 Sepsis Early Prediction Dataset (consolidated ICU subset) |
| **Raw Dataset Absolute Path** | `c:\Users\srikr\OneDrive\Desktop\project\Dataset.csv` (`54,525,952 B`, timestamp `2026-08-19 10:08:42`) |
| **Preprocessed / Split Files on Disk** | **None.** No saved `.pt`/`.npy`/`.parquet` preprocessed datasets or patient-ID split JSON/CSV manifests exist on disk. Splits are generated on-the-fly in memory using `RANDOM_SEED = 42`. |
| **File Count & Format** | `1` consolidated CSV file containing **44 columns**: `['', 'Hour', 'HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2', 'BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium', 'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen', 'Platelets', 'Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS', 'SepsisLabel', 'Patient_ID']`. |
| **Record & Patient Counts** | **`546,123` raw data rows** (`546,124` lines w/ header) -> **`1` corrupt trailing `NaN` `Patient_ID` boundary row** dropped by `src/preprocessing.py:load_and_clean_dataset` -> **`546,122` valid hourly rows** spanning **`14,057` unique `Patient_ID` stays** (**`1,239` septic stays `8.814%`**, **`12,818` non-septic stays `91.186%`**, **`11,850` positive hourly rows `2.170%`**). |
| **Missingness & Feature Usage** | Core RGCN uses **only 7 vitals**: `HR` (`7.71%` missing), `Resp` (`9.79%`), `MAP` (`10.18%`), `O2Sat` (`12.05%`), `SBP` (`15.24%`), `DBP` (`47.87%`), `Temp` (`66.21%`). All 27 lab columns (`85.98%–100.00%` missing, `EtCO2=100%`) are ignored. Hybrid additionally adds `Age`, `Gender`, `Unit1`, `Unit2`, and `ICULOS` (`prediction_hour`). |
| **Imputation & Normalization Stats** | Embedded inside `models/xvitalgnn_final.pt`, `models/xvitalgnn_6h_final.pt`, and fallback constants in `src/inference.py:88-90`: `means = [84.52, 97.30, 37.01, 120.70, 78.63, 59.82, 18.56]`, `stds = [16.84, 2.87, 0.78, 21.37, 14.91, 12.36, 5.31]`, `medians = [83.50, 98.00, 37.00, 118.00, 77.00, 58.00, 18.00]`. |

### Critical Split & Sampling Discrepancies Across Partitions
1. **Method 1 vs. Method 2 Splitting:** `src/preprocessing.py:split_patient_cohort` (**Method 1**) splits all `14,057` patients 70/15/15 (`9,839 / 2,109 / 2,109`) *before* window extraction (yielding `12h`: `24,153` train / `5,135` val / `5,107` test [`107` pos, `2,008` test pts w/ windows]; `6h`: `52,280` train / `11,102` val / `11,095` test [`121` pos, `2,044` pts]). Conversely, `X-VitalGNN.ipynb` (**Method 2**) extracts windows first (dropping early-onset septic admissions where `onset_idx - 6 - W < 0`: `490/1,239 = 39.55%` in 12h, `388/1,239 = 31.32%` in 6h) and then splits (`12h`: `24,069 / 5,142 / 5,184`; `6h`: `52,279 / 11,086 / 11,112`). **Audit finding:** **`68.5%` (`1,375/2,008`)** of Method 1 12h Test patients overlap Method 2's RGCN training split (`3.8%` for 6h).
2. **Horizon Naming & Control Window Stride:** Both models predict strictly **6 hours before onset (`PREDICTION_HORIZON = 6`)**; `12h` vs `6h` indicates lookback width ($W$). Controls use non-overlapping stride-$W$ slices from hour `0`, concentrating negative windows early/modulo-$W$ (`demo_iculos_norm` sampling leak).

---

## 5. Source Code and Notebook Inventory

Every Python module and notebook categorized by role (exact paths relative to `c:\Users\srikr\OneDrive\Desktop\project`):

| Category | Relative File Path | Size (B) | Status | Technical Role & Key Dependencies |
| :--- | :--- | :---: | :--- | :--- |
| **Config** | `src/config.py` | `1,981` | **Active** | Seed (`42`), `VITAL_SIGNS`, `LOOKBACK_HOURS=12`, `PREDICTION_HORIZON=6`, `NUM_NODES=84`, hyperparams. |
| **Config (Passive)** | `configs/model_config.yaml` | `10,945` | **Passive** | Static YAML reference (unloaded at runtime); mirrors Phases O–S benchmark numbers. |
| **Data & Labels** | `src/preprocessing.py` | `3,740` | **Active (Method 1)** | `load_and_clean_dataset` (drops 1 NaN row), `split_patient_cohort` (70/15/15), `fit_training_statistics`. |
| **Features & Windows** | `src/temporal_features.py` | `4,494` | **Active** | `extract_temporal_sample_windows` (1 pos/septic pt, stride-$W$ controls), `ffill/bfill`, median, Z-score, missingness-aware delta. |
| **Graph Topology** | `src/graph_builder.py` | `4,264` | **Active (12h)** | Builds 84-node bi-relational graph (`Rel 0` temporal `154` dir edges, `Rel 1` $K_7$ cliques `504` dir edges) w/ 11-d node vectors. |
| **RGCN Architecture** | `src/model.py` | `3,163` | **Active** | `TemporalDynamicsXVitalGNN`: 2× `RGCNConv(11→64→64, R=2)`, dual mean+max pool (`128-d`), MLP `128→64→1` (`22,849` params). |
| **Losses / Train / Eval** | `src/losses.py`, `src/training.py`, `src/evaluation.py` | `1,129` / `3,188` / `2,331` | **Orphaned Libraries** | `FocalLoss(alpha=0.90, gamma=1.0)`, `train_xvitalgnn`, `evaluate_loader`. **Discrepancy:** `training.py` early-stops on `val_auroc`, whereas saved PNG training curves stopped via Best `val_auprc` (Ep 10/20 & Ep 9/19). **No caller script exists.** |
| **Hybrid Ensemble** | `src/hybrid_ensemble.py` | `13,180` | **Offline Experimental** | Concatenates 128-d GNN embeddings + 10 demo/vital stats (incl. `demo_iculos_norm`) -> `XGBClassifier`/`LGBMClassifier`. |
| **Hybrid Runner** | `scripts/train_hybrid_ensemble.py` | `12,457` | **Offline Experimental** | Generates 4 `models/hybrid_*.pkl` & `results/hybrid_ensemble_results.json`. Requires `xgboost`, `lightgbm`, `joblib` (missing from `requirements.txt`). |
| **Calibration** | `src/calibration.py` | `5,147` | **Active (Loader Only)** | `XVitalGNNCalibrator` loads Phase O Platt `.pkl` artifacts. **Fitting script is missing.** |
| **Bootstrap Stats** | `src/statistical_validation.py` | `5,110` | **Library Only** | `patient_level_bootstrap` (`B=2,000`). **Execution runner script is missing.** |
| **Baselines & Ablations** | `src/baselines.py`, `src/ablations.py` | `6,544` / `4,103` | **Definitions Only** | Defines 49-feat extractor, `LSTMSequenceModel`, `GRUSequenceModel`, `HomogeneousGCN`, `SingleRelationRGCN`, `AblationXVitalGNN`. **Training runner script & 4 ablation checkpoints missing.** |
| **Explainable AI** | `src/explainability.py` | `6,890` | **Active (Edge XAI Broken)** | 20-step Integrated Gradients (`torch.zeros_like` baseline — contradicts paper medians/Gauss-Legendre $M=30$). **Critical bug (L76-109):** `m = torch.sigmoid(edge_mask)` never enters `RGCNConv`, producing uniform `0.0030` undirected edges. |
| **Phase R & S Runners** | `src/explainability_validation.py`, `src/robustness.py` | `31,813` / `33,829` | **Active Validation Scripts** | Phase R generates 13 XAI files; Phase S runs on **Validation** (not Test) using `auc(recall, precision)` inflating AUPRC (`0.1328`/`0.0822`). |
| **Inference Engines** | `src/inference.py`, `src/inference_6h.py` | `26,497` / `18,496` | **Active (Duplicated)** | `src/inference.py` hosts both 12h & duplicate 6h engine; `src/inference_6h.py:16` hardcodes Windows path to `xvitalgnn_6h_final.pt`. |
| **Backend & Tests** | `backend/main.py`, `schemas.py`, `verify_server.py`, 12 tests | `183,855` | **Active Web + Mixed Tests** | FastAPI server operational (`uvicorn backend.main:app`); `test_phase_o..t.py` & `test_hybrid_ensemble.py` current; `test_phase_n2..n5.py` broken (stale `threshold` key). `backend/requirements.txt` omits `scikit-learn` & `scipy`. |
| **Frontend UI** | `frontend/{index.html, style.css, app.js, package.json}` | `78,991` | **Active (`package.json` unused)** | Browser CDSS dashboard + interactive 42/84-node canvas graph lattice; Chart.js loaded via CDN. |
| **Notebook** | `X-VitalGNN.ipynb` | `22,249` | **Unexecuted / Outdated** | 17 cells (`execution_count=None`), illustrates Method 2 split + JSON reads; Cell 6 omits `weights_only=False` in `torch.load` (fails on PyTorch `>= 2.6`). |
| **Manuscript Figures** | `scripts/generate_paper_figures.py` | `17,064` | **Offline Visual Script** | Renders `figures/fig1..5.png` with zero dataset/model loads; `fig3` uses parametric curves + nonexistent baselines, `fig5` uses `np.random.seed(42)`. |

**Training Pipeline Completeness Conclusion:** **INCOMPLETE.** Essential standalone runner scripts for RGCN training (`12h` and `6h` with AUPRC stopping), Phase O Platt calibration fitting, Phase P bootstrap execution, and Phase Q baseline/ablation training are **missing** from the repository.

---

## 6. Model Checkpoint Inventory

All **13 serialized artifacts** in `models/` (`2,877,502 bytes` total) were verified **without executing untrusted pickle opcodes** (byte sizes, exact SHA256 digests, ZIP archive CRC integrity via `zipfile.ZipFile.testzip()` for `.pt` files, and Pickle Protocol 5 magic headers `0x8005` for `.pkl` files). Zero `.pth`, `.ckpt`, `.onnx`, or `.ubj` files exist.

| Filename & Absolute Path | Size (B) | SHA256 Digest & Safe Check | Verified Type & Lookback | Recorded Metrics / Compatibility Notes |
| :--- | :---: | :--- | :--- | :--- |
| `c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_final.pt` | `97,029` | `ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999` (`zip=16 entries, crc_err=None`) | `TemporalDynamicsXVitalGNN` (`12h` lookback / `6h` horizon, `22,849` params) | Method 2 Train (`Best Ep 10`, `1255.93s`). Method 2 Test AUROC `0.7517`, AUPRC `0.0652`. Compatible w/ `src/inference.py` (`weights_only=False`); **fails** in `X-VitalGNN.ipynb` Cell 6 (`weights_only` omitted). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_6h_final.pt` | `97,077` | `23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e` (`zip=16 entries, crc_err=None`) | `TemporalDynamicsXVitalGNN` (`6h` lookback / `6h` horizon, `22,849` params) | Method 2 Train (`Best Ep 9`, `76,666.52s` logged). Method 2 Test AUROC `0.7057`, AUPRC `0.0376`. Compatible w/ `src/inference.py` & `src/inference_6h.py`. |
| `c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_12h_calibrator.pkl` | `1,538` | `ffc4ac32f361fe831087da0938ac4bbfd1d4bfea28a8831e018c6a230e9290ec` (`magic=800595f7`) | `sklearn` Platt `LogisticRegression` (`12h`, thresh `0.02`) | Fitted on Method 1 12h Val (`5,135` windows; `69.1%` overlap w/ M2 Train). Compatible w/ `src/calibration.py` & `backend/main.py`. |
| `c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_6h_calibrator.pkl` | `1,537` | `32987db05a061a253aea73b698223344895ce99d6616581d670638abeb174aaa` (`magic=800595f6`) | `sklearn` Platt `LogisticRegression` (`6h`, thresh `0.01`) | Fitted on Method 1 6h Val (`11,102` windows). Compatible w/ `src/calibration.py` & `backend/main.py`. |
| `c:\Users\srikr\OneDrive\Desktop\project\models\baselines\clinical_logistic_regression.pkl` | `2,390` | `e8b7282ed1f07f8651be2c417f52b7136a7a76e5c59f9f60b59eb7a5b6cb3f9d` (`magic=8005954b`) | `StandardScaler` + `LogisticRegression` (49-feat, `12h`) | Phase Q Method 1 Test AUROC `0.6929`, AUPRC `0.0459` (`baseline_comparison.csv`). Verified by `test_phase_q.py`. |
| `c:\Users\srikr\OneDrive\Desktop\project\models\baselines\lstm.pt` | `218,773` | `94d3be31ab0883f90034d39399a46e0b264994fc0538a93a7d17642023685eba` (`zip=16 entries, crc_err=None`) | `LSTMSequenceModel` (`12h`, thresh `0.31`) | Phase Q Test AUROC `0.7230`, AUPRC `0.0692` (`src/baselines.py`). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\baselines\gru.pt` | `164,997` | `019bb2fce72330a44faf84bcabf4e7b4efb6827bf85c5bf118b4e35a7106542b` (`zip=16 entries, crc_err=None`) | `GRUSequenceModel` (`12h`, thresh `0.31`) | Phase Q Test AUROC `0.7400`, AUPRC `0.0716` (`src/baselines.py`). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\baselines\gcn.pt` | `56,341` | `a060503e8f688720448150e77bcbb66a308af8325dae58cd2063f21df3d60f3f` (`zip=14 entries, crc_err=None`) | `HomogeneousGCN` (`12h`, thresh `0.35`) | Phase Q Test AUROC `0.6999`, AUPRC `0.0574` (`src/baselines.py`). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\baselines\single_relation_rgcn.pt` | `76,757` | `f41e43a94de0e6954c992a469548b42eb629cce43937bc7ca767a00abfc574d2` (`zip=16 entries, crc_err=None`) | `SingleRelationRGCN` (`12h`, thresh `0.36`) | Shared by Baseline #5 & Ablation #4 (`AUROC 0.7244`, `AUPRC 0.0683`). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\hybrid_xgboost_12h.pkl` | `478,935` | `175c98420c55bd3ffe4a9bdfea1377bbcb01c949939ee412673963176999bcc3` (`magic=800595c4`) | `HybridEnsembleClassifier` (`XGBoost`, `12h`) | Offline only (`train_hybrid_ensemble.py`); Test AUROC `0.9705` (**driven by `demo_iculos_norm` leak**). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\hybrid_lightgbm_12h.pkl` | `589,481` | `3cdde59dd13b668b6bf7d436f8338e4b415515a1ed28d1bc1715d4b5beb75ace` (`magic=8005954c`) | `HybridEnsembleClassifier` (`LightGBM`, `12h`) | Offline only; Test AUROC `0.9597` (**driven by `demo_iculos_norm` leak**). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\hybrid_xgboost_6h.pkl` | `466,763` | `d975afce1408269f3cca85ffb20adf524a21c464b10eaed34adcebfe35081ef3` (`magic=800595c4`) | `HybridEnsembleClassifier` (`XGBoost`, `6h`) | Offline only; Test AUROC `0.8935` (**driven by `demo_iculos_norm` leak**). |
| `c:\Users\srikr\OneDrive\Desktop\project\models\hybrid_lightgbm_6h.pkl` | `626,985` | `86c32497d695493cae3ac6f6c4f392a49f321a366454e0dd4c3b90fc4997c5c7` (`magic=8005954c`) | `HybridEnsembleClassifier` (`LightGBM`, `6h`) | Offline only; Test AUROC `0.8867` (**driven by `demo_iculos_norm` leak**). |

---

## 7. Experimental Results Inventory

### Inventory of Result Artifacts (`results/` — 63 files, `figures/` — 5 files)
- **Raw & Calibrated RGCN (`results/`):** `final_metrics.json`, `6h_final_metrics.json`, `{training_curves, confusion_matrix, pr_curve, roc_curve}.png` (and `6h_*`), `calibration_comparison.json`, `{12h,6h}_calibration_{metrics.json, curve.png}`. Note: **`results/training_curves.png` & `6h_training_curves.png` are the sole surviving training progression logs** (no `.log`/stdout/TensorBoard files exist).
- **Statistical & Comparative Evaluation (`results/`):** `{12h,6h}_bootstrap_{results.json, metrics.png}`, `bootstrap_{comparison.json, model_comparison.png}`, `baseline_comparison.{csv, json}`, `baseline_{auroc, auprc, f1}_comparison.png`, `ablation_comparison.{csv, json, png}`.
- **Explainability & Robustness (`results/`):** 13 Phase R files (`{12h,6h}_temporal_attribution.*`, `{12h,6h}_vital_time_heatmap.*`, `feature_attribution_{12h,6h}.json`, `explainability_{summary.json, positive.png, negative.png}`, `global_attribution_heatmap.png`, `missingness_attribution.json`, `explanation_stability.json`, `explanation_validation_summary.json`) + 12 Phase S files (`available_subgroup_variables.json`, `missingness_robustness_{12h,6h}.*`, `subgroup_robustness.json`, `{age,sex,icu}_robustness.png`, `input_perturbation_robustness.*`, `robustness_summary.json`) + `hybrid_ensemble_results.json`.
- **Manuscript Figures (`figures/`):** `fig1_system_architecture.png` (layout clipped right edge), `fig2_graph_topology.png` (mislabels window `T-5h..T-0h`), `fig3_roc_prc_curves.png` (**synthetic** curves), `fig4_confusion_matrices.png` (plots authentic Hybrid 12h XGB CM counts), `fig5_xai_attribution_heatmap.png` (**synthetic** `seed=42` data).

### Consolidated Verified Metrics vs. Disputed Claims

| Experiment / Artifact | Split & Cohort | Thresh | Acc | Prec | Rec (Sens) | Spec | F1 | AUROC | AUPRC | Brier | Evidentiary Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **12h RGCN Raw** (`final_metrics.json`) | M2 Test (`5,184`, `113` pos) | `0.36` | `0.6028` | `0.0419` | `0.7876` | `0.5987` | `0.0796` | **`0.7517`** | **`0.0652`** | — | **Recorded & Cleanest Standalone** |
| **6h RGCN Raw** (`6h_final_metrics.json`) | M2 Test (`11,112`, `128` pos) | `0.30` | `0.5957` | `0.0198` | `0.7031` | `0.5944` | `0.0385` | **`0.7057`** | **`0.0376`** | — | **Recorded & Cleanest 6h Standalone** |
| **12h RGCN Platt** (`12h_bootstrap_results.json`) | M1 Test (`5,107`, `68.5%` M2 overlap) | `0.02` | `0.6287` | `0.0425` | `0.7757` | `0.6256` | `0.0805` | `0.7629` | `0.0729` | `0.0200` | **Recorded (`68.5%` M2 overlap; CI verified `0.7159–0.8076`)** |
| **6h RGCN Platt** (`6h_bootstrap_results.json`) | M1 Test (`11,095`, `3.8%` M2 overlap) | `0.01` | `0.6352` | `0.0205` | `0.6942` | `0.6346` | `0.0399` | `0.7235` | `0.0320` | `0.0107` | **Recorded (`3.8%` M2 overlap; CI verified `0.6767–0.7684`)** |
| **12h Val Calibration** (`calibration_comparison.json`) | M1 **Val** (`5,135`, `69.1%` overlap) | `0.02` | `0.6290` | `0.0476` | `0.7833` | `0.6253` | `0.0898` | — | — | `0.0216` | **Recorded Val Only** (Raw Brier `0.1224`, ECE `0.3118 -> 0.0043`) |
| **6h Val Calibration** (`calibration_comparison.json`) | M1 **Val** (`11,102`, `4.7%` overlap) | `0.01` | `0.6493` | `0.0276` | `0.8271` | `0.6471` | `0.0535` | — | — | `0.0115` | **Recorded Val Only** (Raw Brier `0.0890`, ECE `0.2755 -> 0.0003`) |
| **Phase Q: Clinical LogReg** (`baseline_comparison.csv`) | M1 Test (`5,107`) | `0.40` | `0.5101` | `0.0317` | `0.7570` | `0.5048` | `0.0608` | `0.6929` | `0.0459` | `0.2070` | **Recorded (`manuscript.md` claims `0.7120`/89.20% instead)** |
| **Phase Q: LSTM** (`baseline_comparison.csv`) | M1 Test (`5,107`) | `0.31` | `0.6785` | `0.0385` | `0.5981` | `0.6802` | `0.0723` | `0.7230` | `0.0692` | `0.0925` | **Recorded** |
| **Phase Q: GRU** (`baseline_comparison.csv`) | M1 Test (`5,107`) | `0.31` | `0.6816` | `0.0416` | `0.6449` | `0.6824` | `0.0782` | `0.7400` | `0.0716` | `0.0895` | **Recorded (Strongest Baseline)** |
| **Phase Q: Homogeneous GCN** (`baseline_comparison.csv`) | M1 Test (`5,107`) | `0.35` | `0.5586` | `0.0339` | `0.7290` | `0.5550` | `0.0647` | `0.6999` | `0.0574` | `0.1206` | **Recorded** |
| **Phase Q: 1-Rel RGCN** (`baseline_comparison.csv`) | M1 Test (`5,107`) | `0.36` | `0.6145` | `0.0387` | `0.7290` | `0.6120` | `0.0734` | `0.7244` | `0.0683` | `0.1250` | **Recorded (Shared w/ Ablation #4)** |
| **Phase Q Ablations** (`ablation_comparison.csv`) | M1 Test (`5,107`) | `0.35–0.39` | `0.61–0.68` | `0.035–0.043` | `0.57–0.78` | `0.61–0.68` | `0.065–0.081` | `0.6727–0.7628` | `0.0376–0.0734` | `0.117–0.133` | **Recorded CSV Only (`4/6` checkpoints missing)** |
| **Hybrid 12h XGB (`High-Acc`/`Bal`/`Sens`)** (`hybrid_ensemble_results.json`) | M1 Test (`5,107`) | `0.80`/`0.55`/`0.38` | `0.9855`/`0.9818`/`0.9734` | `0.677`/`0.549`/`0.428` | `0.589`/`0.738`/`0.804` | `0.994`/`0.987`/`0.977` | `0.630`/`0.629`/`0.558` | `0.9705` | `0.6293` | `0.0193` | **Recorded but Scientifically Invalidated (`demo_iculos_norm` leak)** |
| **Hybrid 12h LGB (`High-Acc`/`Sens`)** (`hybrid_ensemble_results.json`) | M1 Test (`5,107`) | `0.82` / `0.37` | `0.9849` / `0.9695` | `0.650` / `0.389` | `0.6075` / `0.8037` | `0.993` / `0.973` | `0.628` / `0.524` | `0.9597` | `0.5960` | `0.0212` | **Recorded but Scientifically Invalidated (`demo_iculos_norm` leak)** |
| **Hybrid 6h XGB & LGB** (`hybrid_ensemble_results.json`) | M1 Test (`11,095`) | `0.86`/`0.28`, `0.83`/`0.20` | `0.989`/`0.885`, `0.989`/`0.826` | `0.48–0.50` / `0.07–0.05` | `0.42–0.49` / `0.74–0.77` | `0.995` / `0.89–0.83` | `0.45–0.49` / `0.12–0.09` | `0.8935` / `0.8867` | `0.3158` / `0.3416` | `0.0368` | **Recorded but Scientifically Invalidated (`demo_iculos_norm` leak)** |
| **Legacy `baseline_6h` & `previous_12h`** (`final_metrics.json`) | Inferred M2 Test | — | `0.6211` / `0.6534` | `0.0220` / `0.0451` | `0.7344` / `0.6949` | `0.6198` / `0.6525` | `0.0427` / `0.0847` | `0.7170` / `0.7454` | `0.0365` / `0.0768` | — | **Unverified (Checkpoints & Scripts Absent)** |
| **Paper `Random Forest`, `Standalone XGB`, `Demo-Only`** (`manuscript.md`) | Claimed Test | — | `91.4%` / `94.1%` / `91.2%` | — | `52.3%` / `61.2%` / — | `92.1%` / `94.7%` / — | — | `0.748` / `0.795` / `0.721` | `0.061` / `0.082` / `0.054` | — | **Unverified / Fabricated (Absent from Repo)** |

*(Additional discrepancies documented in prior audit reports: `README.md` / `model_config.yaml` state Lift CIs `[2.45, 5.34]` / `[2.09, 4.83]` vs JSON `[2.5823, 5.3110]` / `[2.2336, 4.8488]`, and include `paired_bootstrap_differences_95ci` absent from JSON; Phase S `robustness.py` computes Validation AUPRC via trapezoidal `auc()` (`0.1328`/`0.0822`) instead of `average_precision_score`.)*

---

## 8. Missing Research Components

1. **Initial GNN Training Scripts (`12h` & `6h`)** matching the AUPRC-based early-stopping behavior seen in `results/training_curves.png` & `6h_training_curves.png` (epochs 10/20 & 9/19).
2. **Phase O, P, Q Runner Scripts** for fitting Platt calibrators, executing `2,000`-bootstrap validation, training baselines/ablations, and computing paired bootstrap difference CIs.
3. **Four Phase Q Ablation Checkpoints** (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`).
4. **Raw Text Training Logs** (STDOUT logs / TensorBoard event files; only PNG curves survive).
5. **Authentic Manuscript Baselines & Non-Synthetic Figures** (`Random Forest`, `Standalone XGBoost`, and non-synthetic replacements for `fig3`, `fig5`, and fixed `fig1`/`fig2`).
6. **Git Repository Metadata** (`.git/` absent).
7. **Complete Dependency Pinning** (`xgboost`, `lightgbm`, `joblib` missing from `requirements.txt`; `scikit-learn`, `scipy` missing from `backend/requirements.txt`).

---

## 9. Reproducibility Blockers

1. **Cross-Method Cohort Contamination (Critical):** Core RGCN models (`xvitalgnn_*.pt`) were trained under Method 2 (split-after-windowing), whereas Phases O–S & Hybrid evaluate on Method 1 (`split_patient_cohort`), causing **`68.5%` Test / `69.1%` Val** patient overlap in `12h`.
2. **`demo_iculos_norm` Control Sampling Artifact (Critical):** Non-overlapping stride slicing from hour 0 makes stay duration (`ICULOS`) a proxy for sepsis onset, invalidating the Hybrid Ensemble (`0.9705` AUROC -> `0.7654` when `ICULOS` is removed).
3. **Training Code Mismatch (High):** `src/training.py` stops on `val_auroc`, incompatible with the `val_auprc` curves of saved checkpoints; training runners are absent.
4. **Broken Edge Explainability (Critical):** `src/explainability.py:76-109` never passes learned edge masks `m` into `RGCNConv`, returning flat `0.0030` undirected weights on every graph.
5. **Runtime Portability & PyTorch >= 2.6 Compatibility (Medium):** `src/inference_6h.py:16` hardcodes an absolute Windows path; `X-VitalGNN.ipynb:232` omits `weights_only=False` in `torch.load(...)`; legacy tests `backend/test_phase_n2..n5.py` assert obsolete pre-Phase-O schemas; Phase S `src/robustness.py` runs on Validation with `auc()`.
6. **Early-ICU Sepsis Selection Bias (High):** Window filtering excludes `39.55%` (`12h`) / `31.32%` (`6h`) of septic admissions with onset `<17h` / `<11h`.

---

## 10. Recommended Next Steps (Pre-Journal Roadmap)

1. **Initialize Clean Git Tracking & Environment Lockfile:** Initialize Git on the backed-up baseline and synchronize `requirements.txt` (`xgboost`, `lightgbm`, `joblib`, `scikit-learn`, `scipy`) before any code changes.
2. **Enforce Single Clean Method 1 Pipeline (`split_patient_cohort`):** Write deterministic training/calibration/bootstrap/baseline/ablation runners strictly on Method 1 partitions (`9,839 / 2,109 / 2,109`), eliminating the `68.5%` M2 overlap and saving all 6 ablation checkpoints.
3. **Eliminate Temporal Sampling & Imputation Leakage:** Replace stride-0 control slicing with time-matched control sampling or dense hourly rolling evaluation, enforce strictly causal `ffill()` -> training median imputation (`src/temporal_features.py:89`), and accommodate `<17h` onset stays.
4. **Repair Edge XAI & Robustness Evaluation:** Pass learned edge weights into weighted RGCN propagation (`src/explainability.py`), replace `auc()` with `average_precision_score` on held-out Test (`src/robustness.py`), and deprecate/fix `src/inference_6h.py` & `test_phase_n2..n5.py`.
5. **Re-run Verified Benchmarks & Replace Synthetic Figures:** Implement genuine ML baselines (`Random Forest`, `Standalone XGBoost`) on identical splits/sampling, clarify `12h` vs `6h` **lookback** terminology (6h advance horizon), and regenerate `fig1..fig5.png` solely from saved held-out Test predictions.

