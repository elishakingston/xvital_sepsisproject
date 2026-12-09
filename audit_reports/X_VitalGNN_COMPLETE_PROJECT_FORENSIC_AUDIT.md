# X-VitalGNN Complete Project Forensic Audit & Technical Reconstruction

**Audit Date:** 2026-11-11  
**Workspace Audited:** `c:\Users\srikr\OneDrive\Desktop\project`  
**Audit Deliverable:** Master Forensic Audit Report (`audit_reports/X_VitalGNN_COMPLETE_PROJECT_FORENSIC_AUDIT.md`)  
**Companion Registers:** [`EXPERIMENT_RESULTS_MASTER.csv`](EXPERIMENT_RESULTS_MASTER.csv) | [`PROJECT_FILE_INVENTORY.md`](PROJECT_FILE_INVENTORY.md) | [`OUTPUT_ARTIFACT_REGISTER.md`](OUTPUT_ARTIFACT_REGISTER.md) | [`MODEL_ARCHITECTURE_AND_PIPELINE.md`](MODEL_ARCHITECTURE_AND_PIPELINE.md) | [`IMPLEMENTATION_STATUS_AND_GAPS.md`](IMPLEMENTATION_STATUS_AND_GAPS.md) | [`RESEARCH_CLAIMS_VERIFICATION.md`](RESEARCH_CLAIMS_VERIFICATION.md) | [`REPRODUCIBILITY_GUIDE.md`](REPRODUCIBILITY_GUIDE.md)

---

## 1. Executive Summary

This forensic audit reconstructs the true codebase, mathematical formulation, training artifacts, experimental validity, web deployment, and manuscript consistency of the **X-VitalGNN** project in `c:\Users\srikr\OneDrive\Desktop\project`. All conclusions rely exclusively on direct inspection of all **128 project files (`64,492,391 bytes`)**, serialized PyTorch/pickle estimators (`13` files in `models/`), experimental outputs (`63` files in `results/`, `5` files in `figures/`), and empirical verification checks against `Dataset.csv`.

1. **True System Identity:** The repository implements **Temporal-Dynamics X-VitalGNN**, a 2-layer Relational Graph Convolutional Network (`RGCNConv`, `22,849` parameters) modeling bi-relational (temporal + cross-vital) physiology graphs, paired with Platt probability scaling, 20-step Integrated Gradients XAI, a FastAPI REST backend, and an HTML5/JS clinical dashboard. **Zero Generative Adversarial Network (`XVitalGAN` / `X-VitalGAN`) code exists.** An experimental offline `HybridEnsembleClassifier` (`XGBoost`/`LightGBM`, `138` features) was added on `2026-08-24` and remains disconnected from the web server and UI.
2. **Prediction Horizon Reality:** Both the "12h" (`84` nodes) and "6h" (`42` nodes) RGCN models predict sepsis **strictly 6 hours prior to onset (`PREDICTION_HORIZON = 6`)**. The labels `12h` and `6h` denote historical lookback window duration ($W \in \{12, 6\}$), **not** two distinct advance prediction horizons.
3. **Standalone Benchmark Performance:** On un-leaked Method 2 held-out Test splits (`final_metrics.json`, `6h_final_metrics.json`), standalone RGCN achieves **`0.7517` AUROC / `0.0652` AUPRC** (`12h` lookback, `N=5,184`, `113` positives) and **`0.7057` AUROC / `0.0376` AUPRC** (`6h` lookback, `N=11,112`, `128` positives). On the non-overlapping subset (`n=1,593`) of Method 1 12h Test, raw AUROC is **`0.7544`**.
4. **Fatal Scientific Validity Flaw in Hybrid Ensemble (`98.55%` Acc / `0.9705` AUROC):** Control windows (`0`) are sampled using non-overlapping stride-$W$ slices starting from `ICULOS = 0` (mean `25.95h`, **`63.58% % 12 == 0`**), whereas positive windows (`1`) lock onto late `first_onset_idx` (`72.88h` mean, only `9.35% % 12 == 0`). Including `demo_iculos_norm` (`ICULOS / 100`) creates an extreme sampling leak: **1-feature `demo_iculos_norm` XGBoost alone achieves `0.9433` AUROC / `0.6381` AUPRC**, while **removing `demo_iculos_norm` collapses the 138-d Hybrid model back to `0.7654` AUROC / `0.0713` AUPRC** (`0.8935 -> 0.7245` for `6h`).
5. **Cross-Method Leakage Across Phases O–S & Hybrid:** Core RGCN checkpoints (`xvitalgnn_*.pt`) were trained using **Method 2** (extract windows first, split second), while Phases O, P, Q, R, S, and Hybrid evaluated them using **Method 1** (`split_patient_cohort`). Exactly **`68.5%` (`1,375/2,008`)** of Method 1 12h Test patients and **`69.1%` (`1,392/2,015`)** of Method 1 12h Validation patients were inside Method 2's RGCN training split.
6. **Broken Edge XAI & Manuscript Deficiencies:** Edge mask weights `m = torch.sigmoid(edge_mask)` in `src/explainability.py:76-109` never enter `RGCNConv` computations, forcing identical uniform outputs (`0.001520` directed / `0.0030` undirected) across every patient. Separately, `conference_paper_manuscript.md` cites nonexistent baselines (`Random Forest`, `Standalone XGBoost`), contradicts `baseline_comparison.csv`, misstates IG reference/quadrature settings, and includes parametric/random **synthetic** figures (`fig3`, `fig5` in `figures/`).

---

## 2. Verified Project Identity

| Attribute | Verified Finding from Repository Evidence |
| :--- | :--- |
| **Canonical Code Project Name** | **Temporal-Dynamics X-VitalGNN** (`src/model.py`, `src/config.py`, `README.md`, `X-VitalGNN.ipynb`) |
| **Is `XVitalGAN` / `X-VitalGAN` Implemented?** | **No — Not Found.** Zero generator, discriminator, adversarial loss, or synthetic data generation layers exist anywhere in the repository. Any mention of `XVitalGAN` refers to an external/mistaken naming variant, not implemented code. |
| **Extended Experimental Naming** | **Hybrid X-VitalGNN + XGBoost / LightGBM** (`src/hybrid_ensemble.py`, `scripts/train_hybrid_ensemble.py`, `conference_paper_manuscript.md`) — late offline extension (Aug 24) absent from runtime serving. |
| **Domain & Clinical Task** | Clinical AI / Critical Care Telemetry — Binary early warning of **ICU sepsis onset** 6 hours prior to clinical onset (`SepsisLabel == 1` transition), conditioned solely on `6` or `12` hourly snapshots of 7 routine vital signs (`[HR, O2Sat, Temp, SBP, MAP, DBP, Resp]`). |
| **Intended End Users** | ICU clinicians and rapid-response triage teams via browser-based Clinical Decision-Support System (CDSS) (`frontend/index.html`) or REST API telemetry ingestion (`backend/main.py`). |
| **Disclaimer Scope** | Research prototype; explicitly excludes sepsis confirmation/diagnosis (`README.md`, `src/inference.py:227` — attribution denotes sensitivity, not physiological causality). |

---

## 3. Research Problem and Objectives

- **Clinical Problem Statement:** Early sepsis detection in intensive care relies on irregularly sampled, noisy bedside telemetry (`7.7%`–`66.2%` missingness across vitals in `Dataset.csv`, `86%`–`100%` missingness across 27 laboratory measurements), creating severe false-alarm fatigue or delayed recognition under extreme class imbalance (`~1.2%`–`2.2%` positive prediction windows).
- **Proposed Research Objectives vs. Actual Realization:**
  1. *Formulate a vitals-only spatio-temporal multi-relational graph (`RGCNConv`) explicitly encoding measurement missingness masks and missingness-aware temporal velocity deltas* — **Implemented (`src/temporal_features.py`, `src/graph_builder.py`, `src/model.py`).**
  2. *Compare `6h` and `12h` temporal contexts paired with Focal Loss optimization* — **Partially realized:** Both models target strictly `T_onset - 6h` (`PREDICTION_HORIZON = 6`), comparing `6h` vs `12h` **lookback history** rather than dual prediction advance horizons.
  3. *Provide Platt calibration, patient-level cluster bootstrap validation (`B=2,000`), baseline/ablation benchmarks, explainable node/edge attributions, and deployed web CDSS* — **Mostly realized for standalone RGCN**, undermined by Method 1 <-> Method 2 cross-split leakage (`68.5%` overlap), missing ablation checkpoints (`4/6`), broken Edge Mask XAI, and Validation-cohort/trapezoidal `auc()` bugs in robustness evaluation.
  4. *Boost GNN embeddings via hybrid demographic + tabular GBDT fusion (`98.55%` accuracy)* — **Empirically invalidated** by `demo_iculos_norm` window-sampling shortcut leakage.

---

## 4. Complete Project Directory Inventory

Full per-file table (path, size, line count, timestamp, dependency graph, lifecycle tag) is documented in [`PROJECT_FILE_INVENTORY.md`](PROJECT_FILE_INVENTORY.md). Directory-level aggregation prior to generating `audit_reports/`:

| Directory | File Count | Observed Bytes | Primary Technical Role | Essential Production Footprint |
| :--- | :---: | :---: | :--- | :--- |
| Root (`.`) | 6 | 54,601,717 | `Dataset.csv`, docs (`README.md`, `conference_paper_manuscript.md`), `X-VitalGNN.ipynb`, `requirements.txt`, `~$ataset.csv` lock | Offline `Dataset.csv` |
| `configs/` | 1 | 10,945 | Passive `model_config.yaml` spec & Phases O–S benchmark summary | Passive reference only (`src/config.py` is Python truth) |
| `src/` | 19 | 177,059 | Core Python modules (config, preprocessing, graphs, RGCN, losses, XAI, calibration, validation, robustness, inference, hybrid) | `config`, `model`, `temporal_features`, `graph_builder`, `explainability`, `calibration`, `inference`, `inference_6h` |
| `scripts/` | 2 | 29,521 | `train_hybrid_ensemble.py` & `generate_paper_figures.py` | Offline research scripts only |
| `backend/` | 15 | 183,855 | FastAPI app (`main.py`), Pydantic (`schemas.py`), live HTTP check (`verify_server.py`), Phases N2–T & hybrid test files | `main.py`, `schemas.py` |
| `frontend/` | 4 | 78,991 | Clinical UI (`index.html`, `style.css`, `app.js`) + unused `package.json` | `index.html`, `style.css`, `app.js` |
| `models/` (+`baselines/`) | 13 | 2,877,502 | 2 core `.pt` RGCN weights, 2 `.pkl` Platt calibrators, 5 Phase Q baselines, 4 offline Hybrid `.pkl` estimators | 4 runtime files (`xvitalgnn*.pt`, `*_calibrator.pkl`) |
| `results/` | 63 | 4,769,489 | Metric JSON/CSV tables and training/evaluation/XAI/robustness PNG figures | `final_metrics.json`, `6h_final_metrics.json` (served by `/api/model-info`) |
| `figures/` | 5 | 1,763,312 | 5 paper manuscript figures (`fig1`–`fig5`) from `generate_paper_figures.py` | None at runtime (`fig3`, `fig5` synthetic) |
| **Total** | **128** | **64,492,391** | Complete repository (`~61.50 MiB`; `~84.5%` in `Dataset.csv`) | Runtime serving needs `src/`, `backend/`, `frontend/`, `4` models, `2` result JSONs |

### True Project Entry Points & System Architecture

1. **Production Web Server & UI:** `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
2. **Programmatic Inference Engines:** `src.inference.run_inference` (12h) & `src.inference_6h.run_inference_6h` / `src.inference.ProductionInferenceEngine6H` (6h)
3. **Standalone Validation & Offline Scripts:** `src/explainability_validation.py` (Phase R), `src/robustness.py` (Phase S), `scripts/train_hybrid_ensemble.py`, `scripts/generate_paper_figures.py`
4. **Missing Entry Points:** Initial 12h & 6h RGCN training runners (`src/training.py` is library-only and stops on `val_auroc`, whereas saved PNGs stopped on `val_auprc`), Phase O calibration fitter, Phase P bootstrap caller, Phase Q trainer, paired-bootstrap diff script.

```mermaid
flowchart LR
    RAW["Dataset.csv (546,123 rows, 14,057 pts)"] --> PRE["src/preprocessing.py & temporal_features.py"]
    PRE --> GB["src/graph_builder.py (84/42-Node Bi-Relational Graphs)"]
    GB --> GNN["TemporalDynamicsXVitalGNN (models/xvitalgnn_final.pt & 6h_final.pt)"]
    GNN --> LOGIT["Raw Logit & 128-d Graph Embedding"]
    LOGIT --> CAL["XVitalGNNCalibrator (models/*_calibrator.pkl)"]
    LOGIT --> HYB["Offline HybridEnsembleClassifier (models/hybrid_*.pkl)"]
    CAL --> API["FastAPI backend/main.py (/api/predict, /api/upload-csv)"]
    GNN --> XAI["src/explainability.py (20-step IG + Broken Edge Mask)"]
    XAI --> API
    API --> UI["Frontend CDSS (frontend/index.html & app.js)"]
```

---

## 5. Technology Stack

| Layer | Technologies Observed | Environment Versions Verified | Configuration / Audit Findings |
| :--- | :--- | :--- | :--- |
| **Core Runtime** | Python (`Windows`, CPU execution verified) | `Python 3.14.6` | No CUDA GPU observed during audit; `DEVICE` falls back to CPU (`src/config.py`). |
| **Deep Learning & Graphs** | PyTorch, PyTorch Geometric (`RGCNConv`, `GCNConv`, `global_mean_pool`, `global_max_pool`) | `torch 2.13.0`, `torch-geometric 2.8.0.post1` | `X-VitalGNN.ipynb:232` omits `weights_only=False` (breaks on PyTorch `>=2.6`); `src/inference*.py` fixes this. |
| **Tabular ML & Calibration** | `scikit-learn`, `xgboost`, `lightgbm`, `joblib`, `scipy` | `scikit-learn 1.9.0`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `joblib 1.5.3` | `requirements.txt` omits `xgboost`, `lightgbm`, `joblib`; `backend/requirements.txt` omits `scikit-learn` (required by `calibration.py`) & `scipy`. |
| **Data & Visualization** | `pandas`, `numpy`, `matplotlib`, `seaborn`, `networkx`, `pyyaml` | `pandas 3.0.5`, `numpy 2.5.2` | `configs/model_config.yaml` is passive reference only (`pyyaml` not loaded by app runtime). |
| **Web API & Frontend** | `FastAPI`, `Uvicorn`, `Pydantic v2`, Vanilla HTML5/CSS3/ES6 + Canvas + Chart.js CDN | `fastapi 0.141.1` | `frontend/package.json` is an unused Vite scaffold (`node_modules/` absent). |

---

## 6. Dataset and Clinical Feature Analysis

**Dataset Identity:** PhysioNet / Computing in Cardiology Challenge 2019 ICU Sepsis Subset (`Dataset.csv`, `54,525,952 bytes`).

### Raw Cohort Statistics (Empirically Verified via Audit Probe)
- **Raw Dimensions:** `546,123` data rows (`546,124` lines incl. header) across `44` columns.
- **Data Boundary Artifact:** `load_and_clean_dataset` (`src/preprocessing.py`) drops **1 corrupt trailing NaN boundary row**, yielding **`546,122` valid hourly rows** and **`14,057` unique `Patient_ID` stays**.
- **Sepsis Prevalence:**
  - Patient-level: **`1,239` sepsis-positive stays (`8.814%`)**, **`12,818` non-septic control stays (`91.186%`)**.
  - Row-level: **`11,850` positive hourly rows (`2.170%`)** vs `534,272` zero rows.
- **Stay Duration (`ICULOS`):** Min `8h`, Max `336h`, Median `39.0h`, Mean `38.85h`, with **`0` non-unit `ICULOS` increments** (strict contiguous hourly observations per stay).
- **Subgroup Distributions:**
  - **Sex (`Gender`):** `8,160` Male (`1.0`, `58.05%`), `5,897` Female (`0.0`, `41.95%`).
  - **Age:** Mean `62.60`, Std `16.27`, Median `64.68`, Range `[18.11 .. 89.00]`.
  - **ICU Units (`Unit1`/`Unit2`/`Hosp B`):** `MICU (Unit1=1)`: `3,640` pts (`10.60%` septic); `SICU (Unit2=1)`: `3,748` pts (`3.82%` septic); `Hospital B (Unit1/2 NaN)`: `6,669` pts (`10.65%` septic).

### Feature Utilization & Missingness Profile

Only **7 vital sign columns** enter the core RGCN pipeline (plus 4 static/stay columns `[Age, Gender, Unit1, Unit2]` + `ICULOS` in the offline Hybrid ensemble; 27 laboratory columns and 5 other raw columns are dropped by RGCN):

| Vital / Column Group | Role in Core RGCN | Role in Offline Hybrid | Observed Row-Level Missingness | Audit Remarks |
| :--- | :--- | :--- | :---: | :--- |
| **`HR` (Heart Rate)** | Node `v=0` value, mask, delta | Plus `stat_hr_max` | `7.71%` | Lowest missingness |
| **`O2Sat` (Pulse Ox)** | Node `v=1` value, mask, delta | Plus `stat_o2_min` | `12.05%` | Moderate missingness |
| **`Temp` (Temperature)** | Node `v=2` value, mask, delta | Plus `stat_temp_max` | **`66.21%`** | Highest missingness among 7 vitals |
| **`SBP` (Systolic BP)** | Node `v=3` value, mask, delta | Unused extra stat | `15.24%` | Bedside arterial/cuff |
| **`MAP` (Mean Art. Press.)** | Node `v=4` value, mask, delta | Plus `stat_map_min` | `10.18%` | Key shock indicator |
| **`DBP` (Diastolic BP)** | Node `v=5` value, mask, delta | Unused extra stat | **`47.87%`** | High missingness (`~48%`) |
| **`Resp` (Respiration)** | Node `v=6` value, mask, delta | Plus `stat_resp_max` | `9.79%` | Low missingness |
| **27 Unused Lab Columns** | Dropped | Dropped | `85.98%` – **`100.00%`** (`EtCO2`) | Justifies vitals-only design |

---

## 7. Data Preprocessing and Feature Engineering

Every transformation from `Dataset.csv` to PyG graph tensors executes inside `src/preprocessing.py` and `src/temporal_features.py`:

```mermaid
flowchart TD
    CSV["Dataset.csv (44 cols -> Select 7 Vitals: HR, O2Sat, Temp, SBP, MAP, DBP, Resp)"] --> CLEAN["load_and_clean_dataset (Drop 1 trailing NaN row -> 546,122 rows)"]
    CLEAN --> WIN["extract_temporal_sample_windows (Horizon = T_onset - 6h; W in 12 or 6)"]
    WIN --> POS["Septic Patients: 1 window per patient ([onset-6-W : onset-6])"]
    WIN --> NEG["Control Patients: Non-overlapping stride-W windows from index 0"]
    POS --> IMP["preprocess_window: Mask M, then ffill().bfill(), then train median fallback"]
    NEG --> IMP
    IMP --> Z["Z-Score Normalize: (X_imp - train_mean) / train_std"]
    Z --> DELTA["Missingness-Aware Delta: z[t] - z[t-1] iff M[t]=1 and M[t-1]=1"]
    DELTA --> NODE["Assemble 11-d Node Tensor: [val, mask, t/(W-1), delta, one_hot(7)]"]
    NODE --> TOPO["Attach Bi-Relational Static Topology (Rel 0 Temporal, Rel 1 Cross-Vital)"]
```

1. **Window Extraction Rules (`extract_temporal_sample_windows`, `src/temporal_features.py`):**
   - **Positive Cases (`SepsisLabel == 1` anywhere):** Selects at most **1 window per patient**, anchored `[first_onset_idx - 6 - W : first_onset_idx - 6]`. If `first_onset_idx - 6 - W < 0`, the patient is **dropped**:
     - **12h Filter Loss:** Drops **`490 / 1,239` (`39.55%`)** septic stays (`onset_idx < 17`) + `132 / 12,818` controls (`len < 12`), retaining `13,435` stays (`749` sep / `12,686` non-sep).
     - **6h Filter Loss:** Drops **`388 / 1,239` (`31.32%`)** septic stays (`onset_idx < 11`), retaining `13,669` stays (`851` sep / `12,818` non-sep).
   - **Control Cases (`SepsisLabel == 0` everywhere):** Slices non-overlapping chunks `[0:W], [W:2W], ...` via `range(0, N - W + 1, W)`.
2. **Cohort Splitting Divergence:**
   - **Method 1 (`src/preprocessing.split_patient_cohort`):** Splits `14,057` patients first (`70/15/15` -> `9,839 / 2,109 / 2,109` pts -> 12h Train `24,153 (522 pos)` / Val `5,135 (120)` / Test `5,107 (107, 2,008 pts w/ windows)`; 6h Train `52,280 (597)` / Val `11,102 (133)` / Test `11,095 (121, 2,044 pts w/ windows)`).
   - **Method 2 (`X-VitalGNN.ipynb:135-166`):** Extracts windows first (`13,435` 12h / `13,669` 6h valid patients), then splits patient IDs (`9,404 / 2,015 / 2,016` -> 12h `24,069 / 5,142 / 5,184`; `9,568 / 2,050 / 2,051` -> 6h `52,279 / 11,086 / 11,112`). **Exact match** to saved `xvitalgnn_*.pt` checkpoints and `results/*final_metrics.json`.
3. **Imputation, Scaling & Deltas (`src/temporal_features.py:67-102`):**
   - Computes observation mask $M \in \{0,1\}^{W \times 7}$.
   - Applies intra-window `.ffill().bfill()` (**minor non-causal backward fill** within window boundaries, without touching post-window `T_onset - 5h..T_onset`), followed by training median imputation (`[83.50, 98.00, 37.00, 118.00, 77.00, 58.00, 18.00]`).
   - Z-score standardizes using Method 2 training stats (`means=[84.52, 97.30, 37.01, 120.70, 78.63, 59.82, 18.56]`, `stds=[16.84, 2.87, 0.78, 21.37, 14.91, 12.36, 5.31]`).
   - Computes first-order difference $\Delta_{t,v} = Z_{t,v} - Z_{t-1,v}$ strictly when $t \ge 1$ and both current & prior observations were measured ($M_{t,v}=M_{t-1,v}=1$), else `0.0`.

---

## 8. Graph Construction Methodology

Implemented in `src/graph_builder.py` (12h / 84 nodes) and `src/inference_6h.py` / `src/inference.py:312` (6h / 42 nodes):

- **Nodes ($N = 7W$):** Indexed $i(t,v) = 7t + v$ for hour $t \in [0, W-1]$ and vital $v \in [0, 6]$.
- **Node Features (`x`: `[N, 11]` float32):** `[z_val, obs_mask, t/(W-1), velocity_delta, one_hot(7)]`.
- **Static Bi-Relational Edge Topology (`edge_index: [2, E_dir]`, `edge_type: [E_dir]`):**
  - **Relation 0 (Intra-Vital Temporal Persistence):** Bidirectional edges connecting consecutive hours of the same vital $(t, v) \leftrightarrow (t+1, v)$ (`154` directed / `77` undirected for 12h; `70` directed / `35` undirected for 6h).
  - **Relation 1 (Synchronized Cross-Vital Clique $K_7$):** Bidirectional edges connecting all $\binom{7}{2} = 21$ pairs of vitals within each timestep $(t, v_1) \leftrightarrow (t, v_2)$ (`504` directed / `252` undirected for 12h; `252` directed / `126` undirected for 6h).
  - **Totals:** `658` directed edges (`329` undirected) for 12h; `322` directed edges (`161` undirected) for 6h.

---

## 9. Model Architecture

Detailed specification in [`MODEL_ARCHITECTURE_AND_PIPELINE.md`](MODEL_ARCHITECTURE_AND_PIPELINE.md). Core backbone (`TemporalDynamicsXVitalGNN`, `src/model.py`, `22,849` parameters):

```mermaid
flowchart TD
    IN["Input PyG Graph Batch: x [B*N, 11], edge_index [2, B*E], edge_type [B*E]"] --> RG1["RGCNConv(11, 64, num_relations=2) -> ReLU -> Dropout(0.30)"]
    RG1 --> RG2["RGCNConv(64, 64, num_relations=2) -> ReLU -> Dropout(0.30)"]
    RG2 --> MPOOL["global_mean_pool(h, batch) -> [B, 64]"]
    RG2 --> XPOOL["global_max_pool(h, batch) -> [B, 64]"]
    MPOOL --> CAT["Concatenate Readout Embeddings -> emb [B, 128]"]
    XPOOL --> CAT
    CAT --> FC1["Linear(128, 64) -> ReLU -> Dropout(0.30)"]
    FC1 --> FC2["Linear(64, 1).view(-1) -> raw logit [B]"]
    FC2 --> SIG["Raw Sigmoid P_raw or Platt Calibrator P_cal"]
    CAT -. "Offline Hybrid Scripts Only" .-> DFEAT["Concat 10 Demo/Summary Stats (incl. ICULOS/100) -> [B, 138]"]
    DFEAT -.-> GBDT["XGBClassifier / LGBMClassifier (200 trees, depth 5)"]
```

- **Tensor Flow:** `[B*N, 11]` -> `RGCNConv1` (`[B*N, 64]`) -> `RGCNConv2` (`[B*N, 64]`) -> dual `[global_mean_pool || global_max_pool]` (`[B, 128]`) -> `fc1(128, 64)` -> `fc2(64, 1)` -> `logit` `[B]`.
- **Proposal vs. Reality:** No attention mechanisms (`GAT`), Transformers, adversarial generators, or LSTM layers reside inside `TemporalDynamicsXVitalGNN`. Exact same `22,849`-parameter architecture powers both 12h (`84` nodes) and 6h (`42` nodes).

---

## 10. Mathematical and Algorithmic Explanation

1. **Multi-Relational Message Passing (`RGCNConv`, `num_relations=2`):**
   $$h_i^{(l)} = \text{Dropout}_{0.30}\!\left(\text{ReLU}\!\left(W_0^{(l)} h_i^{(l-1)} + \sum_{r \in \{0,1\}} \sum_{j \in \mathcal{N}_r(i)} \frac{1}{|\mathcal{N}_r(i)|} W_r^{(l)} h_j^{(l-1)}\right)\right)$$
2. **Focal Loss (`src/losses.py`, `alpha=0.90`, `gamma=1.0`):**
   $$\mathcal{L}_{\text{Focal}}(z, y) = \frac{1}{B}\sum_{b=1}^B \alpha_{t,b} (1 - p_{t,b})^{\gamma} \, \text{BCEWithLogits}(z_b, y_b)$$
3. **Platt Logistic Calibration (`src/calibration.py`):**
   $$\hat{p}_{\text{cal}} = \sigma(w z + c), \quad (w, c) = \begin{cases} (3.5305, -1.9111), & \text{12h (thresh } 0.02\text{)} \\ (4.5950, -0.8032), & \text{6h (thresh } 0.01\text{)} \end{cases}$$
4. **Integrated Gradients (`src/explainability.py:48-73`):** 20-step uniform Riemann path ($x^{(k)} = \frac{k}{19} x$) from an all-zero baseline $x_0 = \mathbf{0}$, computing $|\text{Attr}|$ magnitude norms (node L2 norm and channel mean-abs normalization).

---

## 11. Training Pipeline

```mermaid
flowchart TD
    subgraph RGCN ["GNN Training (Method 2 Notebook Split — Runner Script Missing)"]
        M2W["Extract Windows on Clean Cohort -> Split Windows by Patient"] --> M2L["Train TemporalDynamicsXVitalGNN (AdamW lr=1e-3, wd=1e-4, Focal alpha=0.9, gamma=1.0)"]
        M2L --> M2E["Observed PNG Curves: Best Ep 10/20 (12h) & Best Ep 9/19 (6h) by Val AUPRC"]
        M2L -. "src/training.py Differs" .-> M2R["src/training.py stops on Val AUROC, not Val AUPRC"]
        M2E --> CK["Saved models/xvitalgnn_final.pt & models/xvitalgnn_6h_final.pt"]
    end
    subgraph M1TRAIN ["Downstream Phase Q & Hybrid Training (Method 1 Cohort Split)"]
        M1S["split_patient_cohort (70/15/15) -> Train / Val / Test Patients"] --> BASE["Train 5 Phase Q Baselines (LogReg, LSTM, GRU, GCN, 1-Rel RGCN)"]
        M1S --> HYBEXT["Extract Frozen M2 GNN 128-d Embeddings + 10 Demo Features"]
        HYBEXT --> HYBT["Fit XGBoost & LightGBM (spw 45.27 12h / 86.57 6h) + Val Threshold Sweep"]
    end
```

- **Library vs. Executed Checkpoints Discrepancy:** `src/training.py:train_xvitalgnn` (L10–84) optimizes with `AdamW(lr=1e-3, weight_decay=1e-4)`, batch `256`, patience `10`, and early-stops on **`val_metrics['auroc']`** (L69). However, the sole surviving evidence of actual checkpoint training (`results/training_curves.png` stopping at Epoch 20 from Best Epoch 10 Val AUPRC `0.0845`, and `results/6h_training_curves.png` stopping at Epoch 19 from Best Epoch 9 Val AUPRC `0.0342`) proves a missing runner selected checkpoints via **Best Validation AUPRC** with patience `10`.
- **Wall-Clock Timing Anomaly:** `models/xvitalgnn_final.pt` recorded `1255.93s` (~20.9 min CPU), whereas `models/xvitalgnn_6h_final.pt` logged **`76,666.52s` (~21.3 hours)** — strongly suggesting host system sleep/hibernation during the `2026-08-21 -> 2026-08-22` overnight CPU run.

---

## 12. Training Configurations

Reconciled verbatim from `src/config.py`, saved `.pt` checkpoints, and `src/hybrid_ensemble.py`:

| Parameter Group | Core RGCN (12h & 6h) | Offline Hybrid XGB / LGB (`scripts/train_hybrid_ensemble.py`) |
| :--- | :--- | :--- |
| **Seed & Device** | `RANDOM_SEED = 42`, CPU (`torch 2.13.0`) | `random_state = 42`, CPU threads |
| **Input & Graph Dims** | `84` (12h) / `42` (6h) nodes × `11` features; `R = 2` | `138` features (`128` GNN emb + `10` demo/stat) |
| **Architecture Params** | `2` RGCN layers, `hidden_dim=64`, `dropout=0.30`, dual pool `128-d` -> MLP `64 -> 1` | `n_estimators=200`, `max_depth=5`, `lr=0.05`, `subsample=0.85`, `colsample_bytree=0.85` |
| **Optimization / Loss** | `AdamW(lr=0.001, weight_decay=1e-4)`, `FocalLoss(alpha=0.90, gamma=1.0)` | `scale_pos_weight = 45.27` (`12h`) / `86.57` (`6h`) |
| **Schedule & Stopping** | `batch_size=256`, `max_epochs=30`, `patience=10` (best Ep `10` 12h / Ep `9` 6h) | Full GBDT fit on Method 1 Train; `200`-point val threshold sweep (`[0.01..0.99]`) |
| **Thresholds** | Raw: `0.36` (12h) / `0.30` (6h); Platt: `0.02` (12h) / `0.01` (6h) | Modes `{high_accuracy, balanced, high_sensitivity}` (3 of 4 models merged acc/bal thresholds) |

---

## 13. Experiment History

Full 70-row canonical experiment ledger is stored in [`EXPERIMENT_RESULTS_MASTER.csv`](EXPERIMENT_RESULTS_MASTER.csv). Reconstructed execution sequence across workspace timestamps:

| Order | Phase / Identifier | Date / Time | Cohort & Split | Status & Audit Evidence |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Legacy Pre-Final (`baseline_6h`, `previous_12h`) | Pre-2026-08-20 | Test (Inferred Method 2) | Embedded benchmark dicts in `results/final_metrics.json` only; scripts & weights **Not found**. |
| 2 | Core 12h RGCN (`RAW-12H-VAL/TEST`) | 2026-08-20 15:13 | Method 2 (`24,069 / 5,142 / 5,184`) | **Completed:** `models/xvitalgnn_final.pt`, `results/final_metrics.json`, PNG curves (Ep 10/20). Runner missing. |
| 3 | Core 6h RGCN (`RAW-6H-VAL/TEST`) | 2026-08-22 07:58 | Method 2 (`52,279 / 11,086 / 11,112`) | **Completed:** `models/xvitalgnn_6h_final.pt`, `results/6h_final_metrics.json` (`76,666.52s`), PNG curves (Ep 9/19). Runner missing. |
| 4 | Phase O Platt Calibration (`PHASE-O-12H/6H-VAL`) | 2026-08-22 11:50 | Method 1 Val (`5,135` / `11,102`) | **Completed:** 2 calibrator pickles + 3 JSONs + 2 PNGs. Note `69.1%` 12h overlap w/ M2 Train. Runner missing. |
| 5 | Phase P Patient Bootstrap (`PHASE-P-12H/6H-TEST`) | 2026-08-22 11:55 | Method 1 Test (`5,107` / `11,095`) | **Completed (`B=2,000`, `0` invalid):** `results/*bootstrap*`. Note `68.5%` 12h overlap w/ M2 Train. Caller missing. |
| 6 | Phase Q 6 Baselines + 6 Ablations | 2026-08-22 12:13–12:34 | Method 1 Test (`5,107`) | **Partially Completed:** 5 baseline checkpoints + CSV/JSON exist; **4 ablation checkpoints missing**; Reference RGCN uses M2 split. |
| 7 | Phase R XAI Validation | 2026-08-22 14:40 | Method 1 Val | **Completed:** `src/explainability_validation.py` generated 13 files; proves Missingness Mask #1 (`37.54%`) & broken flat `0.0030` edges. |
| 8 | Phase S Robustness & Subgroups | 2026-08-22 15:34–15:36 | Method 1 Val (`5,135` / `11,102`) | **Completed w/ Flaws:** Evaluated Val (not Test) using `auc(r, p)` AUPRC inflation bug across missingness, subgroups, perturbations. |
| 9 | Phase T FastAPI / UI Alignment | 2026-08-22 15:53–16:27 | Runtime Serving | **Completed:** Wired Platt calibration into `backend/main.py` & `frontend/*` (broke Phase N2–N5 tests). |
| 10 | Hybrid XGB/LGB Extension (`scripts/train_hybrid_ensemble.py`) | 2026-08-24 15:41–15:43 | Method 1 12h & 6h (`N=5,107` / `11,095`) | **Scientifically Invalidated:** `0.9705` AUROC (`12h`) / `0.8935` (`6h`) driven by `demo_iculos_norm` sampling shortcut. |
| 11 | Manuscript Figures (`scripts/generate_paper_figures.py`) | 2026-08-24 19:10 | None (Synthetic/Hardcoded) | **Unusable Visuals:** Produced `figures/fig1..5.png`; `fig3` & `fig5` are purely synthetic. |

---

## 14. Baseline Models

Implemented Phase Q baselines (`src/baselines.py`, `models/baselines/`) evaluated on Method 1 12h Test (`N=5,107`, `107` pos, `2,008` patients w/ windows) in `results/baseline_comparison.csv`:

| Model | File / Params | Threshold | Acc | Sens | Spec | Prec | F1 | AUROC | AUPRC (AP) | Lift | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clinical LogReg (49-feat)** | `clinical_logistic_regression.pkl` (~50) | `0.40` | `0.5101` | `0.7570` | `0.5048` | `0.0317` | `0.0608` | `0.6929` | `0.0459` | `2.19x` | `0.2070` |
| **Homogeneous GCN** | `gcn.pt` (`13,249`) | `0.35` | `0.5586` | `0.7290` | `0.5550` | `0.0339` | `0.0647` | `0.6999` | `0.0574` | `2.74x` | `0.1206` |
| **LSTM (2-Layer Sequence)** | `lstm.pt` (`53,825`) | `0.31` | `0.6785` | `0.5981` | `0.6802` | `0.0385` | `0.0723` | `0.7230` | `0.0692` | `3.30x` | `0.0925` |
| **Single-Relation RGCN** | `single_relation_rgcn.pt` (`18,049`) | `0.36` | `0.6145` | `0.7290` | `0.6120` | `0.0387` | `0.0734` | `0.7244` | `0.0683` | `3.26x` | `0.1250` |
| **GRU (2-Layer Sequence)** | `gru.pt` (`40,385`) | `0.31` | `0.6816` | `0.6449` | `0.6824` | `0.0416` | `0.0782` | `0.7400` | `0.0716` | `3.42x` | `0.0895` |
| **Ref. X-VitalGNN (12h Raw)** | `models/xvitalgnn_final.pt` (`22,849`) | `0.36` | `0.6094` | `0.7757` | `0.6058` | `0.0404` | `0.0768` | `0.7628` | `0.0734` | `3.50x` | `0.1230` |

**Fairness & Manuscript Caveats:** (1) All 5 baselines were trained on Method 1 Train, whereas the Reference X-VitalGNN used Method 2 Train (`68.5%` Test overlap); on the non-leaked subset (`0.7544`) vs clean M2 (`0.7517`), X-VitalGNN's true margin over GRU (`0.7400` AUROC / `0.0716` AUPRC) narrows to `~+0.012` AUROC and disappears on AUPRC (`0.0652` vs `0.0716`). (2) `Random Forest` and `Standalone XGBoost` claimed in `conference_paper_manuscript.md` do **not exist**.

---

## 15. Ablation Studies

Phase Q ablations (`src/ablations.py`, `results/ablation_comparison.csv`, Method 1 12h Test `N=5,107`):

| Ablation Variant | Structural / Feature Change | Saved Checkpoint? | AUROC | $\Delta$ AUROC vs Ref (`0.7628`) | AUPRC | $\Delta$ AUPRC | Audit Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full X-VitalGNN (Ref)** | All edges (`658` dir), 11-d node features | Yes (`xvitalgnn_final.pt`, M2) | `0.7628` | `0.0000` | `0.0734` | `0.0000` | Method 2 checkpoint evaluated on Method 1 Test (`68.5%` overlap) |
| **No Velocity Delta** | Removes delta (`in_channels=10`) | **Missing** | `0.7498` | `-0.0130` | `0.0637` | `-0.0097` | Metrics in CSV only; unverified weights |
| **No Cross-Vital Edges** | Removes Relation 1 (`K_7` cliques) | **Missing** | `0.7342` | `-0.0286` | `0.0560` | `-0.0174` | Metrics in CSV only; unverified weights |
| **Single-Relation Merged** | Merges Rel 0 & 1 (`num_relations=1`) | Yes (`single_relation_rgcn.pt`) | `0.7244` | `-0.0384` | `0.0683` | `-0.0051` | Identical checkpoint as Baseline #5 |
| **No Temporal Edges** | Removes Relation 0 (`t <-> t+1`) | **Missing** | `0.6863` | `-0.0765` | `0.0525` | `-0.0209` | Metrics in CSV only; unverified weights |
| **No Missingness Mask** | Removes binary mask (`in_channels=10`) | **Missing** | `0.6727` | `-0.0901` | `0.0376` | `-0.0358` | Largest reported drop, confirming mask importance |

---

## 16. Ensemble Methodology

The offline Hybrid Ensemble (`src/hybrid_ensemble.py`, `scripts/train_hybrid_ensemble.py`) concatenates frozen Method 2 `TemporalDynamicsXVitalGNN` 128-d pooled graph embeddings with 10 patient/window features (`[demo_age_norm, demo_gender, demo_unit1_micu, demo_unit2_sicu, demo_iculos_norm, stat_hr_max, stat_map_min, stat_temp_max, stat_resp_max, stat_o2_min]`) into a 138-d vector scored by `XGBClassifier` (`scale_pos_weight=45.27` 12h / `86.57` 6h) and `LGBMClassifier`. Three threshold profiles (`high_accuracy`, `balanced` F1, `high_sensitivity` `>=0.75` max spec) are swept across 200 grid points on `X_val` (for `LGBM-12h`, `XGB-6h`, and `LGB-6h`, `high_accuracy` and `balanced` collapsed to identical thresholds). **Critically**, the ensemble is **not** wired into `backend/main.py` or `frontend/` and is empirically falsified by the `demo_iculos_norm` window-sampling shortcut (Section 25).

---

## 17. Calibration Methods

Implemented in `src/calibration.py` (`XVitalGNNCalibrator`, `models/xvitalgnn_{12h,6h}_calibrator.pkl`) across Method 1 Validation sets:

| Model / Horizon | Raw Val Brier | Raw Val ECE | Selected Method | Calibrated Val Brier | Calibrated Val ECE | Optimal Calibrated Thresh | Isotonic Val ECE (Rejected Overfit) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **12h RGCN** (`N=5,135`) | `0.122433` | `0.3118` | **Platt Scaling** (`w=3.5305, c=-1.9111`) | `0.021635` | `0.004313` | `0.02` | `0.0000` |
| **6h RGCN** (`N=11,102`) | `0.089031` | `0.2755` | **Platt Scaling** (`w=4.5950, c=-0.8032`) | `0.011489` | `0.000273` | `0.01` | `0.0000` |

*Note:* Focal Loss (`alpha=0.90`) deliberately over-predicts positives (raw scores cluster far above base prevalence `~1.2%–2.3%`). Platt Scaling cleanly re-centers raw logits onto true event incidence (`Brier 0.1224 -> 0.0216` in Val; `0.0200` on Method 1 12h Test), preserving rank order (`AUROC`) identically. Caveat: the 12h calibrator was fitted on Method 1 Validation where `69.1%` of patients resided in Method 2 RGCN Train.

---

## 18. Evaluation Methodology

```mermaid
flowchart TD
    M2TEST["Method 2 Single-Pass Raw Evaluation -> results/final_metrics.json (N=5,184) & 6h_final_metrics.json (N=11,112)"]
    M1VAL["Method 1 Validation (N=5,135 12h / 11,102 6h; 69.1% 12h overlap w/ M2 Train)"]
    M1TEST["Method 1 Test (N=5,107 12h / 11,095 6h; 68.5% 12h overlap w/ M2 Train)"]
    M1VAL --> PHO["Phase O: Fit Platt/Isotonic Calibrators -> *_calibration_metrics.json"]
    M1VAL --> PHR["Phase R (explainability_validation.py): Val XAI Breakdown, Stability & 1.30x Sanity"]
    M1VAL --> PHS["Phase S (robustness.py): Artificial/Structured Missingness & Subgroups (Uses auc() AUPRC Bug)"]
    M1TEST --> PHP["Phase P (2,000 Patient Bootstrap): Calibrated CIs -> *_bootstrap_results.json"]
    M1TEST --> PHQ["Phase Q (Baselines & Ablations): baseline_comparison & ablation_comparison"]
    M1TEST --> PHYB["Offline Hybrid Eval -> hybrid_ensemble_results.json (Dominated by ICULOS Artifact)"]
```

- **Evaluation Unit:** **Window-level** (`1` positive window per late-onset septic patient + multiple non-overlapping stride-$W$ windows per control stay). Phase P clusters resampling **by `Patient_ID`** (`N_patients = 2,008` 12h / `2,044` 6h) so windows from the same stay move together cleanly.
- **Metric Inconsistency Found:** `src/evaluation.py`, `src/statistical_validation.py`, Phases F/M/O/P/Q, and Hybrid use step-wise **`average_precision_score`**. Conversely, `src/robustness.py:173-176 & 674-712` uses **`sklearn.metrics.auc(recall_curve, precision_curve)`** (trapezoidal PR AUC) **and** runs strictly on **Validation**, producing anomalously elevated baseline AUPRC (`0.1328` 12h / `0.0822` 6h) relative to Val `average_precision_score` (`0.0845` / `0.0342`).


---

## 19. Statistical Validation

Implemented in `src/statistical_validation.py` (`patient_level_bootstrap`) across **`B = 2,000` patient-cluster bootstrap replicates** on Method 1 held-out Test sets (`results/12h_bootstrap_results.json`, `results/6h_bootstrap_results.json`, `results/bootstrap_comparison.json`), yielding **`invalid_replicates = 0`** across all 2,000 iterations:

| Model (Platt Calibrated) | Cohort (`N_windows` / `N_pts` / `Pos`) | M2 Overlap | Acc [95% CI] | Sens [95% CI] | AUROC [95% CI] | AUPRC [95% CI] | Lift [95% CI] | Brier |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **12h RGCN** (th `0.02`) | `5,107` / `2,008` / `107` | `68.5%` | `0.6287` [`0.6118`, `0.6457`] | `0.7757` [`0.6917`, `0.8522`] | `0.7629` [`0.7159`, `0.8076`] | `0.0729` [`0.0515`, `0.1121`] | `3.4809` [`2.5823`, `5.3110`] | `0.0200` |
| **6h RGCN** (th `0.01`) | `11,095` / `2,044` / `121` | `3.8%` | `0.6352` [`0.6195`, `0.6513`] | `0.6942` [`0.6142`, `0.7721`] | `0.7235` [`0.6767`, `0.7684`] | `0.0320` [`0.0228`, `0.0526`] | `2.9387` [`2.2336`, `4.8488`] | `0.0107` |

- **Documentation Discrepancies:**
  1. `README.md` & `configs/model_config.yaml` misstate AUPRC Lift CIs as `[2.45, 5.34]` (`12h`) and `[2.09, 4.83]` (`6h`), differing from JSON values `[2.5823, 5.3110]` and `[2.2336, 4.8488]`.
  2. `README.md:251-255` and `configs/model_config.yaml:167-171` list `paired_bootstrap_differences_95ci` against baselines, which do **not** exist in any saved JSON, CSV, or Python script.

---

## 20. Explainable AI

Implemented in `src/explainability.py` (`explain_graph`), validated on Method 1 Validation in `src/explainability_validation.py` (`results/explanation_validation_summary.json`), and served live during inference (`backend/main.py`):

```mermaid
flowchart LR
    REQ["POST /api/predict or /api/upload-csv (6 or 12 hourly Vital Rows, No SepsisLabel)"] --> VAL["validate_and_prepare_input (Coerce numeric, Reject Inf/SepsisLabel)"]
    VAL --> PREP["preprocess_window using Checkpoint training_stats"]
    PREP --> GR["Build 84-Node (12h) or 42-Node (6h) PyG Graph"]
    GR --> FWD["RGCN Forward Pass -> logit, P_raw = sigmoid(logit)"]
    FWD --> PLATT["get_calibrator(mode).calibrate(logit) -> P_cal & threshold (0.02 or 0.01)"]
    GR --> XAI2["explain_graph(steps=20, baseline=0): Node/Feature IG + Uniform Edge Output"]
    PLATT --> RESP["Return JSON Prediction, Risk Tier, Clinical Summary, Heatmap & Lattice"]
    XAI2 --> RESP
```

### Key Audit Findings on XAI
1. **Node & Feature Attribution (20-step IG, All-Zero Baseline):**
   - `baseline_x = torch.zeros_like(x)` with `np.linspace(0, 1, 20)` differentiates $S = \hat{p}$ (or $1 - \hat{p}$ if Low Risk), then takes **unsigned** L2 node norm and mean absolute channel share (`feature_importance`).
   - Across `results/feature_attribution_12h.json` and `6h.json`, **Observation Mask (`obs_mask`) is the `#1` attributed input channel (`37.54%` 12h / `33.04%` 6h; `29%–44%` across individual cases)**, exceeding Vital Value (`21.84%` 12h) and Temporal Velocity Delta (`11.98%` 12h). Dynamic features total `71.35%` (12h) / `67.18%` (6h) vs static identity/time encodings `28.65%` / `32.82%`.
   - `results/explanation_stability.json` verifies `0.0` variance across 20 repeated calls (confirming deterministic evaluation, not perturbation invariance). Perturbation sanity ratio reported in `explanation_validation_summary.json` is `1.30x`.
2. **Broken Edge Mask Optimizer (`src/explainability.py:76-109`):**
   - `m = torch.sigmoid(edge_mask)` is initialized identically (`0.5` across all `658` directed edges) and included in `mask_loss`, **but never passed into `model.convs[0](x, edge_index, edge_type)` or `model.convs[1]`**.
   - Every edge receives identical symmetric gradient every step -> outputs constant **`0.001520` directed (`0.0030` undirected)** across both positive and negative cases (`max abs diff = 0.000000000000`).

---

## 21. Complete Experimental Results

Full 70-row machine-readable register: [`EXPERIMENT_RESULTS_MASTER.csv`](EXPERIMENT_RESULTS_MASTER.csv). Consolidated highlights across all phases:

| Experiment / Model | Cohort & Overlap | Thresh | Acc | Sens | Spec | F1 | AUROC | AUPRC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **12h RGCN Raw (`RAW-12H-TEST`)** | Method 2 Test (`5,184`, Clean) | `0.36` | `0.6028` | `0.7876` | `0.5987` | `0.0796` | **`0.7517`** | **`0.0652`** | `Not rec.` |
| **6h RGCN Raw (`RAW-6H-TEST`)** | Method 2 Test (`11,112`, Clean) | `0.30` | `0.5957` | `0.7031` | `0.5944` | `0.0385` | **`0.7057`** | **`0.0376`** | `Not rec.` |
| **12h Clean Subset (Non-M2 Test)** | M1 Test minus M2 Train (`1,593`, Clean) | N/A | N/A | N/A | N/A | N/A | **`0.7544`** | N/A | N/A |
| **12h RGCN Platt (`PHASE-P-12H-TEST`)** | Method 1 Test (`5,107`, `68.5%` M2 overlap) | `0.02` | `0.6287` | `0.7757` | `0.6256` | `0.0805` | `0.7629` | `0.0729` | `0.0200` |
| **6h RGCN Platt (`PHASE-P-6H-TEST`)** | Method 1 Test (`11,095`, `3.8%` M2 overlap) | `0.01` | `0.6352` | `0.6942` | `0.6346` | `0.0399` | `0.7235` | `0.0320` | `0.0107` |
| **Phase S 12h 0% -> 40% Miss** | **Method 1 Val** (`5,135`, `auc()` AUPRC bug) | `0.02` | `0.629->0.534` | `0.783->0.733` | `0.625->0.529` | `0.090->0.069` | `0.7920->0.7445` | `0.1328->0.1140` | `0.0216->0.0220` |
| **Phase S 6h 0% -> 40% Miss** | **Method 1 Val** (`11,102`, `auc()` AUPRC bug) | `0.01` | `0.649->0.656` | `0.827->0.669` | `0.647->0.655` | `0.054->0.045` | `0.8082->0.7325` | `0.0822->0.0416` | `0.0115->0.0117` |
| **Phase S Age `>=75` Subgroup** | **Method 1 Val** (`1,427`, `33` pos) | `0.02` | `0.6321` | `0.7273` | `0.6298` | `0.0838` | `0.7596` | `0.1202` (`auc`) | `0.0217` |
| **Phase S Structured Drop `DBP` / `Temp`** | **Method 1 Val** (`5,135`) | `0.02` | `0.8185 / 0.4639` | `0.5583 / 0.8583` | `0.8247 / 0.4544` | `0.1257 / 0.0696` | `0.7771 / 0.7599` | `0.1215 / 0.1061` | `0.0221 / 0.0220` |
| **Hybrid 12h XGB (`High-Acc` / `Bal` / `Sens`)** | M1 Test (`5,107`, **`ICULOS` Artifact**) | `0.80 / 0.55 / 0.38` | `0.9855 / 0.9818 / 0.9734` | `0.5888 / 0.7383 / 0.8037` | `0.9940 / 0.9870 / 0.9770` | `0.630 / 0.630 / 0.558` | **`0.9705`** | **`0.6293`** | `0.0193` |
| **Hybrid 12h LGB (`High-Acc` / `Sens`)** | M1 Test (`5,107`, **`ICULOS` Artifact**) | `0.82 / 0.37` | `0.9849 / 0.9695` | `0.6075 / 0.8037` | `0.9930 / 0.9730` | `0.6280 / 0.5244` | `0.9597` | `0.5960` | `0.0212` |
| **Hybrid 6h XGB (`High-Acc` / `Sens`)** | M1 Test (`11,095`, **`ICULOS` Artifact**) | `0.86 / 0.28` | `0.9887 / 0.8854` | `0.4215 / 0.7355` | `0.9950 / 0.8870` | `0.4493 / 0.1228` | `0.8935` | `0.3158` | `0.0368` |
| **Hybrid 6h LGB (`High-Acc` / `Sens`)** | M1 Test (`11,095`, **`ICULOS` Artifact**) | `0.83 / 0.20` | `0.9891 / 0.8259` | `0.4876 / 0.7686` | `0.9946 / 0.8265` | `0.4937 / 0.0878` | `0.8867` | `0.3416` | `0.0367` |

---

## 22. Output Artifact Register

Complete itemized registry of all `13` `models/` weights/pickles (with 64-char SHA256s), `63` `results/` files, `5` `figures/` PNGs, and missing outputs is cataloged in [`OUTPUT_ARTIFACT_REGISTER.md`](OUTPUT_ARTIFACT_REGISTER.md). Key takeaways:
- Only **4** `models/` artifacts (`xvitalgnn_final.pt`, `xvitalgnn_6h_final.pt`, `xvitalgnn_12h_calibrator.pkl`, `xvitalgnn_6h_calibrator.pkl`) power online serving.
- All `5` `models/baselines/*` checkpoints match Phase Q baselines; **4 of 6** Phase Q ablation checkpoints (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`) are absent from disk.
- Only `training_curves.png` and `6h_training_curves.png` document original training epochs (Ep 1–20, Best Ep 10; Ep 1–19, Best Ep 9).

---

## 23. Research Figures and Visualizations

Audit of `results/*.png` (`24` plots) and `figures/fig1..5.png` (`5` manuscript visuals from `scripts/generate_paper_figures.py`):
- **`results/*.png` (24 PNGs):** Authentic outputs corresponding directly to saved Phase F/M/O/P/Q/R/S JSON/CSV evaluations (noting Phase S plots inherit the Validation-set `auc()` AUPRC calculation and Batch A/B Edge plots depict flat `0.0030` edge weights).
- **`figures/fig1_system_architecture.png` (`364,453 B`):** Programmatic diagram — right edge clipped (`0.84` vs axis width).
- **`figures/fig2_graph_topology.png` (`396,981 B`):** Mislabels 6h window as `T-5h..T-0h` (actual `T-11h..T-6h`) and draws planar adjacent lines for Relation 1 instead of complete `K_7` cliques.
- **`figures/fig3_roc_prc_curves.png` (`572,358 B`):** **100% synthetic/fabricated curves** computed from power-law formulas (`1 - (1 - fpr)**(1/0.03)`) alongside nonexistent `Random Forest` & `Standalone XGBoost`.
- **`figures/fig4_confusion_matrices.png` (`194,550 B`):** Authentic test confusion matrix cells (`4970/30/44/63`, `4885/115/21/86`) for Hybrid XGBoost 12h, whose underlying model is invalidated by the `ICULOS` sampling leak.
- **`figures/fig5_xai_attribution_heatmap.png` (`234,878 B`):** **100% synthetic data** (`np.random.seed(42)` + manual surges), wrong time axis `T-11h..T-0h`, and fabricated feature ranking (`Heart Rate #1`, concealing actual `#1` Missingness Mask `37.54%`).

---

## 24. Code Quality and Bug Audit

Detailed 14-item ledger recorded in [`IMPLEMENTATION_STATUS_AND_GAPS.md`](IMPLEMENTATION_STATUS_AND_GAPS.md). Highest-severity software/methodology defects:
- **CRITICAL (`BUG-01`):** `demo_iculos_norm` window-sampling shortcut in `src/temporal_features.py` + `src/hybrid_ensemble.py:323`.
- **CRITICAL (`BUG-02`):** Method 2 vs Method 1 cross-split overlap (`68.5%` Test / `69.1%` Val) between `X-VitalGNN.ipynb` checkpoints and Phases O–S & Hybrid.
- **CRITICAL (`BUG-03`):** Disconnected `m` tensor in `src/explainability.py:76-109` producing constant uniform `0.001520` directed edge weights.
- **HIGH (`BUG-04`..`08`):** `src/robustness.py` `auc()` bug on Val set; `12h` vs `6h` horizon naming misnomer; synthetic `generate_paper_figures.py`; `src/training.py` (`val_auroc`) vs PNG curve (`val_auprc`) mismatch + missing 4 ablation checkpoints; early-onset cohort drop (`39.55%` of septic admissions excluded in 12h).
- **MEDIUM/LOW (`BUG-09`..`14`):** Stale `backend/test_phase_n2..n5.py` asserting pre-Phase-O `threshold`; duplicate 6h engines with hardcoded Windows path (`src/inference_6h.py:16`); `X-VitalGNN.ipynb:232` missing `weights_only=False`; intra-window `bfill` non-causality; `/api/upload-csv` vs `/api/predict` timestamp convention mismatch; wildcard CORS & incomplete `requirements.txt`.

---

## 25. Scientific Validity and Leakage Assessment

Empirical verification scripts executed during forensic investigation established two decisive validity proofs:

1. **Cross-Method Leakage (`68.5%` / `69.1%`) Quantified:**
   Reconstructing Method 2's extract-then-split against `split_patient_cohort` (`src/preprocessing.py`) proved **`1,375 / 2,008` (`68.5%`)** of Method 1 12h Test patients and **`1,392 / 2,015` (`69.1%`)** of Method 1 12h Validation patients were inside Method 2's RGCN training partition (`77 / 2,044 = 3.8%` and `97 / 2,056 = 4.7%` for 6h). On the clean non-overlapping Method 1 Test subset (`n=1,593`, `39` pos), raw 12h RGCN AUROC = **`0.7544`** vs **`0.7673`** on leaked patients (`n=3,514`, `68` pos).
2. **`demo_iculos_norm` Temporal Sampling Leak Falsifies Hybrid Ensemble:**
   Non-overlapping control slicing from `ICULOS = 0` yields early, modulo-aligned negative windows (`12h` NEG mean `25.95h`, **`63.58%` (`3,179/5,000`) `% 12 == 0`**), while positive onset windows fall late at arbitrary ICU hours (`12h` POS mean `72.88h`, `72.9% >= 40h`, only `9.35% % 12 == 0`; `6h` NEG **`64.37% % 6 == 0`** vs POS `15.70%`). Empirical ablations on identical Method 1 Test splits (`steps/190`, `steps/201`):

| Feature Subset Fed to `XGBClassifier` | 12h Test AUROC | 12h Test AUPRC | 6h Test AUROC | 6h Test AUPRC |
| :--- | :---: | :---: | :---: | :---: |
| **Full Hybrid (`138-d`: 128 GNN + 10 Demo/Stat)** | `0.9705` | `0.6293` | `0.8935` | `0.3158` |
| **Demo/Stat Only (`10-d`: No GNN Embeddings)** | `0.9666` | `0.6365` | `0.9237` | `0.3848` |
| **1 Feature Alone (`demo_iculos_norm`)** | **`0.9433`** | **`0.6381`** *(Highest!)* | **`0.8980`** | **`0.3760`** *(Highest!)* |
| **128-d GNN Embeddings Alone** | `0.7408` | `0.0638` | `0.7028` | `0.0283` |
| **Hybrid WITHOUT `demo_iculos_norm` (`137-d`)** | **`0.7654`** *(Collapsed -0.205)* | **`0.0713`** *(Collapsed -0.558)* | **`0.7245`** *(Collapsed -0.169)* | **`0.0359`** *(Collapsed -0.280)* |
| **9 Demo/Vital Stats WITHOUT `demo_iculos_norm`** | `0.6247` | `0.0300` | `0.6507` | `0.0189` |

---

## 26. Git History and Development Timeline

`.git/` repository metadata was **not found**. Exact chronological build history reconstructed solely from filesystem `LastWriteTime` timestamps (`2026-08-19` to `2026-09-11`):

1. **`2026-08-19 10:08`:** `Dataset.csv` staged in project root.
2. **`2026-08-20 14:27–15:21`:** Core package `src/` authored (`config`, `preprocessing`, `temporal_features`, `graph_builder`, `model`, `losses`, `training`, `evaluation`, `explainability`). Initial 12h RGCN trained on Method 2 (`models/xvitalgnn_final.pt`, 20 epochs, Best Ep 10) + Batch A `results/` (`final_metrics.json`, XAI plots showing flat `0.0030` edges).
3. **`2026-08-21 08:50 – 2026-08-22 10:44`:** Overnight 6h RGCN run (`76,666.52s` logged -> `xvitalgnn_6h_final.pt`, Ep 9/19), web scaffolds (`backend/requirements.txt`, `frontend/package.json`), and static `X-VitalGNN.ipynb` created (`10:44`).
4. **`2026-08-22 11:10–16:27`:** Rapid sequential delivery of Phases N2–T (`inference_6h.py`, `calibration.py` -> Phase O, `statistical_validation.py` -> Phase P, `baselines.py` & `ablations.py` -> Phase Q, `explainability_validation.py` -> Phase R, `robustness.py` -> Phase S, `backend/main.py` & `frontend/*` Phase T alignment, and `README.md` / `configs/model_config.yaml`).
5. **`2026-08-24 15:18–19:11`:** Late experimental expansion: `src/hybrid_ensemble.py`, `scripts/train_hybrid_ensemble.py` (producing 4 `.pkl` models), `scripts/generate_paper_figures.py` (`figures/fig1..5.png`), and `conference_paper_manuscript.md`.
6. **`2026-09-11 11:04–11:21`:** `Dataset.csv` opened in Excel (`~$ataset.csv` lock created) and `backend/verify_server.py` touched.

---

## 27. Research Paper Consistency Audit

Full claim-by-claim reconciliation appears in [`RESEARCH_CLAIMS_VERIFICATION.md`](RESEARCH_CLAIMS_VERIFICATION.md). Major discrepancies in `conference_paper_manuscript.md`:
- Cites nonexistent baselines (`Random Forest` `0.7480`, `Standalone XGBoost` `0.7950`, `Demographic-Only` `0.7210`) and misreports `LogReg` (`0.7120` vs verified `0.6929`).
- Mixes Standalone RGCN scores (`62.87% Acc / 78.43% Sens / 62.54% Spec / 0.7629 AUROC`) across Phase P, Phase Q, and M2 raw outputs.
- States Gauss-Legendre $M=30$ IG over population medians whereas `src/explainability.py:48-63` executes uniform 20-step trapezoid Riemann sum over zeros.
- Embeds synthetic visuals `fig3_roc_prc_curves.png` and `fig5_xai_attribution_heatmap.png`.
- Presents `README.md`-style paired bootstrap summary (`paired_bootstrap_differences_95ci` also unbacked by JSON) while omitting the fatal `demo_iculos_norm` confound and `68.5%` M2 train overlap.

**Verdict:** **Not publishable as drafted.**

---

## 28. Verified Research Contributions

Following Phase 18's strict 4-tier classification (full table in [`RESEARCH_CLAIMS_VERIFICATION.md`](RESEARCH_CLAIMS_VERIFICATION.md)):

| Contribution | Classification | Rationale |
| :--- | :--- | :--- |
| Explicit observation-mask + missingness-aware delta encoding on `84`/`42`-node bi-relational RGCN | `2. Implemented combination of existing techniques` | Working implementation; missing 4 ablation checkpoints & M1/M2 split alignment weaken causal proof. |
| Dual-lookback (`12h`/`6h`) RGCN + Platt calibration + FastAPI/Canvas XAI dashboard | `2. Implemented combination of existing techniques` | Production engineering stack functional and verified by `test_phase_o/p/t.py`. |
| Edge-level causal mask interpretability (`edge_mask`) | `3. Proposed but not demonstrated` | Optimizer disconnected from `RGCNConv`; produces constant `0.0030` weights. |
| Reproducible multi-baseline & 6-ablation suite | `3. Proposed but not demonstrated` | Runner script & 4 ablation `.pt` checkpoints missing; M2 vs M1 split mismatch. |
| Hybrid GNN-XGBoost `98.55%` / `0.9705` AUROC clinical superiority | `4. Unsupported claim` | Falsified: `demo_iculos_norm` stride artifact accounts for virtually entire lift (`0.9433` 1-feature AUROC). |
| Genuine 12h advance horizon (`T-12h`) & Random Forest / XGBoost paper tables & `fig3`/`fig5` | `4. Unsupported claim` | Fabricated/synthetic paper artifacts and horizon mislabeling. |

---

## 29. Implementation Status Matrix

Abbreviated summary across major pillars using Phase 15's 8 exact labels (all 22 items tabulated in [`IMPLEMENTATION_STATUS_AND_GAPS.md`](IMPLEMENTATION_STATUS_AND_GAPS.md)):
- **Implemented and verified:** PhysioNet ingestion (`Dataset.csv`), Method 1 `split_patient_cohort`, temporal feature extraction (`temporal_features.py`), bi-relational graph construction (`graph_builder.py`), 12h & 6h RGCN models (`xvitalgnn_*.pt`), Platt calibration (`calibration.py`), Phase P patient bootstrap (`statistical_validation.py`), Phase Q 5 baseline models, Phase R IG Node/Feature XAI, FastAPI backend (`backend/main.py`), Frontend CDSS (`frontend/*`).
- **Implemented but not execution-verified:** `FocalLoss` (`src/losses.py`).
- **Partially implemented:** Method 2 split (`X-VitalGNN.ipynb`), GNN training pipeline (`src/training.py` vs saved PNG curves), Phase Q 6 ablations (`4` checkpoints missing), Phase S robustness (`auc()` bug on Val set).
- **Experimental:** Offline `HybridEnsembleClassifier` (`models/hybrid_*.pkl`).
- **Failed or broken:** Edge Mask XAI (`src/explainability.py:76-109`), Phase N2–N5 legacy backend tests.
- **Not found:** Genuine `12h` advance horizon (`T_onset-12h`), `Random Forest` & `Standalone XGBoost` paper baselines, `XVitalGAN` / GAN components, initial training/Phase O/P/Q runner scripts.

---

## 30. Reproducibility Instructions

Complete command and SHA256 guide in [`REPRODUCIBILITY_GUIDE.md`](REPRODUCIBILITY_GUIDE.md):
- **Production Serving (Safe):** `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`, verified via `python backend/verify_server.py`.
- **Unit & Phase Verification:** `python backend/test_hybrid_ensemble.py` and `backend/test_phase_o..t.py` (`test_phase_n2..n5.py` fail due to stale pre-Phase-O schema).
- **Environment Fixes Needed:** Add `scikit-learn` & `scipy` to `backend/requirements.txt`; add `xgboost`, `lightgbm`, `joblib` to root `requirements.txt`; replace hardcoded `CHECKPOINT_6H_PATH` (`src/inference_6h.py:16`); add `weights_only=False` in `X-VitalGNN.ipynb:232`.
- **Non-Reproducible Items Without Custom Code:** Clean retraining matching `results/*training_curves.png` (AUPRC stopper), Phase O/P/Q artifact generation from scratch, and missing ablation checkpoints.

---

## 31. Known Limitations

1. Evaluates exclusively on **window-sliced extracts**, not continuous hourly EHR streams where prevalence & sequential alarm autocorrelation alter alert fatigue.
2. Drops **`39.55%` (`490/1,239`)** of 12h sepsis admissions (and `31.32%` in 6h) whose onset happens `<17h` / `<11h` after admission.
3. Heavy reliance on **`obs_mask` (`37.54%` IG share)** means model discrimination relies substantially on clinical measurement frequency/ordering patterns rather than pure physiology.
4. No external multi-center temporal validation (single PhysioNet subset), zero prospective calibration drift testing, and single CPU-thread deployment without HTTPS/auth or restricted CORS.

---

## 32. Missing Components

- Dedicated scripts for initial 12h/6h GNN training (matching Val AUPRC early stopping), Phase O calibration fitting, Phase P bootstrap runner, Phase Q trainer/paired-bootstrap differencing.
- 4 saved ablation checkpoints (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`).
- Implementations/checkpoints for manuscript baselines (`Random Forest`, `Standalone XGBoost`, `Demo-Only`) and raw training stdout logs.
- Authentic manuscript figure generator wired to real held-out Test arrays.

---

## 33. Outstanding Technical Issues

1. Method 2 checkpoint <-> Method 1 test/val cohort contamination (`68.5%` / `69.1%`).
2. `demo_iculos_norm` control stride sampling leak invalidating Hybrid Ensemble & manuscript claims.
3. Disconnected `m` tensor inside `src/explainability.py:76-109` rendering uniform `0.0030` edge importances.
4. Phase S `auc(recall, precision)` AUPRC inflation bug + Validation-instead-of-Test evaluation.
5. Synthetic manuscript figures (`fig3`, `fig5`) and unbacked/contradicted manuscript tables.
6. Broken Phase N2–N5 API tests, duplicate `6h` inference classes (`src/inference_6h.py:16` hardcoded path), `X-VitalGNN.ipynb:232` PyTorch `>=2.6` incompatibility, `train_hybrid_ensemble` missing from `requirements.txt`, API vs CSV hour labeling mismatch, stale `~$ataset.csv` lock file.

---

## 34. Recommended Next Steps

1. **Immediate (Scientific Integrity):** Quarantine/withdraw `conference_paper_manuscript.md`, `figures/fig3*`, and `figures/fig5*`. Never report Hybrid Ensemble `0.9705` / `98.55%` metrics without disclosing the `demo_iculos_norm` artifact.
2. **Sprint 1 (Clean Unified Retraining):** Restore a single canonical `scripts/train_gnn.py` using `src/preprocessing.split_patient_cohort` (Method 1 strictly) with causal-only `ffill` imputation and AUPRC early stopping; train 12h & 6h RGCN + Platt calibrators + all 6 ablations cleanly without cohort overlap, saving all checkpoints.
3. **Sprint 2 (Unbiased Temporal Evaluation):** Replace stride-0 negative slicing with time-matched control sampling (or dense hourly streaming evaluation with `ICULOS`-stripped or time-stratified features) before testing any hybrid GBDT fusion.
4. **Sprint 3 (XAI, Robustness & Engineering Fixes):** Wire `m` into weighted RGCN propagation (`src/explainability.py`), fix `auc()` -> `average_precision_score` on held-out Test (`src/robustness.py`), consolidate 6h inference into `src/inference.py`, update `test_phase_n2..n5.py`, add `weights_only=False` to `X-VitalGNN.ipynb`, and regenerate all paper figures strictly from saved real test artifacts.

---

## 35. Final Project Completion Assessment

| Project Layer | Completion Maturity | Technical Summary |
| :--- | :---: | :--- |
| **Engineering Prototype (Web API, UI, Inference, XAI Node/Feature, Platt)** | **High (~85%)** | Functional, well-structured FastAPI + Canvas CDSS serving calibrated 6h & 12h RGCN risk predictions deterministically, marred only by broken Edge XAI (`0.0030`), duplicate `inference_6h.py`, stale N2–N5 tests, and missing `requirements` entries. |
| **Standalone RGCN Scientific Evaluation** | **Moderate (~60%)** | Authentic `0.7517` (12h) & `0.7057` (6h) raw performance established on Method 2 Test; however, Phases O–S suffer `68.5%` M2 train contamination, 4 missing ablation `.pt` weights, and Phase S Validation `auc()` inflation. |
| **Hybrid Ensemble & Paper Publication Package** | **Defective / Incomplete (~25%)** | Invalidated by the `demo_iculos_norm` sampling artifact (`0.9705` -> `0.7654` without `ICULOS`), fabricated baselines, and synthetic `fig3`/`fig5` visuals; requires clean re-design before submission. |

---

## 36. Evidence Appendix

### Core Empirical Forensic Verification Proofs Referenced
1. **Raw Data & Filter Check (`steps/140`, `steps/190`):** Verified `Dataset.csv` (`546,123` -> `546,122` valid rows, `14,057` pts, `1,239` sep, `12,818` non-sep, `0` non-unit `ICULOS` steps); exact window counts match `final_metrics.json` (M2 `5,184` / `113` pos), `6h_final_metrics.json` (M2 `11,112` / `128` pos), and `*_bootstrap_results.json` (M1 `5,107` / `107` pos & `11,095` / `121` pos).
2. **Cross-Split Overlap Proof (`steps/140`, `steps/190`):** `1,375 / 2,008` (`68.5%`) of Method 1 12h Test patients and `1,392 / 2,015` (`69.1%`) of Method 1 12h Validation patients reside in Method 2 RGCN Train. Non-overlapping Method 1 12h Test (`n=1,593`, `39` pos) raw AUROC = `0.7544` vs overlapping (`n=3,514`, `68` pos) `0.7673`.
3. **Hybrid `demo_iculos_norm` Shortcut Proof (`steps/190`, `steps/201`):** Method 1 12h Test negative windows fall at modulo-12 grid points (`63.58%` `%12==0`, mean `25.95h`) vs late positive windows (`9.35%` `%12==0`, mean `72.88h`). 1-feature `demo_iculos_norm` XGB reaches `0.9433` AUROC / `0.6381` AUPRC; dropping it collapses 138-d Hybrid to `0.7654` (`12h`) and `0.7245` (`6h`).
4. **Edge Mask Uniformity Proof (`steps/201` & `results/explainability_summary.json`):** `explain_graph` returned identical `0.00151976` directed (`"0.0030"` undirected) across all `658` directed edges (`max abs diff = 0.000000000000`) on pos and neg samples.
5. **Binary Integrity Register (`steps/114`):** All 13 SHA256 digests and exact parameter/metadata dictionaries verified directly via read-only inspection (`models/xvitalgnn_final.pt` through `models/hybrid_lightgbm_6h.pkl`) and documented in [`OUTPUT_ARTIFACT_REGISTER.md`](OUTPUT_ARTIFACT_REGISTER.md).
