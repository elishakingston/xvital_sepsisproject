# X-VitalGNN Model Architecture, Mathematics & Pipeline Documentation

**Audit Date:** 2026-11-11  
**Workspace Root:** `c:\Users\srikr\OneDrive\Desktop\project`  
**Verified Identity:** Strictly `Temporal-Dynamics X-VitalGNN` (2-layer `RGCNConv`). Zero GAN / `XVitalGAN`, Transformer, or Graph Attention Network (`GAT`) components exist. An experimental offline `HybridEnsembleClassifier` (`XGBoost`/`LightGBM`) extension exists in `src/hybrid_ensemble.py` and `scripts/train_hybrid_ensemble.py`, disconnected from production serving.

---

## 1. Required System & Pipeline Diagrams (Phase 16)

### Diagram 1 — Overall System Architecture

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

### Diagram 2 — Data Processing & Feature Engineering Pipeline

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

### Diagram 3 — Model Architecture (`TemporalDynamicsXVitalGNN` & Offline Hybrid)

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

### Diagram 4 — Training Workflow (Reconstructed vs Source Library)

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

### Diagram 5 — Evaluation & Validation Workflow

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

### Diagram 6 — Production Online Inference & CDSS Workflow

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

---

## 2. Complete Inventory of Implemented Models

All models below have been verified directly in Python source files (`src/`). Zero unimplemented proposed architectures (e.g., GANs, GAT, Transformers, Random Forest) exist.

| Model Name | Source File & Class | Architecture Summary | Input Space | Parameter Count | Decision Threshold(s) | Checkpoint(s) & Status |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Temporal-Dynamics X-VitalGNN (12h)** | `src/model.py` (`TemporalDynamicsXVitalGNN`) | 2-layer `RGCNConv` (`num_relations=2`), dual mean+max pooling, 2-layer MLP head | `[B*84, 11]` nodes, `658` directed edges (`Rel 0: 154`, `Rel 1: 504`) | `22,849` | Raw `0.36` / Platt `0.02` | `models/xvitalgnn_final.pt` (**Production Active**) |
| **Temporal-Dynamics X-VitalGNN (6h)** | `src/inference.py:312` (`ProductionInferenceEngine6H`) & `src/inference_6h.py` (`TemporalDynamicsXVitalGNN_6H`) | Identical 2-layer `RGCNConv` topology on 6-hour lookback window `[T-11h..T-6h]` | `[B*42, 11]` nodes, `322` directed edges (`Rel 0: 70`, `Rel 1: 252`) | `22,849` | Raw `0.30` / Platt `0.01` | `models/xvitalgnn_6h_final.pt` (**Production Active**) |
| **Platt Scaling Calibrator (12h & 6h)** | `src/calibration.py` (`XVitalGNNCalibrator`) | Univariate logistic sigmoid on raw RGCN logit | `[B, 1]` raw logits | `2` (`coef`, `intercept`) | `0.02` (`12h`), `0.01` (`6h`) | `models/xvitalgnn_{12h,6h}_calibrator.pkl` (**Production Active**) |
| **Hybrid Ensemble (XGBoost & LightGBM)** | `src/hybrid_ensemble.py` (`HybridEnsembleClassifier`) | 128-d GNN embedding + 10 demographic/extreme-vital features -> GBDT | `[B, 138]` float32 matrix | 200 trees, depth 5 (`spw=45.27`/`86.57`) | Val-swept `{high_acc, balanced, high_sens}` | `models/hybrid_{xgboost,lightgbm}_{12h,6h}.pkl` (**Offline Experimental; Invalidated by `ICULOS` Artifact**) |
| **Clinical Baseline (LogReg)** | Phase Q (sklearn) + `src/baselines.py` | `StandardScaler` + `LogisticRegression(class_weight='balanced')` | `[B, 49]` summary vector (`7 vitals x 7 stats`) | `~50` | `0.40` | `models/baselines/clinical_logistic_regression.pkl` |
| **LSTM Sequence Model** | `src/baselines.py` (`LSTMSequenceModel`) | 2-layer LSTM over temporal sequence | `(B, 12, 14)` (`7` scaled vitals + `7` masks) | `53,825` | `0.31` | `models/baselines/lstm.pt` |
| **GRU Sequence Model** | `src/baselines.py` (`GRUSequenceModel`) | 2-layer GRU over temporal sequence | `(B, 12, 14)` (`7` scaled vitals + `7` masks) | `40,385` | `0.31` | `models/baselines/gru.pt` |
| **Homogeneous GCN** | `src/baselines.py` (`HomogeneousGCN`) | 2-layer `GCNConv` collapsing all relations | `[B*84, 11]` nodes, undirected edges | `13,249` | `0.35` | `models/baselines/gcn.pt` |
| **Single-Relation RGCN** | `src/baselines.py` (`SingleRelationRGCN`) & `src/ablations.py` | 2-layer `RGCNConv` with `num_relations=1` (shared Baseline #5 & Ablation #4) | `[B*84, 11]` nodes, unified relation | `18,049` | `0.36` | `models/baselines/single_relation_rgcn.pt` |
| **Structural & Feature Ablations** | `src/ablations.py` (`AblationXVitalGNN`) | Parameterized `full`, `no_temporal`, `no_cross_vital`, `single_relation`, and 10-d (`in_channels=10`) variants | `[B*84, 11]` or `[B*84, 10]` | Varies | `0.35`–`0.39` | **4 checkpoints missing** (only metrics CSV/JSON remain) |

---

## 3. Exact Mathematical & Algorithmic Formulations

### 3.1 Preprocessing, Imputation & Missingness-Aware Delta (`src/temporal_features.py`)

Given an observation window matrix $X_{\text{raw}} \in (\mathbb{R} \cup \{\text{NaN}\})^{W \times 7}$ for $W \in \{6, 12\}$ and 7 vitals `[HR, O2Sat, Temp, SBP, MAP, DBP, Resp]`:

1. **Observation Mask:**
   $$M_{t,v} = \mathbb{I}[\neg\text{isnan}(X_{\text{raw}}[t, v])] \in \{0, 1\}, \quad t \in \{0, \dots, W-1\}, \; v \in \{0, \dots, 6\}$$
2. **Hierarchical Imputation:** Causal forward-fill within window followed by **intra-window backward-fill** (minor non-causality), then training-median fill (`train_stats['medians']`):
   - Training fallback constants (`src/inference.py:88-90`): `means = [84.52, 97.30, 37.01, 120.70, 78.63, 59.82, 18.56]`, `stds = [16.84, 2.87, 0.78, 21.37, 14.91, 12.36, 5.31]`, `medians = [83.50, 98.00, 37.00, 118.00, 77.00, 58.00, 18.00]`.
3. **Z-Score Normalization:**
   $$Z_{t,v} = \frac{X_{\text{imp}}[t,v] - \mu_v}{\sigma_v}$$
4. **Missingness-Aware First-Order Temporal Delta (`compute_missingness_aware_deltas`):**
   $$\Delta_{t,v} = \begin{cases} Z_{t,v} - Z_{t-1,v}, & \text{if } t \ge 1 \text{ and } M_{t,v} = 1 \text{ and } M_{t-1,v} = 1 \\ 0, & \text{otherwise} \end{cases}$$

### 3.2 Spatio-Temporal Graph Construction (`src/graph_builder.py`, `src/inference_6h.py`)

Each window becomes a graph $G = (\mathcal{V}, \mathcal{E}_0 \cup \mathcal{E}_1)$ with $N = 7W$ nodes ($84$ for 12h; $42$ for 6h), indexed $i(t,v) = 7t + v$:

- **Node Feature Vector** $x_{t,v} \in \mathbb{R}^{11}$:
  $$x_{t,v} = \left[\, Z_{t,v}, \; M_{t,v}, \; \frac{t}{W-1}, \; \Delta_{t,v}, \; \mathbf{e}_v \in \{0,1\}^7 \,\right]$$
- **Relation 0 (Temporal Edges $\mathcal{E}_0$):** Undirected transitions connecting consecutive hours of the same vital $(t,v) \leftrightarrow (t+1,v)$:
  - 12h ($W=12$): $7 \times 11 = 77$ undirected ($154$ directed).
  - 6h ($W=6$): $7 \times 5 = 35$ undirected ($70$ directed).
- **Relation 1 (Cross-Vital Edges $\mathcal{E}_1$):** Complete within-hour clique $K_7$ over all vital pairs $(t,v_1) \leftrightarrow (t,v_2)$ ($v_1 < v_2$):
  - 12h ($W=12$): $12 \times \binom{7}{2} = 252$ undirected ($504$ directed).
  - 6h ($W=6$): $6 \times 21 = 126$ undirected ($252$ directed).
- **Total Directed Edges:** $658$ (12h) / $322$ (6h).

### 3.3 Forward Pass & Tensor Shape Progression (`src/model.py`)

For a mini-batch of $B$ graphs (`x: [B*N, 11]`, `edge_index: [2, B*E]`, `edge_type: [B*E]`):

1. **R-GCN Layer $l \in \{1, 2\}$ (`RGCNConv` with $R = 2$ relations, no basis decomposition):**
   $$h_i^{(l)} = \text{Dropout}_{0.30}\!\left(\text{ReLU}\!\left(W_0^{(l)} h_i^{(l-1)} + \sum_{r \in \{0,1\}} \sum_{j \in \mathcal{N}_r(i)} \frac{1}{|\mathcal{N}_r(i)|} W_r^{(l)} h_j^{(l-1)}\right)\right)$$
   - Layer 1: `[B*N, 11]` -> `[B*N, 64]`
   - Layer 2: `[B*N, 64]` -> `[B*N, 64]`
2. **Dual Graph Readout:**
   $$g = \left[\frac{1}{N}\sum_{i=1}^{N} h_i^{(2)} \;\middle\|\; \max_{i=1..N} h_i^{(2)}\right] \in \mathbb{R}^{B \times 128}$$
3. **Classification Head & Raw Logit:**
   $$z = W_2 \, \text{Dropout}_{0.30}\!\left(\text{ReLU}(W_1 g + b_1)\right) + b_2 \in \mathbb{R}^{B}, \quad \hat{p}_{\text{raw}} = \sigma(z)$$

### 3.4 Focal Loss Function (`src/losses.py`)

Defined to handle ~2.1%–2.2% positive window prevalence (`alpha = 0.90`, `gamma = 1.0`):

$$\mathcal{L}_{\text{Focal}}(z, y) = \frac{1}{B}\sum_{b=1}^{B} \alpha_b (1 - p_{t,b})^{\gamma} \, \text{BCEWithLogits}(z_b, y_b)$$

where $p_{t,b} = y_b \sigma(z_b) + (1 - y_b)(1 - \sigma(z_b))$ and $\alpha_b = \alpha$ if $y_b=1$ else $(1-\alpha)$.

### 3.5 Platt Probability Calibration (`src/calibration.py`)

A logistic sigmoid mapping is applied directly to raw logit $z$ (or inverse-sigmoid of $\hat{p}_{\text{raw}}$):

$$\hat{p}_{\text{cal}}(z) = \sigma(w z + c)$$

- **12h Calibrator (`models/xvitalgnn_12h_calibrator.pkl`):** $w = 3.5305, \; c = -1.9111$, operating threshold $0.02$.
- **6h Calibrator (`models/xvitalgnn_6h_calibrator.pkl`):** $w = 4.5950, \; c = -0.8032$, operating threshold $0.01$.
*(Note: Because Platt scaling is strictly monotonic, AUROC is invariant; Brier score and ECE are reshaped.)*

### 3.6 Offline Hybrid 138-d Fusion (`src/hybrid_ensemble.py:318-336`)

Concatenates frozen GNN graph embedding $g \in \mathbb{R}^{128}$ with 10 auxiliary tabular scalars ($x_{\text{hyb}} = [g \,\|\, x_{\text{aux}}] \in \mathbb{R}^{138}$):

| Index | Feature Name | Formula (Fallback on Missing) | Risk / Audit Impact |
| :---: | :--- | :--- | :--- |
| `0..127` | `gnn_emb_0..127` | $g$ from frozen M2 `TemporalDynamicsXVitalGNN` | Weak discriminator alone (XGB Test AUROC `0.7408`) |
| `128` | `demo_age_norm` | $\text{Age} / 100.0$ (`60.0`) | Clean demographic scalar |
| `129` | `demo_gender` | Binary `Gender` (`0.5`) | Clean demographic scalar |
| `130` | `demo_unit1_micu` | Binary `Unit1` (`0.0`) | Clean unit indicator |
| `131` | `demo_unit2_sicu` | Binary `Unit2` (`0.0`) | Clean unit indicator |
| `132` | **`demo_iculos_norm`** | $\min(\text{pred\_hour} / 100.0, 1.0)$ (`lookback`) | **Sampling artifact leak:** POS mean `72.88h` vs NEG mean `25.95h` |
| `133..137` | `stat_{hr_max, map_min, temp_max, resp_max, o2_min}` | Linear scaling `[hr/150, map/120, (temp-35)/5, resp/40, o2/100]` | Window extreme vital stats |

### 3.7 Explainable AI & Observed Edge Bug (`src/explainability.py:48-109`)

- **Integrated Gradients (Lines 48–73):** Uses **all-zero tensor baseline** $x_0 = \mathbf{0}^{N \times 11}$ (NOT population medians as claimed in the manuscript) and **uniform 20-step trapezoid Grid** $\alpha \in \text{linspace}(0, 1, 20)$ (NOT 30-point Gauss-Legendre) differentiating $S = \hat{p}_{\text{raw}}$ (if predicted High Risk) or $1 - \hat{p}_{\text{raw}}$ (if Low Risk):
  - Node importance: normalized L2 norm across the 11 channel attributions $\text{Attr}_{t,v}$ per node.
  - Feature importance: mean absolute attribution $|\text{Attr}|$ normalized to sum to `1.0`.
- **Edge Importance Bug (Lines 76–109):** Defines `edge_mask = nn.Parameter(torch.ones(num_edges) * 0.5)` and computes `m = torch.sigmoid(edge_mask)`, then executes `model.convs[0](x, edge_index, edge_type)` and `model.convs[1](h1, edge_index, edge_type)` **without multiplying edge messages by `m`**. Because `m` only appears in the symmetric penalty `mask_loss`, every directed edge receives identical gradients on all 25 Adam steps, returning constant `1/658 = 0.001520` (`0.0030` undirected) for every sample.

