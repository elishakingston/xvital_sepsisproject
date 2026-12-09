# X-VitalGNN Research Claims Verification & Contribution Audit

**Audit Date:** 2026-11-11  
**Workspace Root:** `c:\Users\srikr\OneDrive\Desktop\project`  
**Audited Documents & Visuals:** `conference_paper_manuscript.md`, `README.md`, `configs/model_config.yaml`, `X-VitalGNN.ipynb`, `figures/fig1..5.png`, `scripts/generate_paper_figures.py`.

---

## 1. IEEE Publication Readiness Verdict

> **VERDICT: NOT READY FOR PEER REVIEW OR PUBLICATION WITHOUT MAJOR RE-EXPERIMENTATION AND REWRITING.**  
> Three fatal scientific flaws prevent submitting `conference_paper_manuscript.md` as written:  
> 1. **Headline Hybrid GNN-XGBoost results (`98.55% Acc`, `0.9705 AUROC`, `30.03x Lift`) are driven primarily by an `ICULOS` stride-sampling artifact (`demo_iculos_norm`), NOT clinical representation learning** — removing `demo_iculos_norm` collapses Test AUROC from `0.9705` -> `0.7654` (`12h`) and `0.8935` -> `0.7245` (`6h`), while 1-feature `demo_iculos_norm` XGBoost alone achieves `0.9433` AUROC / `0.6381` AUPRC.  
> 2. **Multiple baseline benchmarks, numbers, XAI parameters, and paper figures in `conference_paper_manuscript.md` and `figures/` are fabricated, synthetic, or contradicted by repository code/CSVs** (`Random Forest`, `Standalone XGBoost`, `fig3`, `fig5`, Gauss-Legendre $M=30$ over population medians).  
> 3. **`68.5%` (`1,375/2,008`) of Method 1 12h Test patients were present in Method 2's RGCN training split**, invalidating Phases O, P, Q, R, S, and Hybrid 12h GNN evaluations as strictly held-out benchmarks.

---

## 2. Claim-by-Claim Cross-Verification (`conference_paper_manuscript.md` & `figures/`)

| Claim Area | Claimed in Manuscript / Figures | Observed Reality in Code & Artifacts | Verdict |
| :--- | :--- | :--- | :--- |
| **Headline Hybrid XGBoost 12h Performance** | `98.55% Acc`, `0.9705 AUROC`, `0.6293 AUPRC`, `30.03x Lift`, `TP=63, TN=4970, FP=30, FN=44` (`manuscript.md:143`) | Numbers match `results/hybrid_ensemble_results.json` (`HYBRID-12H-XGB-ACC`), **but are scientifically invalidated**: control stride sampling concentrates negatives at early hours (`63.58% %12==0`, mean `25.95h`) while positives sit at late onsets (`9.35% %12==0`, mean `72.88h`). Without `demo_iculos_norm`, Hybrid collapses to **`0.7654 AUROC / 0.0713 AUPRC`**. | **Numbers Authentic / Claim Invalidated** |
| **Baseline: Logistic Regression** | `89.20% Acc`, `45.10% Sens`, `89.80% Spec`, `0.7120 AUROC`, `0.0480 AUPRC` (`manuscript.md:139`) | Contradicts `models/baselines/clinical_logistic_regression.pkl` and `results/baseline_comparison.csv`, which record `51.01% Acc`, `75.70% Sens`, `50.48% Spec`, `0.6929 AUROC`, `0.0459 AUPRC`. | **Contradicted** |
| **Baseline: Random Forest** | `91.40% Acc`, `52.30% Sens`, `92.10% Spec`, `0.7480 AUROC`, `0.0610 AUPRC` (`manuscript.md:140`, `fig3`) | Zero `RandomForest` import, class, script, or checkpoint exists anywhere in repository. | **Fabricated / Not Found** |
| **Baseline: Standalone XGBoost** | `94.10% Acc`, `61.20% Sens`, `94.70% Spec`, `0.7950 AUROC`, `0.0820 AUPRC` (`manuscript.md:141`, `fig3`) | Zero standalone 12h XGBoost baseline script or checkpoint exists in workspace. | **Fabricated / Not Found** |
| **Ablation: Demographic Features Only** | `91.20% Acc`, `0.7210 AUROC`, `0.0540 AUPRC` (`manuscript.md:178`) | Not found in code. Actual XGBoost on the 10 demo/stat features gets **`0.9666 AUROC / 0.6365 AUPRC`** (driven by `ICULOS`); XGBoost on the 9 non-`ICULOS` demo/vital features gets **`0.6247 AUROC / 0.0300 AUPRC`**. | **Unbacked & Contradicted** |
| **Standalone RGCN Benchmark Cited in Manuscript** | `62.87% Acc`, `78.43% Sens`, `62.54% Spec`, `0.7629 AUROC` (`manuscript.md:142`) | Mixes/misstates Phase P calibrated test (`62.87% Acc`, **`77.57% Sens`**, **`62.56% Spec`**, `0.7629 AUROC`), Phase Q raw (`60.94% Acc`, `77.57% Sens`, `60.58% Spec`, `0.7628 AUROC`), and un-leaked M2 Test (`60.28% Acc`, `78.76% Sens`, `59.87% Spec`, `0.7517 AUROC`). | **Inconsistent / Conflated** |
| **138-d Hybrid Embedding Contribution** | Claims non-linear GNN + XGBoost fusion adds major predictive power over demographics alone | 128-d GNN embeddings alone trained w/ XGBoost get **`0.7408 AUROC / 0.0638 AUPRC`** (worse than standalone GNN `0.7628`). The +`0.20` AUROC jump comes entirely from adding `demo_iculos_norm`. | **False / Unsupported** |
| **Integrated Gradients Reference & Quadrature** | Claims 30-point Gauss-Legendre quadrature (`M=30`) over population median reference baselines | `src/explainability.py:48-63` implements uniform 20-step trapezoid interpolation (`steps=20`, `np.linspace(0, 1, 20)`) over an **all-zero** tensor (`torch.zeros_like(x)`). | **Contradicted by Code** |
| **6h vs 12h Prediction Horizons** | Framed as dual 6h vs 12h advance warning models (`fig2` labels `T-5h..T-0h`) | `src/config.py:21-22`, `src/temporal_features.py`, and `src/inference_6h.py` show **both** predict strictly `T_onset - 6h` (`PREDICTION_HORIZON = 6`). Only lookback width (`12h` vs `6h`) differs. | **Misleading / Inaccurate** |
| **Manuscript `fig3_roc_prc_curves.png` & `fig5_xai_attribution_heatmap.png`** | Visual comparison of model ROC/PR curves and spatio-temporal XAI attribution | Generated offline by `scripts/generate_paper_figures.py` using parametric power-law formulas (`1-(1-fpr)**(1/0.03)`), nonexistent baselines (`fig3`), and `np.random.seed(42)` + manual surges (`Heart Rate #1` vs actual `#1` Missingness Mask `37.54%`) (`fig5`). | **Synthetic / Fabricated Visuals** |
| **Manuscript `fig1` & `fig2`** | Architecture flowchart & 42-node topology schematic | `fig1` clips rightmost box edge; `fig2` labels wrong `T-5h..T-0h` window and draws planar vertical lines for Relation 1 instead of complete `K_7` cliques. | **Defective Schematic / Layout** |

---

## 3. Verification of `README.md`, `configs/model_config.yaml` & `X-VitalGNN.ipynb`

`README.md` (written Aug 22, pre-Hybrid) and `configs/model_config.yaml` are substantially more faithful to the standalone RGCN artifacts than `conference_paper_manuscript.md`, yet contain specific verified discrepancies:

| Item | Documented in `README.md` / `model_config.yaml` | Verified Ground Truth in JSON / Code | Classification |
| :--- | :--- | :--- | :--- |
| **Phase P 12h AUPRC Lift 95% CI** | `[2.45, 5.34]` (`README.md`, `configs/model_config.yaml`) | `results/12h_bootstrap_results.json` & `results/bootstrap_comparison.json` record **`[2.5823, 5.3110]`** (mean `3.4809`). | **Minor Numeric Mismatch** |
| **Phase P 6h AUPRC Lift 95% CI** | `[2.09, 4.83]` (`README.md`, `configs/model_config.yaml`) | `results/6h_bootstrap_results.json` & `bootstrap_comparison.json` record **`[2.2336, 4.8488]`** (mean `2.9387`). | **Minor Numeric Mismatch** |
| **Paired Bootstrap Difference 95% CIs (`README.md:251-255`, `yaml:167-171`)** | Reports `paired_bootstrap_differences_95ci` between X-VitalGNN and GRU/LSTM/LogReg/GCN/Single-Rel RGCN | Absent from `results/baseline_comparison.json`, `results/bootstrap_comparison.json`, and every Python script in `src/` & `backend/`. | **Unverified / Missing Backing Artifact** |
| **Phase S Robustness Dataset Split & AUPRC Metric** | Presented alongside held-out test narratives in `README.md` | `src/robustness.py` runs strictly on **Validation** (`N=5,135` / `11,102`, `69.1%` 12h overlap w/ M2 train) and uses trapezoidal `auc(recall, precision)` inflating 0%-miss AUPRC to `0.1328` / `0.0822`. | **Misleading Metric & Cohort Framing** |
| **Method 1 vs Method 2 Isolation Claims** | Claims held-out patient-level isolation across Phases O–S | Phases O–S load Method 2 RGCN checkpoints (`xvitalgnn_*.pt`) onto Method 1 splits, leaking `68.5%` of Test & `69.1%` of Val patients from 12h M2 Train. | **Refuted by Empirical Split Audit** |
| **Edge Importance Interpretability** | Presents Phase R XAI as full spatio-temporal explanation suite | Edge Mask module (`src/explainability.py:76-109`) outputs constant `0.0030` across all edges due to disconnected `m` tensor (`max abs diff = 0.0`). | **Broken Component Undisclosed** |
| **`X-VitalGNN.ipynb` Reproducibility** | Presents notebook as unified demo/execution entry point | All 17 cells have `execution_count=None` (static), implement Method 2 leakage-prone split ordering, and fail Cell 6 under PyTorch `>= 2.6` due to missing `weights_only=False`. | **Unexecuted / Outdated** |

---

## 4. Metric Discrepancy Resolution Table

Why do multiple numbers appear across repository files for "X-VitalGNN 12h" and "6h"?

| Metric Source | Model & Calibration | Evaluation Cohort (`N` / `Pos`) | Overlap w/ M2 Train | Threshold | Acc | Sens | Spec | AUROC | AUPRC (Method) | Brier |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `results/final_metrics.json` | 12h RGCN Raw | Method 2 Test (`5,184` / `113`) | **0% (Clean)** | `0.36` | `0.6028` | `0.7876` | `0.5987` | **`0.7517`** | `0.0652` (AP) | Not rec. |
| `results/12h_bootstrap_results.json` (Phase P) | 12h RGCN Platt | Method 1 Test (`5,107` / `107`) | **68.5% Leaked** | `0.02` | `0.6287` | `0.7757` | `0.6256` | `0.7629` | `0.0729` (AP) | `0.0200` |
| Audit Clean Subset (`steps/190`) | 12h RGCN Raw | M1 Test minus M2 Train (`1,593` / `39`) | **0% (Clean)** | N/A | N/A | N/A | N/A | **`0.7544`** | N/A | N/A |
| `results/baseline_comparison.csv` (Phase Q) | 12h RGCN Raw | Method 1 Test (`5,107` / `107`) | **68.5% Leaked** | `0.36` | `0.6094` | `0.7757` | `0.6058` | `0.7628` | `0.0734` (AP) | `0.1230` |
| `results/missingness_robustness_12h.json` (Phase S) | 12h RGCN Platt (0% miss) | **Method 1 Val** (`5,135` / `120`) | **69.1% Leaked** | `0.02` | `0.6290` | `0.7833` | `0.6253` | `0.7920` | **`0.1328` (`auc()` bug)** | `0.0216` |
| `results/hybrid_ensemble_results.json` | 12h Hybrid XGB (`High-Acc`) | Method 1 Test (`5,107` / `107`) | **68.5% + `ICULOS` Leak** | `0.7979` | `0.9855` | `0.5888` | `0.9940` | `0.9705` | `0.6293` (AP) | `0.0193` |
| `results/6h_final_metrics.json` | 6h RGCN Raw | Method 2 Test (`11,112` / `128`) | **0% (Clean)** | `0.30` | `0.5957` | `0.7031` | `0.5944` | **`0.7057`** | `0.0376` (AP) | Not rec. |
| `results/6h_bootstrap_results.json` (Phase P) | 6h RGCN Platt | Method 1 Test (`11,095` / `121`) | `3.8%` Leaked | `0.01` | `0.6352` | `0.6942` | `0.6346` | `0.7235` | `0.0320` (AP) | `0.0107` |

**Honest Standalone Baseline Benchmark:** The cleanest un-leaked standalone discriminative capability supported by existing workspace checkpoints is **`0.7517` AUROC / `0.0652` AUPRC** (12h lookback, Method 2 Test `N=5,184`; corroborated by `0.7544` AUROC on the non-leaked Method 1 subset) and **`0.7057` AUROC / `0.0376` AUPRC** (6h lookback, Method 2 Test `N=11,112`) for predicting sepsis 6 hours before onset (`T_onset - 6h`).

---

## 5. Research Contribution & Novelty Matrix (Phase 18)

Classifications follow strictly the 4 standardized audit tiers: `1. Novel and supported by evidence`, `2. Implemented combination of existing techniques`, `3. Proposed but not demonstrated`, `4. Unsupported claim`.

| Contribution Claim | Evidence Summary | Standardized Classification |
| :--- | :--- | :--- |
| **Explicit Missingness Indicator + Missingness-Aware Temporal Delta Encoding Inside Bi-Relational PyG Vitals Graph** | Implemented and verified across `src/temporal_features.py` & `src/graph_builder.py` (`84` / `42` nodes, Rel 0 temporal + Rel 1 cross-vital); removing missingness mask (`PHASE-Q-ABL-6`) & temporal edges (`PHASE-Q-ABL-2`) drops test AUROC (`0.7628` -> `0.6727` and `0.6863`), though exact checkpoints are missing for 4 ablations and Reference RGCN had `68.5%` M2 overlap. | **`2. Implemented combination of existing techniques`** *(or `3.` pending Method-1 clean re-run)* |
| **Dual Lookback (12h & 6h) 2-Layer RGCN + Platt Calibration + Interactive FastAPI/Canvas Clinical Dashboard** | End-to-end implemented, verified by `test_phase_o/p/t.py` and `verify_server.py`, with working patient-level `2,000`-bootstrap calibration pipeline. | **`2. Implemented combination of existing techniques`** |
| **Hybrid RGCN-XGBoost Achieving `98.55%` Accuracy / `0.9705` AUROC / `30.03x` Lift via Non-Linear Representation Fusion** | Empirically falsified: removing `demo_iculos_norm` collapses AUROC to `0.7654` (`12h`) / `0.7245` (`6h`), while `demo_iculos_norm` alone achieves `0.9433` AUROC / `0.6381` AUPRC due to control stride sampling. | **`4. Unsupported claim`** |
| **Superiority Over Random Forest & Standalone XGBoost + Authentic ROC/PRC & IG Figures (`fig3`, `fig5`)** | Baselines do not exist in codebase; `fig3` uses parametric curves and `fig5` uses `np.random.seed(42)`. | **`4. Unsupported claim`** |
| **Edge-Level Causal / Relational Attribution via Learned RGCN Edge Mask Optimization** | `m = torch.sigmoid(edge_mask)` never propagates through `RGCNConv`, producing flat `0.0030` weights on every edge across every case. | **`3. Proposed but not demonstrated`** *(Implemented as broken code)* |
| **12-Hour Advance Sepsis Onset Prediction Horizon (`T_onset - 12h`)** | Code strictly uses `PREDICTION_HORIZON = 6` (`T_onset - 6h`) for both models; `12h` vs `6h` varies lookback history only. | **`4. Unsupported claim`** |
| **Reproducible Ablation Suite Across Missingness, Velocity, Cross-Vital, and Temporal Edges Without Checkpoints** | Library code & CSV results exist, but 4 checkpoints and the runner script are absent, and Reference RGCN uses a mismatched M2 split against M1-trained ablations. | **`3. Proposed but not demonstrated`** |
| **XVitalGAN / Generative Adversarial Network Components** | Zero GAN code anywhere in workspace. | **`4. Unsupported claim`** *(if inferred from alternate naming)* |

