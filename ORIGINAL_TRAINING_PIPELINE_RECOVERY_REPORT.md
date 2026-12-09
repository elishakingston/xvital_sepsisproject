# X-VitalGNN — Original Training Pipeline Recovery Report

**Report Date:** 2026-12-09  
**Project Root:** `C:\Users\srikr\OneDrive\Desktop\project`  
**GitHub Remote:** `https://github.com/elishakingston/xvital_sepsisproject.git` (`main`, `public`)  
**Companion Manifest:** [`ORIGINAL_TRAINING_PIPELINE_MANIFEST.md`](ORIGINAL_TRAINING_PIPELINE_MANIFEST.md)  

---

## 1. Executive Summary

Forensic recovery across local workspaces, archives, and Antigravity IDE execution history located the **complete previously missing training, tuning, calibration, bootstrap, baseline, and ablation runners** that generated all core **X-VitalGNN** checkpoints and metrics in `models/` and `results/`, plus an earlier **Era 1 (`GATv2Conv`) macOS prototype** (`ragulsem1`).

A total of **102 files** (**`5,276,636` bytes** local / **`5,275,776` bytes** Git LF-normalized) were recovered without alteration into [`original_training_pipeline/`](original_training_pipeline/), verified byte-for-byte (`100%` SHA-256 parity, **`0` secrets**), documented in [`ORIGINAL_TRAINING_PIPELINE_MANIFEST.md`](ORIGINAL_TRAINING_PIPELINE_MANIFEST.md), and uploaded to GitHub on `main` (commit `4e693bab1fd0a86bc36e63c798fa640af6f7b7e2`, `240` total remote blobs verified).

The recovery resolves three major mysteries from earlier audits:
1. Why `src/training.py` early-stopped on `val_auroc` while saved PNG training curves stopped on `val_auprc` — `models/xvitalgnn_final.pt` and `models/xvitalgnn_6h_final.pt` were trained by external scratch runners `run_final_training.py` and `train_6h_final.py`, not `src/training.py`.
2. Why `README.md` reported paired patient-level bootstrap difference CIs missing from `baseline_comparison.json` — `run_phase_q_experiments.py` computed and printed them directly to stdout (`task-1600.log`), and intentionally trained the 4 ablation variants purely in memory without calling `torch.save`.
3. Why `conference_paper_manuscript.md` referenced `GAT`-era concepts and unbacked `Random Forest` / `Standalone XGBoost` baselines — an earlier August 3–5 codebase (`ragulsem1`) genuinely implemented `GATv2Conv`, whereas **`Random Forest` and `Standalone XGBoost` never existed in any Era 1, Era 2, or Era 3 code or log (`BASELINE_HITS = 0`)**.

---

## 2. Search Locations

Searched specifically for X-VitalGNN, sepsis prediction, RGCN/GATv2, PhysioNet, calibration, bootstrap, and ablation artifacts (excluding unrelated personal files and credentials):

| Location Searched | Findings |
| :--- | :--- |
| **`C:\Users\srikr\.gemini\antigravity-ide\brain\a0518a8e-92fe-47b3-be8b-e52423f83bae\`** (`scratch/`, `.system_generated/tasks/`, docs) | **Primary Era 2/3 Recovery Source:** Found **57/57** original scratch runner & notebook scripts (incl. `run_final_training.py`, `train_6h_final.py`, `run_phase_o_calibration.py`, `run_phase_p_bootstrap.py`, `run_phase_q_experiments.py`), **`110` task execution logs**, `implementation_plan.md`, and `walkthrough.md`. |
| **`C:\Users\srikr\Downloads\ragulsem1\ragulsem1\X-VitalGNN\`** & **`ragulsem1.zip`** | **Primary Era 1 (`v1 GATv2Conv`) Source:** Found `src/{dataset, preprocess, graph_builder, model, train}.py`, `fast_build_patient_graphs.py`, `notebooks/{01_EDA, 02_Graph_Verification}.ipynb`, `models/xvitalgnn_best.pt` (`1,736,485 B`), non-patient JSON/PNGs, plus `486,333` excluded patient graph `.pt`/`.parquet` files. |
| **`C:\Users\srikr\.gemini\antigravity\conversations\*.db`** | Audited metadata & step payloads (`a0518a8e...db`, `62996186...db`, `5cc23f13...db`, `86312978...db`), linking every workspace script/command chronologically. |
| **`C:\Users\srikr\Downloads\archive\`** & **`archive.zip`** | Consolidated `Dataset.csv` (`54,525,952 B`, SHA-256 `af7f8236de8ebb21...` identical to `project/Dataset.csv`); excluded as restricted PhysioNet clinical data. |
| **`C:\Users\srikr\OneDrive\Desktop\`** & **`Downloads\`** Docs | Found authored slides/manuscripts (`X_VitalGNN_main_pdf.pdf` `434,582 B`, `X_VitalGNN_Sri_Ragul_Revised.docx` `2,463,405 B`, `ragulproj.pptx` `21,661,417 B`); left external due to institutional emails/binary size. |
| **`C:\Users\srikr\OneDrive\Desktop\project\`**, **`X-VitalGNN_Backups\`**, `Documents/`, `OneDrive/`, `Temp/`, Jupyter dirs | Confirmed existing repo (`src/`, `scripts/`, `backend/`, `frontend/`, `configs/`, `models/`, `results/`, `figures/`, `audit_reports/`) intact; no separate Jupyter `.ipynb_checkpoints` or `Temp` training files found. |

---

## 3. Total Recovered Files

- **Files Organized inside `original_training_pipeline/`:** **`102` files** across all **14** subdirectories:
  - `57` recovered Era 2 Python scripts from `a0518a8e/scratch/` (100% of scratch scripts present on disk)
  - `15` authentic stdout training/evaluation task logs (`task-*.log`)
  - `2` Era 3 brain docs (`implementation_plan.md`, `walkthrough.md`)
  - `20` safe Era 1 (`v1_ragulsem1`) source scripts, notebooks, `xvitalgnn_best.pt`, config, docs & aggregate results
  - `8` verbatim snapshot copies of existing Era 3 repo files (`hybrid_ensemble.py`, `train_hybrid_ensemble.py`, `test_hybrid_ensemble.py`, `generate_paper_figures.py`, `config.py`, `model_config.yaml`, `requirements.txt`, `backend/requirements.txt`)
- **Plus Documentation Deliverables Added:** [`ORIGINAL_TRAINING_PIPELINE_MANIFEST.md`](ORIGINAL_TRAINING_PIPELINE_MANIFEST.md) and `ORIGINAL_TRAINING_PIPELINE_RECOVERY_REPORT.md` (`104` new files total across the recovery commits).

---

## 4. Total Recovered Size

- **Local Bytes Copied (`original_training_pipeline/`):** **`5,276,636` bytes** (~`5.03 MiB`), `100%` SHA-256 verified against sources.
- **GitHub Remote Blob Size (`original_training_pipeline/`):** **`5,275,776` bytes** across `102` blobs (LF-normalized).
- **Largest Single Recovered File:** `original_training_pipeline/model_training/v1_ragulsem1/xvitalgnn_best.pt` (`1,736,485 B` / ~`1.66 MiB`), cleanly below GitHub's `50 MB` / `100 MB` thresholds (no Git LFS required).

---

## 5. Original Training Scripts Recovered

| Script (`original_training_pipeline/...`) | Original Date | Era | Provenance & Purpose |
| :--- | :---: | :--- | :--- |
| `model_training/a0518a8e/run_final_training.py` (`18,007 B`) | 2026-08-20 14:50 | Era 2 | Exact 12h/84-node RGCN trainer selecting Best Epoch `10/20` on Validation **AUPRC** (`1255.93s`). |
| `model_training/a0518a8e/train_6h_final.py` (`37,802 B`) | 2026-08-21 09:06 | Era 2 | Exact self-contained 6h/42-node 9-config optimization search + final Ep `9/19` trainer (`76,666.52s`). |
| `calibration/a0518a8e/run_phase_o_calibration.py` (`31,019 B`) | 2026-08-22 11:49 | Era 2 | Exact Phase O Platt/Isotonic fitting script (`Validation` cohort `5,135` 12h / `11,102` 6h). |
| `evaluation/a0518a8e/run_phase_p_bootstrap.py` (`23,072 B`) | 2026-08-22 11:53 | Era 2 | Exact Phase P `2,000`-replicate patient-cluster bootstrap runner (`Method 1` Test). |
| `ablation/a0518a8e/run_phase_q_experiments.py` (`36,699 B`) | 2026-08-22 12:00 | Era 2 | Exact Phase Q trainer for 5 baselines, 4 in-memory ablations, and paired bootstrap diffs. |
| `explainability/a0518a8e/run_phase_j.py` (`10,873 B`) | 2026-08-20 15:19 | Era 2 | Original 12h Integrated Gradients cohort explainer (`results/explainability_summary.json`). |
| `hybrid_training/v2_project/{train_hybrid_ensemble.py, hybrid_ensemble.py}` | 2026-08-24 15:39 | Era 3 | Verbatim snapshots of repo-native 138-d XGBoost/LightGBM ensemble pipeline. |
| `model_training/v1_ragulsem1/{train.py, model.py}` + `graph_construction/.../fast_build_patient_graphs.py` | 2026-08-03–04 | Era 1 | Early `GATv2Conv` full-patient `.parquet`/`.pt` graph builder & trainer. |
| **Plus 49 supporting Era 2 scripts:** Data audit, preprocessing/window checks, GAT attention test (`test_attention_gnn.py`), exploratory tuning (`fast_experiments.py`, `run_step9_experiments.py`), threshold sweeps, XAI tests, API/live checks, and 20 `X-VitalGNN.ipynb` generators. | 2026-08-19–22 | Era 2 | Full chronological development lineage preserved unmodified. |

---

## 6. Model and Checkpoint Mapping

| Checkpoint (`models/` or Recovered) | Generating Script | Logged Execution Evidence | Verified Metric Summary |
| :--- | :--- | :--- | :--- |
| `models/xvitalgnn_final.pt` (`97,029 B`) | `model_training/a0518a8e/run_final_training.py` | `task_logs/task-570.log` | Method 2 Test (`N=5,184`): AUROC `0.7517`, AUPRC `0.0652`, thresh `0.36`, Ep `10/20` (`1255.93s`). |
| `models/xvitalgnn_6h_final.pt` (`97,077 B`) | `model_training/a0518a8e/train_6h_final.py` | `task_logs/task-693.log` | Method 2 Test (`N=11,112`): AUROC `0.7057`, AUPRC `0.0376`, thresh `0.30`, Ep `9/19` (`76,666.52s`). |
| `models/xvitalgnn_{12h,6h}_calibrator.pkl` | `calibration/a0518a8e/run_phase_o_calibration.py` | `task_logs/task-1107.log` | Platt Scaling on M1 Val (`0.02` 12h, `0.01` 6h; `69.1%` 12h overlap w/ M2 Train). |
| `models/baselines/{clinical_logistic_regression.pkl, lstm.pt, gru.pt, gcn.pt, single_relation_rgcn.pt}` | `ablation/a0518a8e/run_phase_q_experiments.py` | `task_logs/task-1600.log` | Phase Q baselines trained on Method 1 Train (`N=24,153`), tested on `5,107`. |
| `models/hybrid_{xgboost,lightgbm}_{12h,6h}.pkl` | `scripts/train_hybrid_ensemble.py` (`hybrid_training/...`) | `task_logs/task-3085.log` | Offline GBDT ensembles (`0.9705` AUROC 12h XGB driven by `demo_iculos_norm` artifact). |
| `original_training_pipeline/model_training/v1_ragulsem1/xvitalgnn_best.pt` (`1,736,485 B`) | `model_training/v1_ragulsem1/train.py` | `v1_ragulsem1/training_history.json` | Early `GATv2Conv` Ep 4 Val AUROC `0.6351`, Val F1 `0.1007` (40-node sliding window). |
| *4 Ablation variants (`No Temporal`, `No Cross-Vital`, `No Delta`, `No Mask`)* | `ablation/a0518a8e/run_phase_q_experiments.py` (`L457-545`) | `task_logs/task-1600.log` | Trained in-memory (`10` epochs); **no `.pt` files saved by original script**. |

---

## 7. Experimental Artifacts Recovered

- **15 Verbatim Stdout Execution Logs** (`original_training_pipeline/experimental_evidence/task_logs/`): Preserves epoch-by-epoch training progression, hyperparameter optimization trials (`train_6h_final.py`), calibration metrics (`task-1107.log`), bootstrap summaries (`task-1172.log`), **paired bootstrap difference 95% CIs (`task-1600.log`)**, Phase R/S runs (`task-2385.log`, `task-2530.log`), and Hybrid run (`task-3085.log`).
- **8 Era 1 Aggregate Results & EDA Plots** (`experimental_evidence/v1_ragulsem1/`): `training_history.json`, `graph_summary.json`, `graph_verification_summary.json`, `preprocessing_summary.json`, `graph_visualization.png`, `EDA_correlation_matrix.png`, `EDA_missing_values.png`, `EDA_sepsis_distribution.png`.
- **2 Era 1 Jupyter Notebooks** (`notebooks/v1_ragulsem1/{01_EDA.ipynb, 02_Graph_Verification.ipynb}`) + **20 Notebook Generator Scripts** (`notebooks/a0518a8e_generators/`).
- **2 Era 3 Architectural Docs** (`documentation/a0518a8e/{implementation_plan.md, walkthrough.md}`) + **1 Era 1 README**.

---

## 8. Missing Components

Even after exhaustive recovery across the laptop, the following remain absent or missing from disk:
1. **Upstream Raw-`.psv`-to-`Dataset.csv` Script & Era 1 Raw Folders (`training_setA`, `training_setB`):** `project/Dataset.csv` matches `Downloads/archive/Dataset.csv` (`af7f8236de8ebb21...`) directly; no local script generated `Dataset.csv`.
2. **Manuscript Baselines (`Random Forest`, `Standalone XGBoost`, `Demographic-Only XGBoost`):** Confirmed **`0` occurrences (`BASELINE_HITS: 0`)** across all Era 1, Era 2, and Era 3 files (`conference_paper_manuscript.md` Table 5.1/5.3 claims and `fig3` curves remain unbacked).
3. **Saved `.pt` Checkpoints for 4 Phase Q Ablation Models:** `run_phase_q_experiments.py` omitted `torch.save` for ablations B, C, E, and F.
4. **Era 1 Patient-Level Splits / `.parquet` / `graphs/` `.pt` Files on GitHub:** Intentionally excluded (`486,333` graphs, `patient_labels_cache.json`, individual patient trace PNGs) to protect clinical data restrictions and storage.

---

## 9. Reproducibility Assessment

- **Code Completeness:** **HIGHLY REPRODUCIBLE AT CODE LEVEL** for existing checkpoints — with `run_final_training.py`, `train_6h_final.py`, `run_phase_o_calibration.py`, `run_phase_p_bootstrap.py`, `run_phase_q_experiments.py`, `src/explainability_validation.py`, `src/robustness.py`, and `scripts/train_hybrid_ensemble.py` all recovered intact.
- **Standalone Execution Caveats:**
  - Paths in Era 2 scratch scripts default to `PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"` (Windows path; adjust when running from nested `original_training_pipeline/` or non-Windows hosts).
  - Running training/phase scripts directly overwrites existing `models/` and `results/` files; execute inside an isolated output/branch before journal re-experiments.
  - Era 1 scripts (`v1_ragulsem1`) expect `data/raw/*.psv`, `data/processed/*.parquet`, and `data/patient_graphs/*.pt` which are absent/excluded.

---

## 10. GitHub Upload Status

- **Repository URL:** `https://github.com/elishakingston/xvital_sepsisproject.git`
- **Visibility:** `public` (retained unchanged per explicit authorization)
- **Status:** **UPLOADED & VERIFIED** on `main` (pushed cleanly without force-push; restricted datasets, caches, `patient_labels_cache.json`, individual patient PNGs, and author `.docx`/`.pptx`/`.pdf` binaries excluded).
- **Remote Verification (`gh api ... git/trees/main?recursive=1`):** Verified commit `4e693bab1fd0a86bc36e63c798fa640af6f7b7e2` pushed `102` `original_training_pipeline/` blobs (`5,275,776 B`) + `ORIGINAL_TRAINING_PIPELINE_MANIFEST.md` cleanly (`240` remote blobs total, `15,348,365 B`, `TRUNCATED: False`), followed by commit/push of this `ORIGINAL_TRAINING_PIPELINE_RECOVERY_REPORT.md` (verify final `HEAD` hash via `git rev-parse HEAD`).

---

## 11. Latest Commit Hash

- **Recovered Pipeline & Manifest Commit:** `4e693bab1fd0a86bc36e63c798fa640af6f7b7e2` (`research: recover original X-VitalGNN training pipeline and experimental artifacts`, `103 files changed`)
- **Final Report Commit (follow-up on `main`):** Immediately follows `4e693ba` upon committing & pushing `ORIGINAL_TRAINING_PIPELINE_RECOVERY_REPORT.md` (`241` total remote blobs on `main`; exact latest SHA verified in command output upon push).

---

## 12. Remaining Journal Research Blockers

Now that original training scripts are preserved verbatim, **journal publication readiness still requires resolving these scientific and engineering blockers** (on a dedicated development branch, keeping this baseline untouched):
1. **Unify Patient-Level Split (`Method 2 -> Method 1`):** Retrain 12h & 6h RGCN checkpoints strictly on `split_patient_cohort` Training patients (`9,839`) to eliminate the **`68.5%` Test / `69.1%` Validation patient overlap** between Method 2 checkpoints and Phases O–S.
2. **Eliminate Hybrid `demo_iculos_norm` Sampling Leak:** Replace stride-`W` from `ICULOS=0` control slicing with matched-time control sampling or continuous hourly rolling evaluation before evaluating GBDT fusion (which currently drops from `0.9705` -> `0.7654` AUROC without `demo_iculos_norm`).
3. **Repair Edge Mask Attribution (`src/explainability.py:76-109`):** Pass learned sigmoid edge mask weights `m` into `RGCNConv` propagation (currently returning flat `0.0030` uniform undirected scores).
4. **Fix Robustness Cohort & AUPRC Calculation (`src/robustness.py`):** Evaluate missingness & subgroup stress tests on **held-out Test** using `average_precision_score` rather than Validation set + trapezoidal `auc(recall, precision)`.
5. **Re-Run & Save True Baselines / Ablations + Non-Synthetic Figures:** Implement true `Random Forest` and `Standalone XGBoost` comparisons, persist all 6 ablation checkpoints, fix `12h` vs `6h` **lookback** terminology (`PREDICTION_HORIZON = 6`), include early-onset admissions (`<17h` / `<11h`), and replace synthetic `figures/fig3_roc_prc_curves.png` & `fig5_xai_attribution_heatmap.png`.
