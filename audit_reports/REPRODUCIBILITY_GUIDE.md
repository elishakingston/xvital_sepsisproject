# X-VitalGNN Reproducibility & Execution Audit Guide

**Audit Date:** 2026-11-11  
**Workspace Root:** `c:\Users\srikr\OneDrive\Desktop\project`

---

## 1. Reproducibility Executive Verdict

| Workflow Scope | Reproducibility Status | Limiting Factors |
| :--- | :--- | :--- |
| **Artifact Verification & SHA256 Check** | **Fully Reproducible** | All 13 `models/` artifacts and 63 `results/` files are present with deterministic behavior on inference/XAI. |
| **Production API & Web Dashboard Serving** | **Reproducible (Windows/Configured Env)** | `uvicorn backend.main:app` serves `/` and `/api/*`; `src/inference_6h.py:16` contains a hardcoded Windows path (only affects direct imports from `inference_6h.py` rather than `backend/main.py`, which imports from `src/inference.py`). |
| **Phase R (`explainability_validation.py`), Phase S (`robustness.py`) & Hybrid Training** | **Code-Runnable (Mutates Disk)** | Standalone runner scripts exist (`src/explainability_validation.py`, `src/robustness.py`, `scripts/train_hybrid_ensemble.py`), though Phase S evaluates Val rather than Test and Hybrid relies on the `demo_iculos_norm` sampling artifact. |
| **From-Scratch GNN Training (12h / 6h RGCN)** | **NOT Directly Reproducible** | Original training runner scripts are absent. `src/training.py` early-stops on `val_auroc`, contradicting saved `results/*training_curves.png` (which stopped at Ep 20 / Ep 19 via Best Val AUPRC at Ep 10 / Ep 9). |
| **Phases O (Calibration), P (Bootstrap), Q (Baselines & Ablations)** | **NOT Reproducible from Clean State** | Runner scripts for fitting calibrators, executing `2,000`-iteration bootstrap, and training baselines/ablations are missing. Four of six ablation checkpoints (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`) are absent. |
| **Manuscript Baseline Claims & Figures (`fig3`, `fig5`)** | **NOT Reproducible / Synthetic** | `Random Forest` and `Standalone XGBoost` do not exist; `fig3` and `fig5` are hardcoded/seeded synthetic visuals (`scripts/generate_paper_figures.py`). |

---

## 2. Verified Environment & Dependency Audit

### Observed Workspace Environment
Verified during forensic audit on **Windows**:
- `Python`: `3.14.6`
- `torch`: `2.13.0` (`CPU`-only execution observed; `RANDOM_SEED = 42` in `src/config.py:10`)
- `torch-geometric`: `2.8.0.post1`
- `scikit-learn`: `1.9.0`
- `xgboost`: `3.4.1`
- `lightgbm`: `4.7.0`
- `joblib`: `1.5.3`
- `pandas`: `3.0.5`
- `numpy`: `2.5.2`
- `fastapi`: `0.141.1`

### Dependency File Gaps
1. **`requirements.txt` (18 lines):** Specifies `numpy>=1.22.0`, `pandas>=1.4.0`, `scipy>=1.8.0`, `scikit-learn>=1.0.0`, `matplotlib>=3.5.0`, `seaborn>=0.11.0`, `networkx>=2.8.0`, `torch>=1.12.0`, `torch-geometric>=2.1.0`, `pyyaml>=6.0`, `fastapi>=0.100.0`, `uvicorn>=0.22.0`, `pydantic>=2.0.0`, `python-multipart>=0.0.6`, `httpx>=0.24.0`. **Missing:** `xgboost`, `lightgbm`, and `joblib` required by `src/hybrid_ensemble.py` and `scripts/train_hybrid_ensemble.py`.
2. **`backend/requirements.txt` (8 lines):** Lists `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `torch`, `torch-geometric`, `pandas`, `numpy`. **Missing:** `scikit-learn` (imported by `src/calibration.py` when unpickling `LogisticRegression` calibrators inside `backend/main.py`) and `scipy`.
3. **`frontend/package.json`:** Unused Vite/Node scaffold (`chart.js` is loaded via CDN inside `frontend/index.html`; `node_modules/` does not exist).

---

## 3. Dataset Validation Prerequisites

Before executing offline scripts, verify `Dataset.csv` in project root (`54,525,952 bytes`):
- Raw file contains `546,123` data rows + header across `44` columns (`14,057` patients, `1,239` sepsis-positive admissions).
- `src/preprocessing.py:load_and_clean_dataset` drops `1` trailing corrupt NaN boundary row (`546,123 -> 546,122` valid rows).
- Checkpoints embed Method 2 training normalization statistics (`means`, `stds`, `medians`) inside `models/xvitalgnn_final.pt` and `models/xvitalgnn_6h_final.pt`, matching fallback constants in `src/inference.py:88-90`.

---

## 4. Command Reference (By Safety & Working Status)

### A. Read-Only & Serving Entry Points

1. **Start FastAPI Production Backend & Web CDSS (Port `8000`):**
   ```powershell
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   - Serves interactive UI at `http://127.0.0.1:8000/` and REST endpoints (`/api/health`, `/api/model-info`, `/api/demo-data/{type}`, `/api/predict`, `/api/upload-csv`).
   - CORS configured as `allow_origins=["*"]` (`backend/main.py:42`).

2. **Live HTTP Smoke Verification (`backend/verify_server.py`):**
   ```powershell
   python backend/verify_server.py
   ```
   - Probes live `uvicorn` instance on `http://127.0.0.1:8000/` across `/`, demo data, and `/api/predict` (`12h` and `6h`). Requires running server.

3. **Existing Phase Verification Test Suites:**
   - **Unit Test (Synthetic 138-d Hybrid + GNN SHA256 Check):** `python backend/test_hybrid_ensemble.py` (uses `unittest`, tests synthetic `HybridEnsembleClassifier` flow without overwriting checkpoints).
   - **Phase O–T Validation Suites:** `backend/test_phase_o.py`, `backend/test_phase_p.py`, `backend/test_phase_q.py`, `backend/test_phase_r.py`, `backend/test_phase_s.py`, `backend/test_phase_t.py` verify saved models, JSONs, and FastAPI app behavior.

### B. Disk-Mutating Experiment & Plot Scripts (Overwrites Saved Outputs)

> [!WARNING]
> Do **not** execute the scripts below unless you intend to overwrite existing artifacts in `results/`, `models/`, or `figures/`:

- `python src/explainability_validation.py` — Re-runs Phase R XAI evaluation on Method 1 Validation cohort and overwrites 13 Phase R files in `results/`. Note: imports `ProductionInferenceEngine6H` from `src/inference_6h.py` (contains hardcoded Windows path at L16).
- `python src/robustness.py` — Re-runs Phase S missingness/subgroup/perturbation checks on Method 1 **Validation** cohort and overwrites 12 Phase S files in `results/`. Computes AUPRC via `auc(recall, precision)` bug.
- `python scripts/train_hybrid_ensemble.py` — Trains and overwrites `models/hybrid_{xgboost,lightgbm}_{12h,6h}.pkl` and `results/hybrid_ensemble_results.json`. Requires ~`xgboost`, `lightgbm`, `joblib` installed.
- `python scripts/generate_paper_figures.py` — Overwrites `figures/fig1..fig5.png` using synthetic/hardcoded arrays without reading `Dataset.csv` or checkpoints.

### C. Known Broken Entry Points

| Entry Point | Failure Mode | Required Patch |
| :--- | :--- | :--- |
| `backend/test_phase_n2.py` (also `n3..n5.py`) | **Broken against current API:** L53 & L71 assert `d['model']['threshold']` equals `0.36` / `0.30`; Phase O/T refactored `/api/predict` (`backend/main.py:490-491`) to return `calibrated_threshold` (`0.02`/`0.01`) and `raw_threshold`. | Update assertions to read `calibrated_threshold` / `raw_threshold` or archive N2–N5. |
| `X-VitalGNN.ipynb` (Cell 6, L232) | **PyTorch >=2.6 Load Error:** Calls `torch.load(...)` without `weights_only=False`, raising `UnpicklingError` on embedded NumPy `training_stats` under modern PyTorch (`torch 2.13.0`). Also uses unexecuted Method 2 extract-then-split ordering. | Add `weights_only=False` to Cell 6 and refactor Cell 3–4 to split strictly by `Patient_ID` before window extraction. |
| `src/inference_6h.py` (non-Windows paths) | **Path Portability Failure:** `CHECKPOINT_6H_PATH` (`L16`) hardcodes `r"c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_6h_final.pt"`. | Replace with `os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")` or route all callers to `src/inference.py`. |

---

## 5. Checkpoint Integrity Reference (SHA256 Manifest)

Use this manifest to confirm binary immutability of existing checkpoints and models:

| Artifact Path | Exact Bytes | Exact SHA256 Digest |
| :--- | :---: | :--- |
| `models/xvitalgnn_final.pt` | `97,029` | `ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999` |
| `models/xvitalgnn_6h_final.pt` | `97,077` | `23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e` |
| `models/xvitalgnn_12h_calibrator.pkl` | `1,538` | `ffc4ac32f361fe831087da0938ac4bbfd1d4bfea28a8831e018c6a230e9290ec` |
| `models/xvitalgnn_6h_calibrator.pkl` | `1,537` | `32987db05a061a253aea73b698223344895ce99d6616581d670638abeb174aaa` |
| `models/baselines/clinical_logistic_regression.pkl` | `2,390` | `e8b7282ed1f07f8651be2c417f52b7136a7a76e5c59f9f60b59eb7a5b6cb3f9d` |
| `models/baselines/lstm.pt` | `218,773` | `94d3be31ab0883f90034d39399a46e0b264994fc0538a93a7d17642023685eba` |
| `models/baselines/gru.pt` | `164,997` | `019bb2fce72330a44faf84bcabf4e7b4efb6827bf85c5bf118b4e35a7106542b` |
| `models/baselines/gcn.pt` | `56,341` | `a060503e8f688720448150e77bcbb66a308af8325dae58cd2063f21df3d60f3f` |
| `models/baselines/single_relation_rgcn.pt` | `76,757` | `f41e43a94de0e6954c992a469548b42eb629cce43937bc7ca767a00abfc574d2` |
| `models/hybrid_xgboost_12h.pkl` | `478,935` | `175c98420c55bd3ffe4a9bdfea1377bbcb01c949939ee412673963176999bcc3` |
| `models/hybrid_lightgbm_12h.pkl` | `589,481` | `3cdde59dd13b668b6bf7d436f8338e4b415515a1ed28d1bc1715d4b5beb75ace` |
| `models/hybrid_xgboost_6h.pkl` | `466,763` | `d975afce1408269f3cca85ffb20adf524a21c464b10eaed34adcebfe35081ef3` |
| `models/hybrid_lightgbm_6h.pkl` | `626,985` | `86c32497d695493cae3ac6f6c4f392a49f321a366454e0dd4c3b90fc4997c5c7` |

