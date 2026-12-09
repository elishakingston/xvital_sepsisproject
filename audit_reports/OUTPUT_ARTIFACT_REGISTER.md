# X-VitalGNN Output Artifact Register

**Audit Date:** 2026-11-11  
**Workspace Root:** `c:\Users\srikr\OneDrive\Desktop\project`  
**Scope:** Complete forensic register of all serialized model weights/pickles (`models/`, **13 files**, `2,877,502 B`), experimental outputs and plots (`results/`, **63 files**, `4,769,489 B`), manuscript figures (`figures/`, **5 files**, `1,763,312 B`), temporary filesystem lock artifacts (`~$ataset.csv`, `162 B`), and referenced-but-missing artifacts.

---

## 1. Saved Model Checkpoints & Serialized Estimators (`models/` & `models/baselines/`)

Total: **13 files** (`2,877,502 bytes` / ~2.74 MiB). Only **4 files** (`xvitalgnn_final.pt`, `xvitalgnn_6h_final.pt`, `xvitalgnn_12h_calibrator.pkl`, `xvitalgnn_6h_calibrator.pkl`) are loaded by the FastAPI production backend (`backend/main.py`).

| # | Relative Path | Format | Size (B) | Timestamp (Local) | Exact SHA256 Digest | Architecture / Object & Key Config | Train Split | Runtime Use | Validity & Forensic Notes |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `models/xvitalgnn_final.pt` | PyTorch Checkpoint | 97,029 | 2026-08-20 15:13:21 | `ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999` | `TemporalDynamicsXVitalGNN` (12h/84-node, `22,849` params); `threshold=0.36`, `best_epoch=10`, `val_auroc=0.7586`, `val_auprc=0.0845`, `training_time_seconds=1255.93s`, Method 2 `training_stats` | Method 2 Train (`24,069` win, `9,404` pts) | **Production Active** (`src/inference.py`, `backend/main.py`) | Core 12h RGCN model; training runner absent; `68.5%` of Method 1 12h Test pts overlap its Method 2 Train cohort. |
| 2 | `models/xvitalgnn_6h_final.pt` | PyTorch Checkpoint | 97,077 | 2026-08-22 07:58:53 | `23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e` | `TemporalDynamicsXVitalGNN` (6h/42-node, `22,849` params); `threshold=0.30`, `best_epoch=9`, `val_auroc=0.7400`, `val_auprc=0.0342`, `training_time_seconds=76666.52s` (~21.3h wall-clock, likely OS sleep), Method 2 `training_stats` | Method 2 Train (`52,279` win, `9,568` pts) | **Production Active** (`src/inference.py`, `src/inference_6h.py`, `backend/main.py`) | Core 6h lookback RGCN (still predicts `T_onset - 6h`); training runner absent; `3.8%` overlap w/ Method 1 6h Test. |
| 3 | `models/xvitalgnn_12h_calibrator.pkl` | Pickle (`dict`) | 1,538 | 2026-08-22 11:50:32 | `ffc4ac32f361fe831087da0938ac4bbfd1d4bfea28a8831e018c6a230e9290ec` | Platt Scaling `LogisticRegression` (`coef=3.5305`, `intercept=-1.9111`); `threshold=0.02`; fitted on `2026-08-22 06:20:32 UTC` | Method 1 12h Val (`5,135` win, `120` pos) | **Production Active** (`src/calibration.py`, `backend/main.py`, `src/robustness.py`) | Fitting script missing; `69.1%` (`1,392/2,015`) of its fitting Method 1 Val pts overlapped Method 2 RGCN Train. |
| 4 | `models/xvitalgnn_6h_calibrator.pkl` | Pickle (`dict`) | 1,537 | 2026-08-22 11:50:32 | `32987db05a061a253aea73b698223344895ce99d6616581d670638abeb174aaa` | Platt Scaling `LogisticRegression` (`coef=4.5950`, `intercept=-0.8032`); `threshold=0.01`; fitted on `2026-08-22 06:20:32 UTC` | Method 1 6h Val (`11,102` win, `133` pos) | **Production Active** (`src/calibration.py`, `backend/main.py`, `src/robustness.py`) | Fitting script missing; `4.7%` (`97/2,056`) overlap w/ Method 2 6h RGCN Train. |
| 5 | `models/baselines/clinical_logistic_regression.pkl` | Joblib Pickle | 2,390 | 2026-08-22 12:13:59 | `e8b7282ed1f07f8651be2c417f52b7136a7a76e5c59f9f60b59eb7a5b6cb3f9d` | `LogisticRegression(class_weight='balanced')` + `StandardScaler()` on 49 summary features (`threshold=0.40`) | Method 1 12h Train (`24,153` win) | **Offline Reference** (`backend/test_phase_q.py`) | Authentic Phase Q baseline; training runner script not present in repository. |
| 6 | `models/baselines/lstm.pt` | PyTorch Checkpoint | 218,773 | 2026-08-22 12:14:34 | `94d3be31ab0883f90034d39399a46e0b264994fc0538a93a7d17642023685eba` | `LSTMSequenceModel` (`53,825` params, `(B, 12, 14)`, `threshold=0.31`) | Method 1 12h Train (`24,153` win) | **Offline Reference** (`backend/test_phase_q.py`) | Authentic Phase Q baseline; training runner script missing. |
| 7 | `models/baselines/gru.pt` | PyTorch Checkpoint | 164,997 | 2026-08-22 12:15:42 | `019bb2fce72330a44faf84bcabf4e7b4efb6827bf85c5bf118b4e35a7106542b` | `GRUSequenceModel` (`40,385` params, `(B, 12, 14)`, `threshold=0.31`) | Method 1 12h Train (`24,153` win) | **Offline Reference** (`backend/test_phase_q.py`) | Authentic Phase Q baseline; training runner script missing. |
| 8 | `models/baselines/gcn.pt` | PyTorch Checkpoint | 56,341 | 2026-08-22 12:20:14 | `a060503e8f688720448150e77bcbb66a308af8325dae58cd2063f21df3d60f3f` | `HomogeneousGCN` (`13,249` params, merged undirected edges, `threshold=0.35`) | Method 1 12h Train (`24,153` win) | **Offline Reference** (`backend/test_phase_q.py`) | Authentic Phase Q baseline; training runner script missing. |
| 9 | `models/baselines/single_relation_rgcn.pt` | PyTorch Checkpoint | 76,757 | 2026-08-22 12:23:01 | `f41e43a94de0e6954c992a469548b42eb629cce43937bc7ca767a00abfc574d2` | `SingleRelationRGCN` (`18,049` params, `num_relations=1`, `threshold=0.36`) | Method 1 12h Train (`24,153` win) | **Offline Reference** (`backend/test_phase_q.py`) | Reused identically for BOTH Phase Q Baseline #5 and Phase Q Ablation #4 (`Single-Relation Merged`). |
| 10 | `models/hybrid_xgboost_12h.pkl` | Joblib Pickle | 478,935 | 2026-08-24 15:41:38 | `175c98420c55bd3ffe4a9bdfea1377bbcb01c949939ee412673963176999bcc3` | 138-d `HybridEnsembleClassifier` (`XGBClassifier`, `n_estimators=200`, `spw=45.27`, #1 feat `demo_iculos_norm` gain `0.048369`), thresh `{0.7979, 0.5468, 0.3843}` | Method 1 12h Train (w/ M2 GNN embs) | **Offline Experimental Only** (Unused by FastAPI/UI) | **Scientifically Invalidated:** `98.55%` / `0.9705` AUROC driven by `demo_iculos_norm` window-sampling artifact + `68.5%` M2 GNN overlap. |
| 11 | `models/hybrid_lightgbm_12h.pkl` | Joblib Pickle | 589,481 | 2026-08-24 15:41:42 | `3cdde59dd13b668b6bf7d436f8338e4b415515a1ed28d1bc1715d4b5beb75ace` | 138-d `HybridEnsembleClassifier` (`LGBMClassifier`, `n_estimators=200`, #1 feat `demo_iculos_norm` `734/4844` splits), thresh `{0.8226, 0.8226, 0.3744}` | Method 1 12h Train (w/ M2 GNN embs) | **Offline Experimental Only** | **Scientifically Invalidated:** Same `demo_iculos_norm` sampling artifact; balanced and high-accuracy sweeps selected identical `0.8226`. |
| 12 | `models/hybrid_xgboost_6h.pkl` | Joblib Pickle | 466,763 | 2026-08-24 15:43:40 | `d975afce1408269f3cca85ffb20adf524a21c464b10eaed34adcebfe35081ef3` | 138-d 6h `HybridEnsembleClassifier` (`XGBClassifier`, `spw=86.57`, top `gnn_emb_117` `0.038503`, `demo_iculos_norm` `0.031344`), thresh `{0.8620, 0.8620, 0.2759}` | Method 1 6h Train (w/ M2 6h GNN embs) | **Offline Experimental Only** | **Scientifically Invalidated:** Same `demo_iculos_norm` sampling artifact (NEG `64.37% %6==0` vs POS `15.70%`); dropping `demo_iculos_norm` collapses AUROC from `0.8935` -> `0.7245`. |
| 13 | `models/hybrid_lightgbm_6h.pkl` | Joblib Pickle | 626,985 | 2026-08-24 15:43:47 | `86c32497d695493cae3ac6f6c4f392a49f321a366454e0dd4c3b90fc4997c5c7` | 138-d 6h `HybridEnsembleClassifier` (`LGBMClassifier`, #1 `demo_iculos_norm` `716/5186` splits), thresh `{0.8324, 0.8324, 0.2021}` | Method 1 6h Train (w/ M2 6h GNN embs) | **Offline Experimental Only** | **Scientifically Invalidated:** Same `demo_iculos_norm` sampling artifact; balanced & high-acc selected identical `0.8324`. |

---

## 2. Experimental Outputs, Metrics & Visualizations (`results/`)

Total: **63 files** (`4,769,489 bytes` / ~4.55 MiB) grouped chronologically into 8 generation batches.

### Batch A — Initial 12h RGCN Training & Method 2 Evaluation (2026-08-20 15:13–15:21) — 9 Files

| Relative Path | Type | Size (B) | Timestamp | Generator / Runner Status | Cohort / Content Summary | Runtime / Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/final_metrics.json` | JSON | 1,622 | 2026-08-20 15:13:34 | Runner missing (likely pre-notebook script) | Method 2 12h Test (`N=5,184`, `113` pos): AUROC `0.7517`, AUPRC `0.0652`, CM `TP=89, TN=3036, FP=2035, FN=24`; plus legacy `baseline_6h` (`0.7170`) and `previous_12h` (`0.7454`) dicts | **`backend/main.py`** (`/api/model-info`), `X-VitalGNN.ipynb` | Authentic 12h Method 2 result. Legacy dicts unverified (no checkpoints/scripts). |
| `results/training_curves.png` | PNG | 148,903 | 2026-08-20 15:13:33 | Runner missing | 12h Train Loss & Val AUROC/AUPRC curves across Epochs 1–20 | Visual evidence only | Sole surviving 12h training log; stops at Ep 20 (`Best Ep 10` by Val AUPRC `0.0845`), proving `src/training.py` (`val_auroc` stopper) did not generate it. |
| `results/confusion_matrix.png` | PNG | 31,815 | 2026-08-20 15:13:33 | Runner missing | 12h Method 2 Test CM plot (`89/3036/2035/24`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/pr_curve.png` | PNG | 46,788 | 2026-08-20 15:13:34 | Runner missing | 12h Method 2 Test PR curve (`AUPRC=0.0652`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/roc_curve.png` | PNG | 60,657 | 2026-08-20 15:13:34 | Runner missing | 12h Method 2 Test ROC curve (`AUROC=0.7517`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/explainability_summary.json` | JSON | 6,619 | 2026-08-20 15:21:08 | Runner missing (`explain_graph` calls) | 12h sample XAI on Patient `188` (pos) vs Patient `19` (neg) | Reference only | **Documents edge-XAI bug:** all top-10 undirected edge weights in both pos & neg cases equal `"0.0030"` (`1/329`). |
| `results/explainability_positive.png` | PNG | 144,783 | 2026-08-20 15:21:07 | Runner missing | 12h Patient `188` IG node/feature/edge plot | Visual archive | Edge subplot depicts flat uniform `0.0030` weights. |
| `results/explainability_negative.png` | PNG | 145,206 | 2026-08-20 15:21:08 | Runner missing | 12h Patient `19` IG node/feature/edge plot | Visual archive | Edge subplot depicts flat uniform `0.0030` weights. |
| `results/global_attribution_heatmap.png` | PNG | 146,770 | 2026-08-20 15:21:08 | Runner missing | Cohort mean 12h IG heatmap across `[T-17h..T-6h]` | Visual archive | Authentic 12h IG aggregation. |

### Batch B — 6h Lookback RGCN Training & Method 2 Evaluation (2026-08-22 07:58–07:59) — 9 Files

| Relative Path | Type | Size (B) | Timestamp | Generator / Runner Status | Cohort / Content Summary | Runtime / Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/6h_final_metrics.json` | JSON | 1,078 | 2026-08-22 07:59:19 | Runner missing | Method 2 6h Test (`N=11,112`, `128` pos): AUROC `0.7057`, AUPRC `0.0376`, Lift `3.2671x`, CM `TP=90, TN=6529, FP=4455, FN=38` | **`backend/main.py`** (`/api/model-info`), `X-VitalGNN.ipynb` | Authentic Method 2 6h test metrics. Horizon mislabeled "6h model" (`T_onset - 6h` lookback = 6h, advance horizon unchanged = 6h). |
| `results/6h_training_curves.png` | PNG | 150,622 | 2026-08-22 07:58:56 | Runner missing | 6h Train Loss & Val AUROC/AUPRC curves across Epochs 1–19 | Visual evidence only | Sole 6h training log; stops at Ep 19 (`Best Ep 9` by Val AUPRC `0.0342`). |
| `results/6h_confusion_matrix.png` | PNG | 31,684 | 2026-08-22 07:58:56 | Runner missing | 6h Method 2 Test CM (`90/6529/4455/38`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/6h_pr_curve.png` | PNG | 46,890 | 2026-08-22 07:58:56 | Runner missing | 6h Method 2 Test PR curve (`AUPRC=0.0376`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/6h_roc_curve.png` | PNG | 66,526 | 2026-08-22 07:58:56 | Runner missing | 6h Method 2 Test ROC curve (`AUROC=0.7057`) | `X-VitalGNN.ipynb` | Authentic Method 2 visualization. |
| `results/6h_explainability_summary.json` | JSON | 3,291 | 2026-08-22 07:59:19 | Runner missing | 6h sample XAI for Patient `188` (pos) vs Patient `2` (neg) | Reference only | Node & feature IG only (no edge weights dumped). |
| `results/6h_explainability_positive.png` | PNG | 89,440 | 2026-08-22 07:59:15 | Runner missing | 6h Patient `188` IG attribution bar chart | Visual archive | Authentic 6h IG plot. |
| `results/6h_explainability_negative.png` | PNG | 86,837 | 2026-08-22 07:59:16 | Runner missing | 6h Patient `2` IG attribution bar chart | Visual archive | Authentic 6h IG plot. |
| `results/6h_global_attribution_heatmap.png` | PNG | 85,070 | 2026-08-22 07:59:19 | Runner missing | 6h global vital × time IG heatmap (`[T-11h..T-6h]`) | Visual archive | Authentic 6h IG plot. |

### Batch C — Phase O Probability Calibration (2026-08-22 11:50:32) — 5 Files

| Relative Path | Type | Size (B) | Timestamp | Generator / Runner Status | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/12h_calibration_metrics.json` | JSON | 8,259 | 2026-08-22 11:50:32 | Fitting runner missing | Method 1 12h Val (`5,135` win, `120` pos): Raw Brier `0.1224`, ECE `0.3118` -> Platt Brier `0.021635`, ECE `0.004313` (thresh `0.02`), Isotonic ECE `0.0000` | `backend/test_phase_o.py` | Validated on **Method 1 Validation** (`69.1%` overlapped w/ Method 2 GNN Train). |
| `results/6h_calibration_metrics.json` | JSON | 8,162 | 2026-08-22 11:50:32 | Fitting runner missing | Method 1 6h Val (`11,102` win, `133` pos): Raw Brier `0.0890`, ECE `0.2755` -> Platt Brier `0.011489`, ECE `0.000273` (thresh `0.01`), Isotonic ECE `0.0000` | `backend/test_phase_o.py` | Validated on Method 1 6h Val (`4.7%` M2 overlap). |
| `results/calibration_comparison.json` | JSON | 1,142 | 2026-08-22 11:50:32 | Fitting runner missing | Combined Phase O summary selecting Platt Scaling for 12h & 6h | `backend/test_phase_o.py`, `README.md` | Accurate summary of `*_calibration_metrics.json`. |
| `results/12h_calibration_curve.png` | PNG | 240,320 | 2026-08-22 11:50:32 | Fitting runner missing | 12h reliability diagram (Raw vs Platt vs Isotonic) | `README.md` | Plotted from Method 1 Val predictions. |
| `results/6h_calibration_curve.png` | PNG | 236,029 | 2026-08-22 11:50:32 | Fitting runner missing | 6h reliability diagram (Raw vs Platt vs Isotonic) | `README.md` | Plotted from Method 1 Val predictions. |

### Batch D — Phase P Patient-Level Bootstrap Validation (`B=2,000`, 2026-08-22 11:55:41–11:55:43) — 6 Files

| Relative Path | Type | Size (B) | Timestamp | Generator / Runner Status | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/12h_bootstrap_results.json` | JSON | 3,524 | 2026-08-22 11:55:43 | `src/statistical_validation.py` (caller missing) | Method 1 12h Test (`N=5,107`, `2,008` pts w/ windows, `107` pos): Platt thresh `0.02`, AUROC `0.7629 [0.7159, 0.8076]`, AUPRC `0.0729 [0.0515, 0.1121]`, Lift `3.4809 [2.5823, 5.3110]` | `backend/test_phase_p.py` | `68.5%` (`1,375/2,008`) test patients overlapped M2 GNN train; **`README.md` misstates Lift CI as `[2.45, 5.34]`**. |
| `results/6h_bootstrap_results.json` | JSON | 3,544 | 2026-08-22 11:55:43 | `src/statistical_validation.py` (caller missing) | Method 1 6h Test (`N=11,095`, `2,044` pts w/ windows, `121` pos): Platt thresh `0.01`, AUROC `0.7235 [0.6767, 0.7684]`, AUPRC `0.0320 [0.0228, 0.0526]`, Lift `2.9387 [2.2336, 4.8488]` | `backend/test_phase_p.py` | Minor `3.8%` M2 overlap; **`README.md` misstates Lift CI as `[2.09, 4.83]`**. |
| `results/bootstrap_comparison.json` | JSON | 10,788 | 2026-08-22 11:55:43 | `src/statistical_validation.py` (caller missing) | Combined Phase P JSON + `comparison_table` (`12h` vs `6h` deltas) | `backend/test_phase_p.py`, `README.md` | `invalid_replicates = 0` across all `2,000` bootstrap samples. |
| `results/12h_bootstrap_metrics.png` | PNG | 310,287 | 2026-08-22 11:55:41 | Caller missing | 6-panel 12h bootstrap metric histograms | `README.md` | Authentic Method 1 bootstrap histograms. |
| `results/6h_bootstrap_metrics.png` | PNG | 330,397 | 2026-08-22 11:55:42 | Caller missing | 6-panel 6h bootstrap metric histograms | `README.md` | Authentic Method 1 bootstrap histograms. |
| `results/bootstrap_model_comparison.png` | PNG | 140,315 | 2026-08-22 11:55:43 | Caller missing | Side-by-side 12h vs 6h 95% CI error-bar chart | `README.md` | Authentic Phase P visual. |

### Batch E — Phase Q Baselines & Structural Ablations (`N=5,107` Method 1 12h Test, 2026-08-22 12:33–12:34) — 8 Files

| Relative Path | Type | Size (B) | Timestamp | Generator / Runner Status | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/baseline_comparison.csv` | CSV | 1,223 | 2026-08-22 12:33:17 | `src/baselines.py` runner missing | 6 models: LogReg `0.6929`, LSTM `0.7230`, GRU `0.7400`, GCN `0.6999`, Single-Rel RGCN `0.7244`, Ref X-VitalGNN `0.7628` | `backend/test_phase_q.py`, `README.md` | Unfair split comparison: 5 baselines trained on Method 1 Train while Reference RGCN trained on Method 2 Train (`68.5%` overlap w/ Test). **Paired bootstrap CIs in `README.md` absent here.** |
| `results/baseline_comparison.json` | JSON | 2,880 | 2026-08-22 12:33:17 | Runner missing | JSON mirror of `baseline_comparison.csv` | `backend/test_phase_q.py` | No paired bootstrap CIs stored anywhere in JSON/CSV. |
| `results/ablation_comparison.csv` | CSV | 1,308 | 2026-08-22 12:33:17 | `src/ablations.py` runner missing | Full (`0.7628`) vs No-Temporal (`0.6863`), No-Cross-Vital (`0.7342`), Single-Rel (`0.7244`), No-Delta (`0.7498`), No-Mask (`0.6727`) | `backend/test_phase_q.py`, `README.md` | **4 ablation `.pt` checkpoints missing** (only `single_relation_rgcn.pt` & Full exist); Full row uses M2 checkpoint vs M1-trained ablations. |
| `results/ablation_comparison.json` | JSON | 2,965 | 2026-08-22 12:33:17 | Runner missing | JSON mirror of `ablation_comparison.csv` | `backend/test_phase_q.py` | Same unverified 4 checkpoints & split asymmetry. |
| `results/baseline_auroc_comparison.png` | PNG | 133,540 | 2026-08-22 12:34:15 | Plot runner missing | Bar chart of Phase Q baseline AUROC values | `README.md` | Authentic plot of `baseline_comparison.csv`. |
| `results/baseline_auprc_comparison.png` | PNG | 139,370 | 2026-08-22 12:34:15 | Plot runner missing | Bar chart of Phase Q baseline AUPRC values | `README.md` | Authentic plot of `baseline_comparison.csv`. |
| `results/baseline_f1_comparison.png` | PNG | 119,957 | 2026-08-22 12:34:16 | Plot runner missing | Bar chart of Phase Q baseline F1 scores | `README.md` | Authentic plot of `baseline_comparison.csv`. |
| `results/ablation_comparison.png` | PNG | 192,344 | 2026-08-22 12:34:17 | Plot runner missing | Dual-panel AUROC/AUPRC bar chart of Phase Q ablations | `README.md` | Authentic plot of `ablation_comparison.csv`. |

### Batch F — Phase R Explainability Validation (`src/explainability_validation.py`, 2026-08-22 14:40:28–14:40:50) — 13 Files

| Relative Path | Type | Size (B) | Timestamp | Generator | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/12h_temporal_attribution.json` | JSON | 4,723 | 2026-08-22 14:40:28 | `src/explainability_validation.py` | Single 12h validation sample temporal share (`T-17h` `20.86%` .. `T-6h` `3.71%`) | `backend/test_phase_r.py` | Note: evaluated on Method 1 Validation samples (`N=1` sample per JSON, larger bundles in summary). |
| `results/6h_temporal_attribution.json` | JSON | 2,348 | 2026-08-22 14:40:28 | `src/explainability_validation.py` | Single 6h validation sample temporal share (`T-11h..T-6h`, peak `T-10h` `28.90%`) | `backend/test_phase_r.py` | Same single-sample Val artifact. |
| `results/12h_temporal_attribution.png` | PNG | 139,613 | 2026-08-22 14:40:29 | `src/explainability_validation.py` | 12h temporal bar chart | `backend/test_phase_r.py` | Authentic plot. |
| `results/6h_temporal_attribution.png` | PNG | 106,020 | 2026-08-22 14:40:30 | `src/explainability_validation.py` | 6h temporal bar chart | `backend/test_phase_r.py` | Authentic plot. |
| `results/12h_vital_time_heatmap.json` | JSON | 2,932 | 2026-08-22 14:40:30 | `src/explainability_validation.py` | 7 × 12 IG matrix for first `val_labels_12h == 1` sample | `backend/test_phase_r.py` | Authentic IG output (L2 norm over 11 features per node). |
| `results/6h_vital_time_heatmap.json` | JSON | 1,614 | 2026-08-22 14:40:30 | `src/explainability_validation.py` | 7 × 6 IG matrix for first `val_labels_6h == 1` sample | `backend/test_phase_r.py` | Authentic IG output. |
| `results/12h_vital_time_heatmap.png` | PNG | 249,450 | 2026-08-22 14:40:31 | `src/explainability_validation.py` | Annotated 7 × 12 heatmap | `backend/test_phase_r.py`, `README.md` | Authentic IG plot. |
| `results/6h_vital_time_heatmap.png` | PNG | 179,176 | 2026-08-22 14:40:32 | `src/explainability_validation.py` | Annotated 7 × 6 heatmap | `backend/test_phase_r.py` | Authentic IG plot. |
| `results/feature_attribution_12h.json` | JSON | 3,211 | 2026-08-22 14:40:32 | `src/explainability_validation.py` | 12h dynamic (`71.35%`) vs static (`28.65%`) IG channel breakdown; **Missingness Mask `#1` (`37.54%`)** | `backend/test_phase_r.py`, `README.md` | Proves `mask` dominates normalized IG magnitude over vitals (`Value 21.84%`, `Delta 11.98%`). |
| `results/feature_attribution_6h.json` | JSON | 3,210 | 2026-08-22 14:40:32 | `src/explainability_validation.py` | 6h dynamic (`67.18%`) vs static (`32.82%`); **Missingness Mask `#1` (`33.04%`)** | `backend/test_phase_r.py` | Same missingness-mask dominance. |
| `results/missingness_attribution.json` | JSON | 475 | 2026-08-22 14:40:32 | `src/explainability_validation.py` | 12h sample missingness attribution (`15/84` = `17.86%` missing, `37.54%` IG share) | `backend/test_phase_r.py` | Authentic single-sample analysis. |
| `results/explanation_stability.json` | JSON | 222 | 2026-08-22 14:40:36 | `src/explainability_validation.py` | 20-run deterministic repeatability (`0.0` variance across prob & IG arrays) | `backend/test_phase_r.py` | Note: deterministic IG repeatability (`torch.no_grad()` + `eval()`), NOT input-noise robustness. |
| `results/explanation_validation_summary.json` | JSON | 44,874 | 2026-08-22 14:40:50 | `src/explainability_validation.py` | Complete Phase R summary: Val cohort breakdowns, `1.30x` perturbation sanity ratio, 6 Val case studies | `backend/test_phase_r.py` | All 6 case studies confirm constant `0.0030` edge weights (`src/explainability.py:76-109` bug). |

### Batch G — Phase S Clinical Robustness & Subgroups (`src/robustness.py`, 2026-08-22 15:34:29–15:36:13) — 12 Files

| Relative Path | Type | Size (B) | Timestamp | Generator | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/available_subgroup_variables.json` | JSON | 5,633 | 2026-08-22 15:34:29 | `src/robustness.py` | Column missingness audit across all 44 `Dataset.csv` columns & lists unavailable variables (race/ethnicity, comorbidities) | `backend/test_phase_s.py` | Accurate raw CSV audit. |
| `results/missingness_robustness_12h.json` | JSON | 3,103 | 2026-08-22 15:35:30 | `src/robustness.py` | 12h **Validation** (`N=5,135`) `0%–40%` artificial missingness stress metrics (`AUROC 0.7920 -> 0.7445`) | `backend/test_phase_s.py`, `README.md` | **Uses Validation set (not Test)** w/ `69.1%` M2 overlap; **uses trapezoidal `auc(recall, precision)` -> inflated `0.1328` baseline AUPRC**. |
| `results/missingness_robustness_6h.json` | JSON | 3,112 | 2026-08-22 15:35:30 | `src/robustness.py` | 6h **Validation** (`N=11,102`) `0%–40%` artificial missingness (`AUROC 0.8082 -> 0.7325`) | `backend/test_phase_s.py`, `README.md` | Evaluated on **Validation set** w/ **`auc()` inflated AUPRC (`0.0822`)**. |
| `results/missingness_robustness_12h.png` | PNG | 109,475 | 2026-08-22 15:35:31 | `src/robustness.py` | 12h missingness stress degradation curve | `README.md` | Reflects Val-set `auc()`-inflated AUPRC values. |
| `results/missingness_robustness_6h.png` | PNG | 110,555 | 2026-08-22 15:35:31 | `src/robustness.py` | 6h missingness stress degradation curve | `README.md` | Reflects Val-set `auc()`-inflated AUPRC values. |
| `results/subgroup_robustness.json` | JSON | 3,693 | 2026-08-22 15:36:08 | `src/robustness.py` | 12h **Validation** stratification (`Age <50/50-64/65-74/>=75`, `Sex F/M`, `MICU/SICU/HospB`) | `backend/test_phase_s.py`, `README.md` | Uses Validation set + `auc()` AUPRC (`SICU` has only `13` pos). |
| `results/age_robustness.png` | PNG | 97,993 | 2026-08-22 15:36:08 | `src/robustness.py` | 12h Age subgroup bar chart | `README.md` | Validation cohort + `auc()` AUPRC. |
| `results/sex_robustness.png` | PNG | 78,045 | 2026-08-22 15:36:09 | `src/robustness.py` | 12h Sex subgroup bar chart | `README.md` | Validation cohort + `auc()` AUPRC. |
| `results/icu_robustness.png` | PNG | 94,810 | 2026-08-22 15:36:09 | `src/robustness.py` | 12h ICU unit subgroup bar chart | `README.md` | Validation cohort + `auc()` AUPRC. |
| `results/input_perturbation_robustness.json` | JSON | 2,054 | 2026-08-22 15:36:12 | `src/robustness.py` | Calibrated probability shifts under synthetic single-vital clinical changes (`max mean \|shift\| = 0.0162`) | `backend/test_phase_s.py`, `README.md` | Authentic perturbation response profile. |
| `results/input_perturbation_robustness.png` | PNG | 121,253 | 2026-08-22 15:36:13 | `src/robustness.py` | Dual-panel vital perturbation plot | `README.md` | Authentic visual. |
| `results/robustness_summary.json` | JSON | 22,571 | 2026-08-22 15:36:13 | `src/robustness.py` | Full Phase S summary incl. `structured_missingness_12h` (Scenarios A–F) | `backend/test_phase_s.py` | All scenarios evaluated on Method 1 Validation w/ `auc()` AUPRC. |

### Batch H — Offline Hybrid Ensemble Extension (`scripts/train_hybrid_ensemble.py`, 2026-08-24 15:43:47) — 1 File

| Relative Path | Type | Size (B) | Timestamp | Generator | Cohort / Content Summary | Downstream Consumer | Validity & Audit Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `results/hybrid_ensemble_results.json` | JSON | 9,133 | 2026-08-24 15:43:47 | `scripts/train_hybrid_ensemble.py` | Held-out Method 1 Test metrics for 12h (`N=5,107`) & 6h (`N=11,095`) XGBoost & LightGBM across 3 modes (`98.55% Acc`, `0.9705 AUROC`, `30.03x Lift`) | Cited by `conference_paper_manuscript.md` | **Scientifically Invalidated:** Headline performance is overwhelmingly driven by `demo_iculos_norm` window-sampling artifact + `68.5%` M2 overlap; removing `demo_iculos_norm` collapses AUROC to `0.7654` (12h) / `0.7245` (6h). |

---

## 3. Manuscript Figures (`figures/`)

Total: **5 files** (`1,763,312 bytes` / ~1.68 MiB), all generated on `2026-08-24 19:10:37–19:10:44` by `scripts/generate_paper_figures.py` **without loading `Dataset.csv` or any model checkpoint**.

| Relative Path | Size (B) | Timestamp | Intended Manuscript Figure | Underlying Data / Script Generation Method | Critical Defects & Publication Verdict |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `figures/fig1_system_architecture.png` | 364,453 | 2026-08-24 19:10:37 | End-to-End Hybrid Pipeline Diagram | Programmatic Matplotlib flowchart in `generate_paper_figures.py` | **Defective Layout:** Rightmost box edge clipped by Matplotlib axis limit (`0.84` vs figure width). Cannot publish as-is. |
| `figures/fig2_graph_topology.png` | 396,981 | 2026-08-24 19:10:39 | 42-Node Bi-Relational Graph Topology | Programmatic Matplotlib schematic | **Inaccurate Topology & Labels:** Labels time axes `T-5h..T-0h` (actual 6h window is `T-11h..T-6h` relative to onset) and draws adjacent planar vertical lines for Relation 1 instead of complete `K_7` cross-vital cliques (`21` edges/timestep). |
| `figures/fig3_roc_prc_curves.png` | 572,358 | 2026-08-24 19:10:41 | ROC & PRC Curves vs Baselines | **100% Synthetic parametric formulas** (`1 - (1 - fpr)**(1/0.03)`, logistic curves) + invented curves (`Random Forest 0.7480`, `Standalone XGBoost 0.7950`, `LogReg 0.7120`) | **Unusable / Fabricated Visual:** Not computed from model predictions or test labels; includes nonexistent baselines and contradicts `baseline_comparison.csv`. Must be deleted and regenerated from real predictions. |
| `figures/fig4_confusion_matrices.png` | 194,550 | 2026-08-24 19:10:43 | Hybrid XGBoost 12h Confusion Matrices | Hardcoded authentic test cell counts (`TP=63, TN=4970, FP=30, FN=44` and `TP=86, TN=4885, FP=115, FN=21`) matching `results/hybrid_ensemble_results.json` | **Numbers Authentic, Model Invalidated:** Plots real test outputs of `models/hybrid_xgboost_12h.pkl`, which itself relies on the `demo_iculos_norm` sampling artifact and `68.5%` M2 GNN train-test overlap. |
| `figures/fig5_xai_attribution_heatmap.png` | 234,878 | 2026-08-24 19:10:44 | Spatio-Temporal XAI Heatmap & Feature Ranking | **100% Synthetic data:** `np.random.seed(42)` uniform matrix + manual spikes, `T-11h..T-0h` axis, hardcoded ranking (`Heart Rate #1`, omitting Missingness Mask) | **Unusable / Fabricated Visual:** Contradicts genuine Phase R outputs (`results/feature_attribution_12h.json`, where Missingness Mask is #1 at `37.54%` and `Resp`/`SBP` outrank `HR`). |

---

## 4. Referenced-but-Missing & Temporary Artifacts

| Artifact / Pattern | Where Referenced | Status in Workspace | Impact |
| :--- | :--- | :--- | :--- |
| **`Ablation` Checkpoints (`no_temporal`, `no_cross_vital`, `no_velocity_delta`, `no_missingness_mask`)** | `results/ablation_comparison.csv`, `src/ablations.py`, `README.md` | **Not Found** in `models/` or `models/baselines/` | Only metrics exist for 4 of 6 ablation rows (Full reuses `xvitalgnn_final.pt`, Single-Relation reuses `models/baselines/single_relation_rgcn.pt`). Predictions cannot be re-verified without retraining. |
| **GNN Training Runners (`12h`, `6h`), Phase O Calibrator Fitter, Phase P Bootstrap Runner, Phase Q Trainer** | `src/training.py`, `models/*.pt`, `results/*calibration*`, `results/*bootstrap*`, `results/*comparison*` | **Not Found** (only library modules remain) | Cannot reproduce initial checkpoints (`xvitalgnn_final.pt` stopped Ep 20 by AUPRC, whereas `src/training.py` stops by AUROC) or Phase O/P/Q artifact generation from clean state via a single script. |
| **Training STDOUT Logs & Paired Bootstrap Diff JSON** | `README.md:251-255`, `configs/model_config.yaml:167-171` | **Not Found** | `6h` checkpoint `76,666.52s` duration & exact epoch-by-epoch train logs are unrecoverable beyond PNG curves; `paired_bootstrap_differences_95ci` in `README.md` has zero JSON/script backing. |
| **Legacy `baseline_6h` & `previous_12h` Models + Paper Baselines (`Random Forest`, `Standalone XGBoost`, `Demo-Only`)** | `results/final_metrics.json`, `conference_paper_manuscript.md` | **Not Found** | Legacy dict is unverified benchmark metadata; `Random Forest` and `Standalone XGBoost` were never implemented in the repository. |
| **`~$ataset.csv`** (`162 B`, `2026-09-11 11:04:16`) | Workspace root | Temporary Excel owner lock file | Junk temporary artifact; safe to ignore/remove outside read-only audit. |

