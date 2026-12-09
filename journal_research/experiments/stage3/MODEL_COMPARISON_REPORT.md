# X-VitalGNN Stage 3 — Preliminary Model Comparison & Shortcut-Control Report

**Scope Warning:** All metrics below are **Validation-only** (`N = 847`, `77` septic / `770` controls, positive-class prevalence `9.0909%`) on the **preliminary `14,057`-patient `Dataset.csv` subset** inside common support `[11..58]` under exact-hour `10:1` risk-set matching (`Train N = 3,520`). The **Test partition (`2,109` patients, SHA-256 `e1136a833ce741...`) remains strictly LOCKED**. Because evaluation uses `10:1` matched prevalence (`0.0909`) and Validation-selected `F1` thresholds, thresholded metrics, Brier scores, and ECE are **developmental estimates only** and must NOT be interpreted as real-world ICU clinical risk probabilities or clinical effectiveness.

**Encoder & Hardware Provenance ([`EXPERIMENT_PROVENANCE.json`](EXPERIMENT_PROVENANCE.json)):**
- Every model trained from fresh initialization under `seed = 42` (`conference_checkpoint_reused = false`).
- Hybrid `rgcn_xgboost_12h`, `rgcn_lightgbm_12h`, and `rgcn_emb_only_xgb_12h` all reused embeddings extracted from the freshly trained `rgcn_12h` encoder (`best_epoch = 34`, checkpoint SHA-256 `24d75835beee67b4b325449f8bd576e466bf9500366c03a24a65917e643302c6`).
- Hardware & latency measurement: `Windows-11-10.0.26200-SP0`, `AMD64 Family 25 Model 80 Stepping 0` (`16` logical cores), `PyTorch 2.13.0+cpu` (`CUDA: False`), measured over `5` timed full-validation (`N=847`) passes after `2` warmup passes.

---

## 1. Validation Discrimination, Calibration, and Resource Benchmarks

Recorded in [`BASELINE_EXPERIMENT_RESULTS.csv`](BASELINE_EXPERIMENT_RESULTS.csv) (`Val N = 847`, `Prevalence = 0.090909`):

| Rank (AUPRC) | Model ID | Lookback | Val AUROC | Val AUPRC | Val F1 (Thr) | Bal. Acc | Prec / Sens / Spec | Brier / ECE | CM `(TN/FP/FN/TP)` | Selected Epoch/Iter | Params | Train Time | Val Latency (`ms/sample`) |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|---:|
| **1** | `rgcn_xgboost_12h` | 12h | `0.6931` | **`0.2462`** | `0.2646` (`0.46`) | `0.6617` | `0.166` / `0.649` / `0.674` | `0.186` / `0.316` | `519/251/27/50` | `27` (enc `34`) | `57 trees (+22,849)` | `3.53s` (+enc `146.0s`) | `0.3687` |
| **2** | `random_forest_12h` | 12h | **`0.7287`** | `0.2369` | **`0.2961`** (`0.24`) | **`0.6851`** | `0.193` / `0.636` / `0.734` | `0.089` / `0.107` | `565/205/28/49` | `N/A` | `300 trees (83,492 nodes)` | `5.70s` | `0.1087` |
| **3** | `gru_12h` | 12h | `0.6807` | `0.2042` | `0.2492` (`0.40`) | `0.6214` | `0.168` / `0.481` / `0.762` | `0.151` / `0.265` | `587/183/40/37` | `29` | `49,985` | `30.06s` | `0.0595` |
| **4** | `xgboost_12h` | 12h | `0.6995` | `0.1996` | `0.2887` (`0.55`) | `0.6240` | `0.239` / `0.364` / `0.884` | `0.198` / `0.344` | `681/89/49/28` | `20` | `50 trees` | `1.36s` | `0.0059` |
| **5** | `lstm_12h` | 12h | `0.6815` | `0.1901` | `0.2732` (`0.45`) | `0.6169` | `0.219` / `0.364` / `0.870` | `0.155` / `0.274` | `670/100/49/28` | `28` | `63,873` | `19.18s` | `0.0355` |
| **6** | `rgcn_12h` | 12h | `0.6730` | `0.1774` | `0.2576` (`0.45`) | `0.6214` | `0.182` / `0.442` / `0.801` | `0.187` / `0.329` | `617/153/43/34` | `34` | `22,849` | `145.99s` | `0.3615` |
| **7** | `rgcn_6h` | 6h | `0.6790` | `0.1676` | `0.2791` (`0.44`) | `0.6396` | `0.199` / `0.468` / `0.812` | `0.186` / `0.327` | `625/145/41/36` | `19` | `22,849` | `55.07s` | `0.1736` |
| **8** | `logistic_regression_12h` | 12h | `0.6808` | `0.1649` | `0.2670` (`0.46`) | `0.6708` | `0.166` / `0.688` / `0.653` | `0.215` / `0.321` | `503/267/24/53` | `N/A` | `74` | `0.19s` | `0.0011` |
| **9** | `rgcn_lightgbm_12h` | 12h | `0.6205` | `0.1340` | `0.2203` (`0.11`) | `0.6123` | `0.133` / `0.649` / `0.575` | `0.082` / `0.016` | `443/327/27/50` | `1` (enc `34`) | `1 tree (+22,849)` | `1.93s` | `0.3375` |
| **10** | `lightgbm_12h` | 12h | `0.6171` | `0.1302` | `0.2275` (`0.12`) | `0.6045` | `0.148` / `0.494` / `0.716` | `0.082` / `0.016` | `551/219/39/38` | `1` | `1 tree` | `0.26s` | `0.0019` |

### Key Analytical Takeaways from Baselines
1. **Leak-Free Baseline Reality vs. Conference Pipeline:** Removing the conference `.bfill()`, double-shifting, and `ICULOS` length artifact yields realistic, modest validation discrimination (`AUROC 0.67–0.73`, `AUPRC 0.16–0.25` at `9.09%` prevalence), rather than the `>0.90` accuracy driven previously by length confounding.
2. **Tree Ensembles vs. Deep Models on `3,520` Matched Windows:** `random_forest_12h` achieved the strongest overall `AUROC (0.7287)`, `F1 (0.2961)`, and balanced accuracy (`0.6851`), while **`rgcn_xgboost_12h` achieved the highest `AUPRC (0.2462)`** (+`38.8%` relative AUPRC gain over standalone `rgcn_12h` `0.1774`).
3. **Comparable `6h` vs. `12h` Lookback:** Evaluated on identical `(Patient_ID, T_pred)` targets, `rgcn_12h` (`AUPRC 0.1774`) modestly outperforms `rgcn_6h` (`0.1676`) on validation AUPRC while `rgcn_6h` achieved slightly higher AUROC (`0.6790` vs `0.6730`) and tuned F1 (`0.2791` vs `0.2576`), indicating only a marginal horizon trade-off without full-cohort sample size or lab fusion.
4. **LightGBM Early-Stopping Collapse (`selected_iter = 1`):** Both `lightgbm_12h` (`0.1302`) and `rgcn_lightgbm_12h` (`0.1340`) triggered `early_stopping(30)` on tree `1` under un-tuned `num_leaves=31` + `scale_pos_weight=10.0` + `average_precision`. Lowering tree complexity/learning rate or tuning `min_child_samples` on Validation is needed in Stage 4 if LightGBM is retained.

---

## 2. Shortcut-Control & Attribution Findings

Recorded in [`SHORTCUT_CONTROL_RESULTS.csv`](SHORTCUT_CONTROL_RESULTS.csv) (`N = 847`, `Prevalence = 0.090909`):

| Control Experiment | Feature Dim | Val AUROC | Val AUPRC | Key Diagnostic Interpretation |
|---|---:|---:|---:|---|
| `2. Time-Only Shortcut (XGB)` | `2d` (`pred_idx, ICULOS`) | **`0.5273`** | `0.1263` | **PASS (Near Random):** Confirms `risk_set_matched` neutralizes the `ICULOS` length shortcut (`0.50` hour parity). |
| `1. Missingness-Only (XGB)` | `8d` (vital masks) | `0.6254` | `0.1277` | Modest measurement-cadence signal (`+0.125` AUROC over random), well below actual physiological values. |
| `4. Clinical-Summary-Only (XGB)` | `23d` (demo + 5 vitals + 7 labs) | `0.6707` | `0.1682` | Clinical snapshot & sparse labs carry signal, but underperform raw multi-stat vital trajectories (`0.2369`). |
| `5. Physiological RGCN-12h Only` | `84 x 11` graph | `0.6730` | `0.1774` | Learns comparable AUROC directly from vital sequences & topology without demographic/lab inputs. |
| `6. RGCN Emb Only (XGB, 128d)` | `128d` frozen emb | `0.6741` | `0.1965` | GBDT head over 128-d frozen graph embeddings improves AUPRC (`0.1774 -> 0.1965`) without extra features. |
| `3. Vital-Values-Only (XGB)` | `42d` (stats + deltas, no masks) | `0.6848` | `0.2369` | Confirms **physiological vital values & deltas** drive the dominant predictive signal rather than missingness or time. |
| `7. RGCN Emb + Clinical Fusion (XGB, 137d)` | `137d` (`128 + 9`) | **`0.6931`** | **`0.2462`** | Combining frozen RGCN vital dynamics with `9` leak-free clinical summaries achieves the highest overall Validation AUPRC (`0.2462`). |

**Conclusion:** Prediction performance under Stage 3 is genuinely driven by **physiological vital-sign values/dynamics and clinical attributes** (`AUROC 0.67–0.69`, `AUPRC 0.18–0.25`), NOT by sampling timestamp leakage (`0.5273`) or measurement missingness alone (`0.6254`).

---

## 3. Generated Figures (`figures/`, PNG + SVG)

All `14` figure files (`7` PNG + `7` SVG) generated directly from `TRAINING_SUMMARY.json` / Validation predictions:
- [`figures/loss_curves.png`](figures/loss_curves.png) / `.svg`
- [`figures/val_auroc_auprc_curves.png`](figures/val_auroc_auprc_curves.png) / `.svg`
- [`figures/baseline_comparison.png`](figures/baseline_comparison.png) / `.svg`
- [`figures/roc_curves.png`](figures/roc_curves.png) / `.svg`
- [`figures/pr_curves.png`](figures/pr_curves.png) / `.svg`
- [`figures/confusion_matrices.png`](figures/confusion_matrices.png) / `.svg`
- [`figures/shortcut_control_comparison.png`](figures/shortcut_control_comparison.png) / `.svg`

---

## 4. Unresolved Limitations Before Journal Submission

1. **Preliminary Subset (`14,057 / 40,336`) & `776` Excluded Septic Admissions:** Generalizability to full official Challenge Sets A+B and early (`< 11h`) / late (`> 58h`) septic windows remains unverified until full-dataset validation runs.
2. **Untuned Validation Hyperparameters & Single Seed (`seed=42`):** Only default Stage 2 hyperparameters were tested here (`LightGBM` collapsed at iter `1`; GNN depth/LR/focal parameters were not tuned). Multi-seed variance (`42, 123, 456`) and Stage 4 dense `causal_rolling` clinical utility remain to be run on GPU.
3. **Uncalibrated Matched Probabilities:** High ECE (`0.26–0.34` under Focal Loss / `scale_pos_weight`) confirms probability calibration must be evaluated separately under rolling prevalence after prior correction in Stage 4.
4. **Test Set Remains Strictly Locked:** Zero Stage 3 numbers touch the `2,109`-patient Test split.
