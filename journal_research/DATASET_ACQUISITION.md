# PhysioNet / CinC Challenge 2019 Dataset Provenance & Acquisition Guide

## 1. Local `Dataset.csv` Provenance Verification

Verified against the local `Dataset.csv` snapshot via [`data_validation.py`](data_validation.py) and provenance queries:

| Attribute | Local `Dataset.csv` | Official PhysioNet Challenge 2019 Release |
|---|---|---|
| Total patients | `14,057` (`~34.85%` subset) | `40,336` (`training_setA`: `20,336`; `training_setB`: `20,000`) |
| Hospital A attribution | `7,388` patients (`3,640` MICU, `3,748` SICU; `Patient_ID` span `2..20,636`) | `20,336` admissions (Hospital System A) |
| Hospital B attribution | `6,669` patients (`Unit1=NaN, Unit2=NaN`; `Patient_ID` span `1..20,643`) | `20,000` admissions (Hospital System B; unit IDs withheld) |
| Valid hourly records | `546,122` (`546,123` raw minus `1` truncated trailing row at `Hour=27` missing `Patient_ID`, `SepsisLabel`, `ICULOS`) | `1,552,210` hourly rows |
| Septic patients | `1,239` (`8.8141%`; `11,850` positive rows = `2.1698%`) | `2,932` (`7.27%`) across complete challenge sets |
| Schema | `44` columns (`40` clinical/demographic + `SepsisLabel`, `Hour`, `Unnamed: 0`, `Patient_ID`) | `41` native `.psv` columns per patient trajectory |

**Verified Label Semantics:** Empirical run-length auditing (`1,239/1,239` contiguous suffixes with positive lengths `6..10` hours, median `10` hours; `137` stays with `first_pos_idx == 0`) confirms that `SepsisLabel == 1` already begins at **$t_{\text{sepsis}} - 6\text{ hours}$**. Stage 1/2 anchors targets directly at `T_pred = first_pos_idx` (`TARGET_ADDITIONAL_SHIFT = 0`) and eliminates the conference pipeline's double shift to $t_{\text{sepsis}} - 12\text{ hours}$.

---

## 2. Explicit Scope, Exclusions, and Clinical Generalizability Boundaries

1. **Preliminary Benchmark Role:** We retain the existing **`14,057`-patient subset** (`Dataset.csv`) for Stage 2 baseline development, leakage ablation, and preliminary benchmarking while keeping final journal claims bounded to this cohort unless full-cohort training is run on official Sets A+B.
2. **Exclusion of `776` Septic Patients from Unpadded Common Support `[11..58]`:**
   - **`388` early-onset septic admissions (`first_pos_idx < 11`):** Include `137` stays flagged at `Hour = 0` ($t_{\text{sepsis}} \le 6\text{ h}$). Unpadded 12-hour history (`t >= 11`) cannot exist without lookback padding.
   - **`388` late-onset septic admissions (`first_pos_idx > 58`):** Occur past the `59h` non-septic stay truncation boundary (`12,813 / 12,818 = 99.96%` of controls in `Dataset.csv` end at length `<= 59h`). Including them in binary classification induces severe `ICULOS` shortcutting (`AUROC(ICULOS) = 0.7241` on Test).
   - **Retained common-support septic cohort:** `463 / 1,239` (`37.37%`) septic admissions (`320` Train / `77` Val / `66` Test).
3. **Generalizability Caveat:** Neither the `14,057`-patient subset nor the `[11..58]` common-support cohort may be claimed to represent the complete multi-hospital ICU population or ultra-early (`< 11h`) / prolonged-stay (`> 58h`) sepsis phenotypes without explicit sensitivity analyses (e.g., official `40,336`-patient replication and padded early-window ablations).

---

## 3. Prediction Framing & Censoring Rules

- **Risk-Set Eligibility (`risk_set_matched`):** At each septic onset coordinate `(pid, T_pred)` in `[11..58]`, exactly `K = 10` non-septic controls still observed in ICU at hour index `T_pred` (`stay_len > T_pred`) are sampled without hour bias (`AUROC(pred_idx) = 0.50`).
- **First-Warning Prediction vs. Continuous Shifted-Label Classification:**
  - Stage 2 targets **first-warning detection** (`y = 1` at `T_pred = first_pos_idx`, excluding post-alert rows `t > first_pos_idx` for septic patients).
  - By contrast, evaluating raw PhysioNet `SepsisLabel == 1` across `t > first_pos_idx` conflates pre-alert early detection with late/post-recognition monitoring; Stage 2 dense causal rolling evaluation explicitly strips post-alert hours so operational metrics (`patient_level_sensitivity`, `false_alarms_per_patient_day`, `advance_warning_time`) reflect genuine early warning.

---

## 4. Acquiring & Converting the Full Official 40,336-Patient Dataset (Sets A + B)

### 4.1 Feasibility Assessment
Expanding from `14,057` patients (`546,122` rows) to the official `40,336` patients (`1,552,210` rows across `training_setA` + `training_setB`) scales memory and preprocessing by `~2.84x`:
- Combined CSV size on disk: `~260–310 MB` (uncompressed).
- Prebuilt disk-cached graph tensors (`PyG Data` for `W=12`, 84 nodes): `~1.8 GB` for risk-set matched and `~6–10 GB` for dense rolling windows, readily supported on Google Colab GPU instances (Standard `T4 16GB` / High-RAM `51 GB` CPU RAM) or local workstations with `>= 16 GB` RAM.

### 4.2 Acquisition & Conversion Procedure
1. **Download Official Files:** Retrieve `training_setA.zip` (`20,336` `.psv` files) and `training_setB.zip` (`20,000` `.psv` files) from the official repository:
   - `https://physionet.org/content/challenge-2019/1.0.0/` (`training/` directory).
2. **Convert Pipe-Delimited `.psv` Files to Unified CSV (Local Only; NEVER Commit to Git):**
   ```python
   from pathlib import Path
   import pandas as pd

   frames = []
   # Offset Hospital B IDs by +100000 to guarantee globally unique Patient_IDs
   for set_name, offset in [("training_setA", 0), ("training_setB", 100000)]:
       for psv in sorted(Path(set_name).glob("p*.psv")):
           pid = int(psv.stem.lstrip("p")) + offset
           df_pt = pd.read_csv(psv, sep="|")
           df_pt.insert(0, "Hour", range(len(df_pt)))
           df_pt.insert(0, "Unnamed: 0", range(len(df_pt)))
           df_pt["Patient_ID"] = pid
           frames.append(df_pt)

   full_df = pd.concat(frames, ignore_index=True)
   full_df.to_csv("Dataset_Full40336.csv", index=False)
   ```
3. **Run Stage 1 Validation Before Training:** Execute `load_and_validate_dataset("Dataset_Full40336.csv")` to inspect stay-length distributions across complete Hospital A + B admissions before setting common-support boundaries for journal tables.
