# X-VitalGNN Stage 1 — Dataset Validation Report

**Verification Status:** Executed against local `Dataset.csv` via [`run_stage1_validation.py`](run_stage1_validation.py) (`overall_all_checks_passed = true` in [`DATA_LEAKAGE_VERIFICATION.json`](DATA_LEAKAGE_VERIFICATION.json)).  
**Privacy Guarantee:** Zero `Patient_ID` values, raw patient trajectories, or individual clinical rows appear in this report or any tracked artifact; only aggregate statistics and SHA-256 split digests are recorded.

---

## 1. Source, Schema, and Structural Integrity

| Property | Measured Value | Official PhysioNet / CinC 2019 Benchmark Reference |
|---|---|---|
| Local file | `Dataset.csv` (gitignored, local workspace root) | PhysioNet / Computing in Cardiology Challenge 2019 |
| Raw dimensions | `(546,123, 44)` | 40 clinical/demographic/label features + `Patient_ID`, `Hour`, `Unnamed: 0` |
| Valid rows after key sanitization | `546,122` (exact `1` trailing truncated row removed at `Hour=27` with `Patient_ID=NaN`, `SepsisLabel=NaN`, `ICULOS=NaN`) | Complete `.psv` trajectories across `40,336` patients in full official release |
| Column schema match | `44/44` expected columns present (`0` missing, `0` extra) | `HR..Platelets` (34 clinical), `Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS` (6), `SepsisLabel` (1), plus export columns (`Unnamed: 0, Hour, Patient_ID`) |
| Unique ICU admissions (`Patient_ID`) | `14,057` (`~34.85%` subset of the full `40,336` official challenge admissions; ID range `1..20,643`, last stay truncated at `33` rows) | `40,336` total stays across Hospital A (`20,336`) and Hospital B (`20,000`) |
| Duplicate `(Patient_ID, Hour)` / `(Patient_ID, ICULOS)` | `0` / `0` | Strictly unique hourly timesteps |
| Sequence continuity (`diff != 1`) | `0` non-unit `Hour` jumps; `0` non-unit `ICULOS` jumps; `Unnamed: 0 == Hour` on `100%` of valid rows; all stays start at `Hour = 0` | Hourly resolution; `5,157` stays in subset begin at `ICULOS > 1` (admission-to-ICU delay before first recorded hour) |

### 1.1 ICU Unit Attribution Breakdown

| Subgroup | Patients | Septic Admissions | Non-Septic Admissions | Sepsis Prevalence |
|---|---:|---:|---:|---:|
| MICU (`Unit1 == 1`) | `3,640` | `386` | `3,254` | `10.6044%` |
| SICU (`Unit2 == 1`) | `3,748` | `143` | `3,605` | `3.8154%` |
| Both `Unit1 == 1` & `Unit2 == 1` | `0` | `0` | `0` | `—` |
| Unattributed (`Unit1, Unit2` NaN; Hospital B pattern) | `6,669` | `710` | `5,959` | `10.6463%` |
| **Total Cohort** | **`14,057`** | **`1,239`** | **`12,818`** | **`8.8141%`** |

Hourly row-level `SepsisLabel == 1` prevalence across all `546,122` valid rows is `2.1698%` (`11,850` positive rows vs. `534,272` negative rows).

---

## 2. Verification of PhysioNet `SepsisLabel` Semantics and the Double-Shifting Defect

### 2.1 Official PhysioNet 2019 Definition vs. Observed Empirical Signature

Per the official PhysioNet / Computing in Cardiology Challenge 2019 specification (Reyna et al.), for each septic stay with clinical Sepsis-3 onset time $t_{\text{sepsis}}$:
$$\text{SepsisLabel}(t) = 1 \iff t \ge t_{\text{sepsis}} - 6\text{ hours}$$
and Challenge trajectories are truncated shortly after $t_{\text{sepsis}}$ (typically $t_{\text{sepsis}} + 3$ hours), yielding a characteristic **9- to 10-hour contiguous positive suffix** at the end of every septic trajectory unless onset occurs in the first 6 hours ($t_{\text{sepsis}} \le 6$).

Empirical verification in `Dataset.csv`:
- **Contiguity:** `1,239 / 1,239` septic trajectories (`100%`) have `SepsisLabel == 1` contiguously from `first_pos_idx` through the final stay row (`sepsis_label_non_contiguous_stays = 0`).
- **Positive run-length distribution (`1,239` stays):**
  - `10` hours: `769` stays (`62.07%`)
  - `9` hours: `406` stays (`32.77%`)
  - `8` hours: `60` stays (`4.84%`)
  - `7` hours: `2` stays (`0.16%`)
  - `6` hours: `2` stays (`0.16%`)
- **Immediate-onset admissions (`first_pos_idx == 0`):** `137 / 1,239` stays (`11.06%`), corresponding to $t_{\text{sepsis}} \le 6\text{ h}$ under PhysioNet's early-shift rule.

This confirms **beyond ambiguity** that `SepsisLabel` in `Dataset.csv` **already incorporates the official 6-hour advance warning shift** ($t_{\text{sepsis}} - 6\text{ h}$).

### 2.2 Proof of Double-Shifting in the Conference Implementation

In the recovered conference code (`src/temporal_features.py` and original scripts), `first_pos_idx` was erroneously treated as raw clinical onset $t_{\text{sepsis}}$, and an **additional `PREDICTION_HORIZON = 6` hours was subtracted**, targeting `first_pos_idx - 6`:
- Effective target shifted from $t_{\text{sepsis}} - 6\text{ h}$ to **$t_{\text{sepsis}} - 12\text{ h}$**.
- Because a 12-hour historical lookback ending at `first_pos_idx - 6` required `first_pos_idx >= 17`, **`490 / 1,239` septic stays (`39.55%`) were silently excluded** (even at 6h lookback, `first_pos_idx >= 11` excludes `388` stays, whereas `first_pos_idx < 6` leaves `281` stays impossible to shift by 6h).
- **Stage 1 Correction:** Anchors positive targets directly at $T_{\text{pred}} = \text{first\_pos\_idx}$ (`TARGET_ADDITIONAL_SHIFT = 0`), cleanly targeting the PhysioNet-defined 6-hour advance warning horizon $t_{\text{sepsis}} - 6\text{ h}$.

---

## 3. Discovery of the Control Truncation / `ICULOS` Sampling Artifact

Forensic stay-length inspection uncovered why non-matched sampling yielded severe temporal shortcuts:

| Cohort Group | Length `< 12` h | Length `12..59` h | Length `> 59` h | Median (Mean) Length |
|---|---:|---:|---:|---:|
| Non-septic controls (`12,818`) | `132` (`1.03%`) | `12,681` (`98.93%`) | **`5` (`0.04%`)** | `39.0` h (`36.94` h) |
| Septic stays (`1,239`) | — | — | `~47.5%` extend past 58h (`388` have `first_pos_idx >= 59`) | `39.0` h (`58.60` h) |

Only **`5 / 12,818` (`0.04%`)** non-septic admissions exceed 59 hours (`154 / 12,818` exceed 58 hours), whereas **`388 / 1,239` (`31.32%`)** septic admissions have `first_pos_idx >= 59` (and `463` fall in `[11..58]`; `388` fall in `< 11`). Consequently:
- **Unrestricted hourly sampling (`t >= 11`):** Even under causal 1-hour rolling windows with zero backward-fill, `ICULOS` alone separates positive targets from controls with **`AUROC(ICULOS) = 0.7289` (Train), `0.7402` (Val), `0.7241` (Test)** purely due to post-58h control censoring. (In the conference stride-12 pipeline, modulo-12 grid asymmetry + full-stay sampling raised `ICULOS` Test AUROC further to `0.9433`.)
- **Pre-truncation common support (`t in [11..58]`) with exact-hour risk-set matching (`K = 10`):** Matches every case at $T_{\text{pred}}$ with 10 controls still under ICU observation at the identical index $T_{\text{pred}}$, neutralizing `AUROC(pred_idx)` to **`0.5000`** across all splits and `AUROC(ICULOS)` to **`0.5008` (Train) / `0.5091` (Val) / `0.4926` (Test)**.

---

## 4. Vital-Sign Missingness and Training-Only Imputation Statistics

Missingness fractions across all `546,122` valid hourly rows (`COHORT_STATISTICS.csv`):

| Vital Sign | Missing Rate | Train Median (`N=9,839` pts, `381,526` rows) | Train Mean | Train Std |
|---|---:|---:|---:|---:|
| `HR` | `7.7131%` | `84.0` | `85.0101` | `17.0504` |
| `O2Sat` | `12.0493%` | `98.0` | `97.2536` | `2.9302` |
| `Temp` | `66.2143%` | `37.06` | `37.0329` | `0.7840` |
| `SBP` | `15.2352%` | `119.0` | `121.2335` | `21.5274` |
| `MAP` | `10.1801%` | `77.0` | `78.9801` | `15.0702` |
| `DBP` | `47.8743%` | `59.0` | `60.3078` | `12.6653` |
| `Resp` | `9.7868%` | `18.0` | `18.7876` | `5.3643` |

Note high intermittency in `Temp` (`66.2%`) and `DBP` (`47.9%`), reinforcing the necessity of **causal forward-fill + training-median fallback** paired with explicit observation masks rather than `.bfill()`.

---

## 5. Known Dataset Limitations & Unresolved Provenance Constraints

1. **Subset Provenance:** `Dataset.csv` contains `14,057` patients (`IDs 1..20,643`), representing a subset of PhysioNet Challenge 2019 rather than all `40,336` patients, and terminates mid-stay (`33` rows) on the final patient followed by 1 truncated row.
2. **Non-Septic Length Censoring at `59h`:** `99.96%` of non-septic controls end at `<= 59` hours. Any binary classifier trained on unfiltered `>= 59h` windows in this file will inherit structural length confounding unless restricted to common support (`[11..58]`) or evaluated with explicit censoring-aware survival framing.
3. **Subgroup Exclusion Outside `[11..58]`:** Requiring unpadded 12-hour history (`t >= 11`) within common support excludes `388` early-onset septic stays (`first_pos_idx < 11`, including `137` immediate `first_pos_idx == 0` stays) and `388` late-onset stays (`first_pos_idx > 58`), retaining `463` common-support septic stays (`320` Train / `77` Val / `66` Test). Early/late strata are documented transparently and will require sensitivity analysis (e.g., masked-padding ablations in later stages).
4. **High Lab Sparsity & Unattributed Unit Metadata:** Core laboratory features (`Lactate`, `Bilirubin_total`, `TroponinI`, `Fibrinogen`) are only available intermittently; `6,669` stays originate from Hospital B with `Unit1 = Unit2 = NaN`.
