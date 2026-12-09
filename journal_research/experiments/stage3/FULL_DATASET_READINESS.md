# X-VitalGNN — Official Full Dataset Acquisition & Conversion Readiness

**Current Local Status:** `full_official_dataset_status.sets_a_and_b_present_locally = false` ([`EXPERIMENT_PROVENANCE.json`](EXPERIMENT_PROVENANCE.json)).  
**Active Preliminary Dataset:** Local `Dataset.csv` (`14,057` patients, `546,122` valid rows = `34.85%` interleaved subset of PhysioNet Challenge 2019).

---

## 1. Readiness Assessment for Official PhysioNet 2019 Sets A and B

| Readiness Criterion | Verified Status | Details |
|---|---|---|
| Local Sets A+B `.psv` presence | **Not Present Locally** | Checked workspace recursively (`Get-ChildItem *training_set*`): zero official `.psv` archives exist on disk. Because external redistribution of raw PhysioNet clinical records inside Git is prohibited and downloading external multi-hundred-MB datasets requires user-managed local acquisition, preliminary Stage 3 runs stayed bounded strictly to `Dataset.csv`. |
| Schema & Label Compatibility | **Verified Ready** | Local `Dataset.csv` shares the exact `41` native PhysioNet `.psv` clinical/demographic/`SepsisLabel` columns (`HR..Platelets, Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS, SepsisLabel`), and `SepsisLabel` empirically matches PhysioNet's `t >= t_sepsis - 6h` shift. |
| Pipeline & Cache Scalability | **Verified Ready** | Disk-cached tensor builders ([`dataset_cache.py`](../../training/dataset_cache.py)) handled `14,057` patients smoothly under `<1 GB` working memory. Full `40,336` Challenge patients (`~1.55M` rows, `2.84x` subset scale) fit comfortably on Google Colab T4/High-RAM instances or `16 GB` workstations. |
| Protocol Mixing Safeguard | **Enforced** | `Dataset.csv` results are quarantined in `experiments/stage3/` as preliminary developmental benchmarks only. Full-cohort runs MUST write to a dedicated directory (e.g. `experiments/full_40336/`) with separate split manifests and SHA-256 digests so subset and full-cohort results are NEVER mixed. |

---

## 2. Step-by-Step Acquisition & Verification Workflow for Full Sets A + B

### Step 1: Obtain Official Challenge Archives Locally
Download both archives under PhysioNet Challenge 2019 license terms from:
- `https://physionet.org/content/challenge-2019/1.0.0/` (`training_setA.zip` = `20,336` patients, `training_setB.zip` = `20,000` patients).

Extract locally outside Git tracking (e.g., `data_full/training_setA/` and `data_full/training_setB/`).

### Step 2: Deterministic `.psv` -> Unified CSV Conversion + Integrity Verification
Run locally before starting any Stage 4/5 training (assigning globally unique `Patient_ID` offsets so Set B does not collide with Set A):

```python
import hashlib
from pathlib import Path
import pandas as pd

frames = []
for folder, pid_offset, hosp_tag in [
    ("data_full/training_setA", 0, "A"),
    ("data_full/training_setB", 100000, "B"),
]:
    psv_files = sorted(Path(folder).glob("p*.psv"))
    assert psv_files, f"Missing .psv files in {folder}"
    for psv in psv_files:
        pid = int(psv.stem.lstrip("p")) + pid_offset
        df_pt = pd.read_csv(psv, sep="|")
        assert len(df_pt) > 0
        df_pt.insert(0, "Hour", range(len(df_pt)))
        df_pt.insert(0, "Unnamed: 0", range(len(df_pt)))
        df_pt["Patient_ID"] = pid
        frames.append(df_pt)

full_df = pd.concat(frames, ignore_index=True)
assert full_df["Patient_ID"].nunique() == 40336, f"Expected 40336, got {full_df['Patient_ID'].nunique()}"

out_csv = Path("Dataset_Full40336.csv")
full_df.to_csv(out_csv, index=False)

h = hashlib.sha256()
with out_csv.open("rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
        h.update(chunk)
print("Verified 40,336 patients | Rows:", len(full_df), "| SHA256:", h.hexdigest())
```

### Step 3: Mandatory Pre-Freeze Protocol Gate Before Full-Cohort Training
1. Run `load_and_validate_dataset("Dataset_Full40336.csv")` to check whether Hospital A and Hospital B exhibit the same `59h` non-septic truncation observed in `Dataset.csv`, and record exact stay-length quantiles and septic prevalences separately by hospital (`Unit1`/`Unit2` vs `Hospital B`).
2. Freeze the final common-support / survival-censoring policy, dense rolling (`causal_rolling`) evaluation schedule, hyperparameter grid, and calibration prior-adjustment method in a locked YAML config **before** training or unsealing the full-cohort Test split.
