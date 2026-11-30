# SIM002 Held-Out TEST Evaluation — Scientific & Statistical Methodology Audit

**Scope:** Statistical, numerical, and reporting audit of `evaluate_population_model.py` (original preserved verbatim at [`scripts/archive/evaluate_population_model_v1.py`](../../scripts/archive/evaluate_population_model_v1.py)), `hpc_evaluate.sh`, and `tests/test_evaluation_metrics.py`.  
**Constraints Respected:** No model retraining, no checkpoint modification (`models/PopulationModel_v2/population_model_trained.pt` on HPC; `models/PopulationModel/*` locally), no dataset regeneration, no changes to `train_population_model.py` or `dataset_pipeline.py`, and no overwrites to existing `reports/sim002_test/` or prior HPC `EVALUATION_RESULTS.json` / `EVALUATION_REPORT.md` files.

---

## 1. Critical Statistical & Numerical Flaws Identified in `v1`

1. **Window-Level Pseudoreplication ($N = 27,225$ vs. $K = 5$ independent subjects):**
   - `evaluate_population_model_v1.py` ran `paired_tost()` across all `27,225` 5-hour episodes (`33 windows/trajectory × 165 trajectories/subject × 5 held-out TEST subjects`) with `df = 27,224`, treating repeated trajectories from the same 5 virtual patients as independent observations.
   - **Correction:** Added `subject_cluster_paired_analysis()` to aggregate paired episode differences ($\Delta = \text{NN} - \text{Local ODE}$) to the $K = 5$ independent virtual subjects (`df = 4`), reporting both 90% and 95% Student-$t$ confidence intervals, cluster-level SE, naive invalid SE, and SE inflation factor. Subject-level TOST with $K = 5$ is explicitly labeled **exploratory only** due to low power and wide critical value ($t_{0.95, 4} = 2.132$).

2. **Confused Hypothesis Framing vs. Published Paper Reference Metrics:**
   - The `v1` narrative risked conflating equivalence against the **Local ODE ground truth** with equivalence against the **published paper metrics** (Roquemen-Echeverri et al.).
   - **Correction:** `evaluate_population_model.py` and the generated report strictly separate:
     - **(A) Descriptive Window & Subject Comparison (NN vs. Local ODE)**
     - **(B) Strictly Descriptive Benchmark (NN vs. Published Paper Reference)** — no formal p-value or TOST equivalence test is claimed against published aggregate `mean ± std` summaries because raw paper subject/window arrays are unavailable.
     - **(C) Exploratory Cluster-Aware Subject-Level Paired Analysis (NN vs. Local ODE, $K = 5, df = 4$)**

3. **Numerical Instability in Upper-Tail $p$-Value Computation (`1 - st.t.cdf(...)`):**
   - `v1` used `1.0 - st.t.cdf(t1, df=n-1)` and `st.t.cdf(t2, df=n-1)`, which suffers from catastrophic floating-point cancellation for large $|t|$ statistics.
   - **Correction:** `paired_tost()` now uses `scipy.stats.t.sf(t1, df=n-1)` and `scipy.stats.t.sf(-t2, df=n-1)`, preventing tail cancellation under extreme $t$-statistics.

4. **Missing NaN/Inf Window Filtering Guard:**
   - Non-finite rollout values in any episode would propagate `NaN` across aggregate means and $t$-statistics silently.
   - **Correction:** Added explicit finite-value masking (`finite_mask`) per episode, tracking `n_windows_total`, `n_windows_valid`, and `n_windows_nonfinite_excluded` in both console/JSON and Markdown outputs.

5. **Lack of Clinical Hypoglycemia (`TBR < 70 mg/dL`) Diagnostic Granularity:**
   - Overall mean/window summaries hid asymmetric tail behavior during hypoglycemia. In the HPC evaluation baseline below, NN `TBR` (`1.219%`) was substantially lower than both Local ODE (`3.671%`) and Paper (`4.0%`).
   - **Correction:** Added `compute_tbr_diagnostics()` reporting Level-1 (`<70 mg/dL`) and Level-2 (`<54 mg/dL`) timestep rates, episode-level confusion matrix (`TP`, `FN`, `FP`, `TN`), episode sensitivity/specificity, timestep recall, conditional glucose bias (`NN − ODE`) during `ODE < 70 mg/dL`, and per-subject TBR breakdown, alongside `_resolve_test_subject_ids()` split-isolation verification against `HELD_OUT_SUBJECTS_VAL`.

---

## 2. Prior HPC Evaluation Baseline (Pre-Audit Reference — Unmodified)

From the completed HPC run on `models/PopulationModel_v2/population_model_trained.pt` (825 TEST trajectories, 5 virtual subjects, 27,225 non-overlapping 5-hour episodes, 1,663,200 timesteps):

| Metric | Paper Ref | Local ODE | NN (`v2` HPC) | Unit |
| :--- | :---: | :---: | :---: | :---: |
| **TIR** | `72.9` | `74.396` | `76.225` | % |
| **TAR** | `23.1` | `21.933` | `22.556` | % |
| **TBR** | `4.0` | `3.671` | `1.219` | % |
| **LBGI** | `1.5` | `1.390` | `1.220` | — |
| **HBGI** | `4.2` | `3.986` | `4.146` | — |
| **MG** | `132.6` | `132.118` | `133.067` | mg/dL |

*Note:* Cluster-aware SEs ($K=5, df=4$), conditional TBR diagnostics, and exploratory subject-level TOST for `models/PopulationModel_v2/population_model_trained.pt` require executing the updated `evaluate_population_model.py` on the HPC cluster where that checkpoint resides.

---

## 3. Files Modified / Added

- [`scripts/archive/evaluate_population_model_v1.py`](../../scripts/archive/evaluate_population_model_v1.py): Verbatim pre-audit backup.
- [`evaluate_population_model.py`](../../evaluate_population_model.py): Rewritten with separated descriptive/exploratory blocks, cluster-aware $K=5$ paired statistics, `st.t.sf()` TOST stability, finite-window guard, subject-ID isolation check, and TBR diagnostics.
- [`hpc_evaluate.sh`](../../hpc_evaluate.sh): Normalized LF endings and updated output paths to `--output-json EVALUATION_RESULTS_CORRECTED.json` and `--output-report EVALUATION_REPORT_CORRECTED.md` so prior `EVALUATION_RESULTS.json` and `EVALUATION_REPORT.md` on HPC remain intact.
- [`tests/test_evaluation_metrics.py`](../../tests/test_evaluation_metrics.py): Expanded to 5 targeted evaluation tests (clinical boundaries, `t.sf` extreme-tail stability, non-equivalence, cluster-level SE / pseudoreplication guard, TBR diagnostics & `TEST`/`VAL` split isolation).

---

## 4. Verification Summary & HPC Execution Command

- **Local Unit Tests:** `.\.venv\Scripts\python.exe -m unittest discover tests -v` passed **23 / 23 tests** (`OK`).
- **Local End-to-End Smoke Verification:** Executed `evaluate_population_model.py` against local Epoch-15 reference checkpoint (`models/PopulationModel/population_model_05022024_epoch_15.pt`) and 75 `.pkl` files (`825` TEST trajectories, `27,225` episodes, 5 subjects: `042006, 042007, 042011, 042012, 042013`) into a temporary directory — completed cleanly (`exit 0`, both JSON and Markdown report verified and temp files removed).

To produce the audited evaluation outputs on the HPC-trained checkpoint `models/PopulationModel_v2/population_model_trained.pt` without overwriting prior HPC outputs:

```bash
cd ~/training_population
git pull --ff-only origin main
sbatch hpc_evaluate.sh
```

This writes `EVALUATION_RESULTS_CORRECTED.json` and `EVALUATION_REPORT_CORRECTED.md` on HPC persistent storage while leaving `EVALUATION_RESULTS.json` and `EVALUATION_REPORT.md` untouched.
