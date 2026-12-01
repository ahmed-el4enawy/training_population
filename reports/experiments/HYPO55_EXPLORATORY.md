# Hypo55 Exploratory Training Experiment

- **Experiment Name:** Hypo55 Exploratory
- **Slurm Job Name:** `t1d_hypo55`
- **Launcher Script:** [`hpc_train_hypo55.sh`](../../hpc_train_hypo55.sh)
- **Output Directory:** `models/PopulationModel_hypo55_exploratory`
- **Experimental Variable:** `--hypo-penalty 5.5` (`hypo_penalty = 5.5` in `PopulationLoss.fit_penalty()`)
- **Status:** Configured and verified cleanly pre-training; **results are completely unknown until HPC training and evaluation are completed.** No claim is made that Hypo55 outperforms Baseline, Hypo5, or Hypo85.

---

## 1. Motivation & Experimental Context

During training-pipeline auditing (`EVALUATION_METHODOLOGY_AUDIT.md`, Q1 dynamics diagnostic, and sampling-retention audit), the Baseline population model (`hypo_penalty = 2.0`) showed systematic underprediction of hypoglycemia (`< 70 mg/dL`) while matching normoglycemic and hyperglycemic dynamics closely. Asymmetric fit-loss weighting in `PopulationLoss.fit_penalty()`—which weighted upward errors during hypoglycemia (`y_true <= 70 mg/dL`, `y_sim > y_true`) at `2.0x` versus `6.0x` for downward errors during hyperglycemia (`y_true >= 250 mg/dL`, `y_sim < y_true`)—was identified as the primary tractable cause.

To map the intermediate trade-off along this single scalar dimension without changing any other part of the pipeline, Hypo55 Exploratory tests `hypo_penalty = 5.5` slightly above Hypo5 (`5.0`) and below Hypo85 (`8.5`):

| Experiment | Launcher / Reference | Output Directory | `hypo_penalty` | Status in Local Repo |
| :--- | :--- | :--- | :---: | :--- |
| **Baseline** | `hpc_train.sh` | `models/PopulationModel_v2` | `2.0` (default) | Trained on HPC (baseline `TEST` audit summarized in `reports/sim002_test/EVALUATION_METHODOLOGY_AUDIT.md`) |
| **Hypo85** | Commit `4234b17` CLI (`--hypo-penalty 8.5`) | Isolated HPC directory | `8.5` | Executed and evaluated on HPC |
| **Hypo5** | `hpc_train_final_hypo5.sh` (commit `2b75674`) | `models/PopulationModel_final_hypo5` | `5.0` | Prepared on HPC workflow |
| **Hypo55 Exploratory** | `hpc_train_hypo55.sh` | `models/PopulationModel_hypo55_exploratory` | **`5.5`** | Configured locally; awaiting HPC training & evaluation |

---

## 2. Controlled Training Configuration

All training settings other than `--hypo-penalty 5.5` and `--output-dir models/PopulationModel_hypo55_exploratory` match the Baseline / Hypo5 configuration in `train_population_model.py`:

- **Architecture:** `PackedPopulationModel(CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop), n_feat=n_neurons_pop)` (`use_packed_model = True`; exports official `CGMOHSUSimStateSpaceModel_V2` state dict)
- **Simulation & Clamping:** `ForwardEulerSimulatorPop` (`ts = 5.0 min`, `Q1` clamped to scaled bounds corresponding to `[39.0, 401.0] mg/dL`)
- **Loss Function (`PopulationLoss`, Eqs. 5–9):**
  - `hypo_penalty = 5.5` (explicit CLI flag `--hypo-penalty 5.5`; baseline default `2.0` preserved in `train_population_model.py`)
  - Hyperglycemia downward-error penalty = `6.0` (unchanged); all other points = `1.0`
  - Consistency weight `ALPHA = 0.7`, barrier weight `BETA = 0.08`, `soft_penalty_reduction = "sum"`
  - `STATE_WEIGHTS = [5/24, 1/6, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/12, 1/24]` with `C1` (index `9`) masked in consistency MSE
- **Dataset & Preprocessing (`dataset_pipeline.py`):**
  - HPC `DATASET_DIR`: `/tmp/cugp012/GeneratedDataset_Job17983`
  - HPC `CACHE_DIR`: `/tmp/cugp012/cache`
  - Splits: `TRAIN` (`SIM002 TRAIN + SIM004 + filtered SIM005`), `VAL` (`SIM002 VALIDATION`, 5 held-out subjects), `TEST` (`SIM002 TEST`, strictly untouched during training and validation)
  - Scalers: Fresh `RobustScaler` fitted on raw `TRAIN` only (`use_reference_scalers = False`) and saved atomically inside `models/PopulationModel_hypo55_exploratory/`
- **Sampling & Optimization:**
  - `SEED = 0`, `SEQ_LEN = 61`, `TRAIN_OVERLAP = 0.75` (`hop = 15`), `TRAIN_SEQUENCE_LIMIT = 1_000_000`, `VAL_OVERLAP = 0.0` (`hop = 60`)
  - Optimizer: `Adam(lr=1e-3, weight_decay=0.0)` with `ExponentialLR(gamma=exp(-0.1))`
  - `batch_size = 128`, `max_epochs = 15`, `CHECKPOINT_POLICY = "final_epoch"`, `--run-validation` enabled

---

## 3. Isolation & Safety Guarantees

`hpc_train_hypo55.sh` isolates this exploratory run from Baseline, Hypo5, and Hypo85:

1. **Dedicated Output Directory:** `models/PopulationModel_hypo55_exploratory` stores its own `scaler_states.pkl`, `scaler_inputs.pkl`, `training_history.json`, `training_state_latest.pt`, and `population_model_trained.pt`.
2. **Overwrite / Resume Guard:** Preflight check fails immediately with exit code `1` if `models/PopulationModel_hypo55_exploratory` already exists.
3. **Environment Variable Sanitization:** Explicitly unsets `RESUME_CHECKPOINT`, `USE_REFERENCE_SCALERS`, `RUN_VALIDATION_DURING_FINAL_TRAINING`, `SOFT_PENALTY_REDUCTION`, `BENCHMARK_ONLY`, and `PREPARE_CACHE_ONLY` before setting `HYPO_PENALTY="5.5"`.
4. **Dedicated Slurm Logs:** Writes to `train_hypo55_%j.out` and `train_hypo55_%j.err`.

---

## 4. HPC Launch & Monitoring Instructions

On the HPC login node:

```bash
# 1. Pull latest changes cleanly
cd ~/training_population
git fetch origin
git status
git pull --ff-only origin main

# 2. Optional preflight checks before submitting
test ! -e models/PopulationModel_hypo55_exploratory && echo "Output dir clean"
head -n 25 hpc_train_hypo55.sh

# 3. Submit Slurm training job (main partition / gpu1 / a100_1g.20gb:1)
sbatch hpc_train_hypo55.sh
```

Monitoring during and after execution:

```bash
# Check queue / node status
squeue -u "$USER"

# Follow live job stdout/stderr (replace <JOB_ID> with assigned Slurm ID)
tail -f train_hypo55_<JOB_ID>.out
cat train_hypo55_<JOB_ID>.err

# Check accounting state after completion/interruption
sacct -j <JOB_ID> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList

# Inspect per-epoch VAL telemetry (use physical mg/dL metrics, not raw scaled L_fit)
cat models/PopulationModel_hypo55_exploratory/training_history.json
```

---

## 5. Validation Protocol & `SIM002 TEST` Integrity Note

- **Primary Analysis (`SIM002 VALIDATION` Only):** Evaluate Hypo55 convergence and hypoglycemia trade-offs using `training_history.json` (`val_tbr_nn` vs. `val_tbr_ode`, `val_hypo_cond_bias_mgdl`, `val_hypo_ep_sensitivity`, `val_hypo_ep_specificity`, `val_tir_nn`, `val_tar_nn`, `val_rmse_mgdl`). Do **not** compare raw `val_loss` / `val_l_fit` directly across `hypo_penalty = 2.0, 5.0, 5.5, 8.5` because changing `hypo_penalty` rescales `L_fit` on hypoglycemic points.
- **`SIM002 TEST` Integrity Acknowledgement:** `train_population_model.py` never accesses `SIM002 TEST` for training, scaler fitting, or per-epoch validation. However, because `SIM002 TEST` has already been inspected across prior Baseline, Hypo85, and Hypo5 evaluations, repeated comparisons against `SIM002 TEST` carry multiple-comparison / adaptive evaluation risk. Any eventual execution of `evaluate_population_model.py` on `models/PopulationModel_hypo55_exploratory` should strictly follow completion of training + `VAL` review, write to dedicated report filenames (e.g., `EVALUATION_RESULTS_HYPO55.json` / `EVALUATION_REPORT_HYPO55.md`), and remain strictly descriptive without hyperparameter retuning on `TEST`.

---

## 6. Local Verification Performed (Pre-HPC Execution)

- **Python compilation:** `python -m py_compile train_population_model.py tests/test_training_pipeline.py`
- **CLI inspection:** `python train_population_model.py --help` confirms `--hypo-penalty`, `--output-dir`, `--run-validation`
- **Automated unit & isolation suite (`unittest discover tests -v`):** 35 / 35 tests passing, including Hypo55 penalty weighting (`5.5x` hypo upward error, `1.0x` hypo downward error, `6.0x` hyper downward error), CLI propagation overriding ambient env vars while preserving all Hypo5/baseline settings, and strict LF / resource / isolation checks on `hpc_train_hypo55.sh`
- **No local training run and no `TEST` dataset access performed.**
