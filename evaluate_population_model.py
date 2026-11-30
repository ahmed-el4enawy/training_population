"""
evaluate_population_model.py

Scientifically and statistically audited evaluation of the trained population-level
neural state-space model against the held-out SIM002 TEST cohort
(5 virtual subjects, 75 .pkl files, 825 seven-day trajectories,
27,225 non-overlapping 5-hour episodes, 1,663,200 timesteps).

Methodology strictly separates:
  A. Descriptive comparison of NN vs. Local ODE (window-level & subject-level).
  B. Descriptive comparison of NN vs. Published Paper Reference summary metrics
     (no formal inferential test against aggregate paper summaries).
  C. Cluster-aware subject-level paired analysis (K = 5 independent subjects, df = 4)
     using numerically stable scipy.stats.t.sf() and 90%/95% confidence intervals,
     explicitly labeled as exploratory due to small K = 5 sample size.
  D. Detailed TBR / hypoglycemia diagnostic breakdown.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from pickle import load
from typing import Dict, List, Tuple, Optional

import numpy as np
import scipy.stats as st
import torch

REPO_ROOT = Path(__file__).resolve().parent
T1DSIM_AI_SRC = REPO_ROOT / "T1DSim_AI" / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(T1DSIM_AI_SRC) not in sys.path:
    sys.path.insert(0, str(T1DSIM_AI_SRC))

from t1dsim_ai.population_model import CGMOHSUSimStateSpaceModel_V2
from t1dsim_ai.options import n_neurons_pop
from packed_population_model import PackedPopulationModel
from dataset_pipeline import (
    DEFAULT_DATASET_DIR,
    DEFAULT_CACHE_DIR,
    TRAJECTORY_LENGTH,
    TOTAL_PROBLEMS_PER_FILE,
    HELD_OUT_SUBJECTS_TEST,
    HELD_OUT_SUBJECTS_VAL,
    extract_subject_id_from_filename,
    validate_cache,
    load_cached_split,
    parse_single_pkl_file,
)
from train_population_model import ForwardEulerSimulatorPop, FramedWindowSampler

# ==============================================================================
# CONFIG & REFERENCE BENCHMARKS
# ==============================================================================
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "PopulationModel" / "population_model_05022024_epoch_15.pt"
DEFAULT_SCALER_DIR = REPO_ROOT / "models" / "PopulationModel"

SEQ_LEN = 61
TEST_OVERLAP = 0.0  # Non-overlapping 5-hour episodes (hop = 60 steps; 33 windows/trajectory)
EVAL_BATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TIR_LOW, TIR_HIGH = 70.0, 180.0
LEVEL2_HYPO = 54.0
MARGINS = {"TIR": 5.0, "TAR": 5.0, "TBR": 1.0, "LBGI": 0.5, "HBGI": 1.0, "MG": 10.0}
ALPHA = 0.05

# Published aggregate metrics from Roquemen-Echeverri et al. (arXiv:2508.05705)
PAPER_REFERENCE_METRICS = {
    "TIR": {"mean": 72.9, "std": 35.2, "unit": "%"},
    "TAR": {"mean": 23.1, "std": 36.3, "unit": "%"},
    "TBR": {"mean": 4.0, "std": 8.2, "unit": "%"},
    "LBGI": {"mean": 1.5, "std": 1.7, "unit": ""},
    "HBGI": {"mean": 4.2, "std": 6.2, "unit": ""},
    "MG": {"mean": 132.6, "std": 48.2, "unit": "mg/dL"},
}


# ==============================================================================
# Clinical Outcome Metrics (Consensus & Risk Indices)
# ==============================================================================
def window_outcomes_batch(bg: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute TIR, TAR, TBR, LBGI, HBGI, and MG per window of shape (N, T) in mg/dL."""
    tir = 100.0 * np.mean((bg >= TIR_LOW) & (bg <= TIR_HIGH), axis=1)
    tar = 100.0 * np.mean(bg > TIR_HIGH, axis=1)
    tbr = 100.0 * np.mean(bg < TIR_LOW, axis=1)

    bgc = np.clip(bg, 1.0, None)
    f_bg = 1.509 * (np.log(bgc) ** 1.084 - 5.381)
    r_bg = 10.0 * (f_bg ** 2)
    neg = f_bg < 0
    pos = ~neg
    n = bg.shape[1]
    lbgi = (r_bg * neg).sum(axis=1) / n
    hbgi = (r_bg * pos).sum(axis=1) / n

    return {"TIR": tir, "TAR": tar, "TBR": tbr, "LBGI": lbgi, "HBGI": hbgi, "MG": bg.mean(axis=1)}


# ==============================================================================
# Statistical Analysis (Cluster-Aware Subject Level + Numerically Stable TOST)
# ==============================================================================
def paired_tost(sim: np.ndarray, actual: np.ndarray, margin: float, alpha: float = ALPHA) -> Tuple:
    """
    Numerically stable paired TOST on an independent vector of paired units.
    Uses scipy.stats.t.sf() for both upper and lower tail probabilities to avoid
    catastrophic cancellation in 1 - t.cdf(...).
    """
    sim = np.asarray(sim, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    diff = sim - actual
    n = len(diff)
    if n < 2:
        return (float("nan"), float("nan"), float("nan"), float("nan"), 1.0, False)

    mean_diff = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))

    if se == 0.0:
        p_value = 0.0 if abs(mean_diff) < margin else 1.0
        return (
            float(sim.mean()), float(sim.std(ddof=1)),
            float(actual.mean()), float(actual.std(ddof=1)),
            p_value, p_value < alpha,
        )

    t1 = (mean_diff + margin) / se
    p1 = float(st.t.sf(t1, df=n - 1))   # H01: mu_diff <= -margin
    t2 = (mean_diff - margin) / se
    p2 = float(st.t.sf(-t2, df=n - 1))  # H02: mu_diff >= +margin (left tail P(T <= t2) = sf(-t2))

    p_value = max(p1, p2)
    return (
        float(sim.mean()), float(sim.std(ddof=1)),
        float(actual.mean()), float(actual.std(ddof=1)),
        p_value, bool(p_value < alpha),
    )


def subject_cluster_paired_analysis(
    sim_win: np.ndarray,
    act_win: np.ndarray,
    subject_ids_per_window: np.ndarray,
    margin: float,
    alpha: float = ALPHA,
) -> Dict:
    """
    Aggregate window-level paired outcomes to independent virtual subjects (K clusters)
    before computing cluster-aware standard errors, t-confidence intervals (df = K - 1),
    and exploratory subject-level TOST.

    Also computes the naive window-level SE solely to quantify the pseudoreplication
    inflation factor caused by treating correlated windows as independent.
    """
    sim_win = np.asarray(sim_win, dtype=np.float64)
    act_win = np.asarray(act_win, dtype=np.float64)
    diff_win = sim_win - act_win
    unique_subjects = sorted(set(subject_ids_per_window.tolist()))

    subj_sim_means = []
    subj_act_means = []
    subj_diff_means = []
    per_subject = {}

    for sid in unique_subjects:
        mask = (subject_ids_per_window == sid)
        s_m = float(sim_win[mask].mean())
        a_m = float(act_win[mask].mean())
        d_m = float(diff_win[mask].mean())
        subj_sim_means.append(s_m)
        subj_act_means.append(a_m)
        subj_diff_means.append(d_m)
        per_subject[sid] = {
            "n_windows": int(mask.sum()),
            "nn_mean": s_m,
            "local_ode_mean": a_m,
            "diff_mean": d_m,
        }

    subj_sim_arr = np.asarray(subj_sim_means, dtype=np.float64)
    subj_act_arr = np.asarray(subj_act_means, dtype=np.float64)
    subj_diff_arr = np.asarray(subj_diff_means, dtype=np.float64)

    k_subjects = len(unique_subjects)
    df = max(1, k_subjects - 1)

    naive_se = float(diff_win.std(ddof=1) / np.sqrt(len(diff_win))) if len(diff_win) > 1 else float("nan")
    subject_sd = float(subj_diff_arr.std(ddof=1)) if k_subjects > 1 else float("nan")
    subject_se = float(subject_sd / np.sqrt(k_subjects)) if k_subjects > 1 else float("nan")
    mean_diff = float(subj_diff_arr.mean())

    t_crit_90 = float(st.t.ppf(1.0 - alpha, df=df))
    t_crit_95 = float(st.t.ppf(1.0 - alpha / 2.0, df=df))

    ci_90 = [mean_diff - t_crit_90 * subject_se, mean_diff + t_crit_90 * subject_se] if np.isfinite(subject_se) else [float("nan"), float("nan")]
    ci_95 = [mean_diff - t_crit_95 * subject_se, mean_diff + t_crit_95 * subject_se] if np.isfinite(subject_se) else [float("nan"), float("nan")]

    _, _, _, _, p_tost_subj, within_margin_subj = paired_tost(subj_sim_arr, subj_act_arr, margin, alpha=alpha)

    se_inflation = float(subject_se / naive_se) if (naive_se > 0 and np.isfinite(subject_se)) else float("nan")

    return {
        "n_windows": int(len(diff_win)),
        "k_subjects": k_subjects,
        "df": df,
        "window_nn_mean": float(sim_win.mean()),
        "window_nn_std": float(sim_win.std(ddof=1)),
        "window_nn_median": float(np.median(sim_win)),
        "window_nn_iqr": float(np.percentile(sim_win, 75) - np.percentile(sim_win, 25)),
        "window_ode_mean": float(act_win.mean()),
        "window_ode_std": float(act_win.std(ddof=1)),
        "window_ode_median": float(np.median(act_win)),
        "window_ode_iqr": float(np.percentile(act_win, 75) - np.percentile(act_win, 25)),
        "window_diff_mean": float(diff_win.mean()),
        "window_diff_std": float(diff_win.std(ddof=1)),
        "naive_window_se_invalid": naive_se,
        "subject_nn_mean": float(subj_sim_arr.mean()),
        "subject_nn_std": float(subj_sim_arr.std(ddof=1)) if k_subjects > 1 else float("nan"),
        "subject_ode_mean": float(subj_act_arr.mean()),
        "subject_ode_std": float(subj_act_arr.std(ddof=1)) if k_subjects > 1 else float("nan"),
        "subject_diff_mean": mean_diff,
        "subject_diff_sd": subject_sd,
        "subject_cluster_se": subject_se,
        "se_inflation_factor_vs_naive": se_inflation,
        "ci_90_subject": ci_90,
        "ci_95_subject": ci_95,
        "exploratory_subject_tost_p": p_tost_subj,
        "exploratory_within_margin": bool(within_margin_subj),
        "per_subject": per_subject,
    }


def compute_tbr_diagnostics(
    sim_bg: np.ndarray,
    actual_bg: np.ndarray,
    subject_ids_per_window: np.ndarray,
) -> Dict:
    """Compute granular hypoglycemia (<70 and <54 mg/dL) diagnostic statistics."""
    ode_hypo_steps = actual_bg < TIR_LOW
    nn_hypo_steps = sim_bg < TIR_LOW
    ode_l2_steps = actual_bg < LEVEL2_HYPO
    nn_l2_steps = sim_bg < LEVEL2_HYPO

    ode_win_has_hypo = ode_hypo_steps.any(axis=1)
    nn_win_has_hypo = nn_hypo_steps.any(axis=1)

    tp = int(np.sum(ode_win_has_hypo & nn_win_has_hypo))
    fn = int(np.sum(ode_win_has_hypo & ~nn_win_has_hypo))
    fp = int(np.sum(~ode_win_has_hypo & nn_win_has_hypo))
    tn = int(np.sum(~ode_win_has_hypo & ~nn_win_has_hypo))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    hypo_diff_steps = (sim_bg - actual_bg)[ode_hypo_steps]
    cond_bias_mean = float(hypo_diff_steps.mean()) if hypo_diff_steps.size > 0 else float("nan")
    cond_bias_median = float(np.median(hypo_diff_steps)) if hypo_diff_steps.size > 0 else float("nan")
    timestep_recall = float(np.sum(ode_hypo_steps & nn_hypo_steps) / np.sum(ode_hypo_steps)) if np.any(ode_hypo_steps) else float("nan")

    per_subject_tbr = {}
    for sid in sorted(set(subject_ids_per_window.tolist())):
        m = (subject_ids_per_window == sid)
        ode_tbr = float(100.0 * np.mean(actual_bg[m] < TIR_LOW))
        nn_tbr = float(100.0 * np.mean(sim_bg[m] < TIR_LOW))
        per_subject_tbr[sid] = {
            "ode_tbr_pct": ode_tbr,
            "nn_tbr_pct": nn_tbr,
            "diff_pct_pts": nn_tbr - ode_tbr,
            "ode_l2_pct": float(100.0 * np.mean(actual_bg[m] < LEVEL2_HYPO)),
            "nn_l2_pct": float(100.0 * np.mean(sim_bg[m] < LEVEL2_HYPO)),
        }

    return {
        "ode_timestep_tbr_pct": float(100.0 * np.mean(ode_hypo_steps)),
        "nn_timestep_tbr_pct": float(100.0 * np.mean(nn_hypo_steps)),
        "ode_timestep_level2_pct": float(100.0 * np.mean(ode_l2_steps)),
        "nn_timestep_level2_pct": float(100.0 * np.mean(nn_l2_steps)),
        "episode_confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "episode_hypo_sensitivity": sensitivity,
        "episode_hypo_specificity": specificity,
        "timestep_hypo_recall": timestep_recall,
        "conditional_bg_bias_during_ode_hypo_mean": cond_bias_mean,
        "conditional_bg_bias_during_ode_hypo_median": cond_bias_median,
        "per_subject": per_subject_tbr,
    }


def _resolve_test_subject_ids(dataset_dir: Path, n_traj: int) -> Tuple[List[str], str]:
    """
    Resolve subject IDs per trajectory from SIM002/POPULATION/TEST/*.pkl filenames
    (matching dataset_pipeline.py's sorted order), verifying strict isolation from
    TRAIN/VAL subjects. Falls back to ordered held-out subject IDs if .pkl dir
    is unavailable during cache-only testing.
    """
    test_dir = dataset_dir / "SIM002" / "POPULATION" / "TEST"
    if test_dir.exists():
        test_files = sorted(list(test_dir.glob("*.pkl")))
        if len(test_files) * TOTAL_PROBLEMS_PER_FILE == n_traj:
            traj_sids: List[str] = []
            for f in test_files:
                sid = extract_subject_id_from_filename(f.name)
                if sid in HELD_OUT_SUBJECTS_VAL:
                    raise ValueError(f"Split contamination: VAL subject {sid} found in TEST dir!")
                traj_sids.extend([sid] * TOTAL_PROBLEMS_PER_FILE)
            return traj_sids, "verified_from_pkl_filenames"

    # Deterministic sorted order of the 5 held-out TEST subjects (15 files * 11 = 165 traj each)
    ordered_test_sids = sorted(HELD_OUT_SUBJECTS_TEST)
    if n_traj % len(ordered_test_sids) == 0:
        per_subj = n_traj // len(ordered_test_sids)
        traj_sids = []
        for sid in ordered_test_sids:
            traj_sids.extend([sid] * per_subj)
        return traj_sids, "inferred_from_sorted_heldout_subjects"

    return ["unknown"] * n_traj, "unknown"


# ==============================================================================
# Evaluation Execution
# ==============================================================================
def evaluate(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    scaler_dir: Path = DEFAULT_SCALER_DIR,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = EVAL_BATCH_SIZE,
    output_json: Optional[Path] = None,
    output_report: Optional[Path] = None,
) -> Dict:
    checkpoint_path = Path(checkpoint_path).resolve()
    scaler_dir = Path(scaler_dir).resolve()
    dataset_dir = Path(dataset_dir).resolve()
    cache_dir = Path(cache_dir).resolve()

    print("=" * 80)
    print("SIM002 HELD-OUT TEST EVALUATION (CLUSTER-AWARE SCIENTIFIC AUDIT)")
    print(f"Model Checkpoint: {checkpoint_path}")
    print(f"Scaler Directory: {scaler_dir}")
    print(f"Device:           {DEVICE}")
    print("=" * 80)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    # Load pre-fitted scalers read-only (TEST split is NEVER used for scaler fitting)
    scaler_states_path = scaler_dir / "scaler_states.pkl"
    scaler_inputs_path = scaler_dir / "scaler_inputs.pkl"
    if not scaler_states_path.exists() or not scaler_inputs_path.exists():
        raise FileNotFoundError(f"Scaler files missing in {scaler_dir}")

    with open(scaler_states_path, "rb") as fh:
        scaler_states = load(fh)
    with open(scaler_inputs_path, "rb") as fh:
        scaler_inputs = load(fh)

    # Load TEST split
    valid_cache, manifest = validate_cache(cache_dir)
    if valid_cache and "shapes" in manifest and "TEST_states" in manifest["shapes"]:
        print(f"Loading TEST data from memory-mapped cache: {cache_dir}")
        raw_x_test, raw_u_test, _ = load_cached_split(cache_dir, "TEST", mode="r")
        n_rows = raw_x_test.shape[0]
        n_traj = n_rows // TRAJECTORY_LENGTH
        x_raw_all = np.array(raw_x_test, dtype=np.float32)
        u_raw_all = np.array(raw_u_test, dtype=np.float32)
        data_source = f"cache ({cache_dir})"
    else:
        test_dir = dataset_dir / "SIM002" / "POPULATION" / "TEST"
        print(f"Loading TEST data directly from .pkl files: {test_dir}")
        test_files = sorted(list(test_dir.glob("*.pkl")))
        if len(test_files) == 0:
            raise FileNotFoundError(f"No .pkl test files found in {test_dir}")

        x_list, u_list = [], []
        for f in test_files:
            x_f, u_f, _ = parse_single_pkl_file(f, is_sim005=False)
            x_list.append(x_f)
            u_list.append(u_f)

        x_stacked = np.concatenate(x_list, axis=0)
        u_stacked = np.concatenate(u_list, axis=0)
        n_traj = x_stacked.shape[0]
        x_raw_all = x_stacked.reshape(-1, 10)
        u_raw_all = u_stacked.reshape(-1, 2)
        data_source = f"pkl_dir ({test_dir})"

    traj_subject_ids, subject_source = _resolve_test_subject_ids(dataset_dir, n_traj)
    unique_subjects = sorted(set(traj_subject_ids))
    print(f"Loaded {n_traj:,} TEST trajectories ({x_raw_all.shape[0]:,} timesteps) across {len(unique_subjects)} subjects: {unique_subjects}")

    # Scale test data using pre-fitted training scalers
    x_scaled = scaler_states.transform(x_raw_all).astype(np.float32)
    u_scaled = scaler_inputs.transform(u_raw_all).astype(np.float32)

    x_test_3d = x_scaled.reshape(n_traj, TRAJECTORY_LENGTH, 10)
    u_test_3d = u_scaled.reshape(n_traj, TRAJECTORY_LENGTH, 2)

    # Load model (supports official state_dict as well as packed resumable checkpoints)
    print(f"Loading model state dict from {checkpoint_path.name}...")
    official_model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    if "weight1" in state_dict and "weight2" in state_dict:
        model = PackedPopulationModel(official_model, n_neurons_pop)
        model.load_state_dict(state_dict)
    else:
        model = official_model
        model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    # Clamp CGM channel to physiological sensor bounds [40, 400] mg/dL matching T1DSim_AI ForwardEulerSimulator
    cgm_min_scaled = float((40.0 - scaler_states.center_[0]) / scaler_states.scale_[0])
    cgm_max_scaled = float((400.0 - scaler_states.center_[0]) / scaler_states.scale_[0])
    simulator = ForwardEulerSimulatorPop(model, ts=5.0, cgm_min=cgm_min_scaled, cgm_max=cgm_max_scaled).to(DEVICE)
    sampler = FramedWindowSampler(
        x_test_3d, u_test_3d, SEQ_LEN, overlap=TEST_OVERLAP, batch_size=batch_size,
        device=DEVICE, seed=0
    )
    all_pairs = sampler.pairs
    n_windows_total = len(all_pairs)
    window_subject_ids = np.array([traj_subject_ids[int(t_idx)] for t_idx in all_pairs[:, 0]])
    print(f"Evaluating {n_windows_total:,} non-overlapping 5-hour test episodes (hop={sampler.hop})...")

    sim_glucose_list = []
    actual_glucose_list = []

    t0 = time.time()
    with torch.no_grad():
        for b_start in range(0, n_windows_total, batch_size):
            b_end = min(b_start + batch_size, n_windows_total)
            batch_pairs = all_pairs[b_start:b_end]

            x0, u_batch, x_true = sampler.batch_from_pairs(batch_pairs)
            x_sim = simulator(x0, u_batch)

            y_sim_scaled = x_sim.cpu().numpy()[:, :, 0].T
            y_true_scaled = x_true.cpu().numpy()[:, :, 0].T

            y_sim_mgdl = y_sim_scaled * scaler_states.scale_[0] + scaler_states.center_[0]
            y_true_mgdl = y_true_scaled * scaler_states.scale_[0] + scaler_states.center_[0]

            sim_glucose_list.append(y_sim_mgdl)
            actual_glucose_list.append(y_true_mgdl)

    sim_elapsed = time.time() - t0
    print(f"Simulation completed in {sim_elapsed:.2f}s.")

    sim_bg_all = np.concatenate(sim_glucose_list, axis=0)
    actual_bg_all = np.concatenate(actual_glucose_list, axis=0)

    finite_mask = np.isfinite(sim_bg_all).all(axis=1) & np.isfinite(actual_bg_all).all(axis=1)
    n_nonfinite = int(np.sum(~finite_mask))
    if n_nonfinite > 0:
        print(f"WARNING: Excluded {n_nonfinite} window(s) containing NaN/Inf from evaluation metrics.")
    sim_bg = sim_bg_all[finite_mask]
    actual_bg = actual_bg_all[finite_mask]
    valid_subject_ids = window_subject_ids[finite_mask]

    sim_outcomes = window_outcomes_batch(sim_bg)
    actual_outcomes = window_outcomes_batch(actual_bg)

    print("\n" + "=" * 96)
    print("A. DESCRIPTIVE & CLUSTER-AWARE SUBJECT-LEVEL COMPARISON (K = {} SUBJECTS, df = {})".format(
        len(unique_subjects), max(1, len(unique_subjects) - 1)
    ))
    print("   NOTE: Subject-level TOST with K=5 (df=4) is EXPLORATORY ONLY. No inferential test vs. Paper Ref.")
    print("=" * 96)
    print(f"{'Metric':<7} {'Paper Ref':<18} {'Local ODE':<18} {'NN Twin':<18} {'Diff (Subj SE)':<20} {'90% CI (df=4)':<20} {'Expl. p'}")
    print("-" * 96)

    metrics_dict = {}
    for metric in ["TIR", "TAR", "TBR", "LBGI", "HBGI", "MG"]:
        sim_val = sim_outcomes[metric]
        act_val = actual_outcomes[metric]
        margin = MARGINS[metric]
        ref = PAPER_REFERENCE_METRICS[metric]

        stats = subject_cluster_paired_analysis(sim_val, act_val, valid_subject_ids, margin, alpha=ALPHA)
        stats["margin"] = margin
        stats["paper_reference"] = ref
        stats["nn_minus_paper_mean"] = float(stats["window_nn_mean"] - ref["mean"])
        stats["ode_minus_paper_mean"] = float(stats["window_ode_mean"] - ref["mean"])
        metrics_dict[metric] = stats

        ref_str = f"{ref['mean']:.1f} +/- {ref['std']:.1f}"
        loc_str = f"{stats['window_ode_mean']:.2f} +/- {stats['window_ode_std']:.2f}"
        sim_str = f"{stats['window_nn_mean']:.2f} +/- {stats['window_nn_std']:.2f}"
        diff_str = f"{stats['subject_diff_mean']:+.3f} ({stats['subject_cluster_se']:.3f})"
        ci_str = f"[{stats['ci_90_subject'][0]:+.2f}, {stats['ci_90_subject'][1]:+.2f}]"
        print(f"{metric:<7} {ref_str:<18} {loc_str:<18} {sim_str:<18} {diff_str:<20} {ci_str:<20} {stats['exploratory_subject_tost_p']:.4f}")

    tbr_diag = compute_tbr_diagnostics(sim_bg, actual_bg, valid_subject_ids)
    print("\n" + "=" * 96)
    print("B. TBR (<70 mg/dL) & HYPOGLYCEMIA DIAGNOSTICS")
    print("=" * 96)
    print(
        f"Timestep TBR (<70): ODE={tbr_diag['ode_timestep_tbr_pct']:.3f}% vs NN={tbr_diag['nn_timestep_tbr_pct']:.3f}% | "
        f"Level-2 (<54): ODE={tbr_diag['ode_timestep_level2_pct']:.3f}% vs NN={tbr_diag['nn_timestep_level2_pct']:.3f}%"
    )
    print(
        f"Hypo Episode Sensitivity={tbr_diag['episode_hypo_sensitivity']:.3f}, "
        f"Timestep Recall={tbr_diag['timestep_hypo_recall']:.3f}, "
        f"Conditional Bias during ODE<70={tbr_diag['conditional_bg_bias_during_ode_hypo_mean']:+.2f} mg/dL"
    )

    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "unknown"

    payload = {
        "metadata": {
            "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": git_sha,
            "checkpoint_path": str(checkpoint_path),
            "scaler_dir": str(scaler_dir),
            "data_source": data_source,
            "subject_id_source": subject_source,
            "device": str(DEVICE),
            "seq_len": SEQ_LEN,
            "hop": sampler.hop,
            "cgm_clamp_mgdl": [40.0, 400.0],
            "n_subjects": len(unique_subjects),
            "subjects": unique_subjects,
            "n_trajectories": n_traj,
            "n_timesteps_total": int(x_raw_all.shape[0]),
            "n_windows_total": n_windows_total,
            "n_windows_valid": int(sim_bg.shape[0]),
            "n_windows_nonfinite_excluded": n_nonfinite,
            "simulation_seconds": float(sim_elapsed),
            "statistical_note": (
                "Window-level observations (27,225 episodes) are clustered within 825 trajectories and "
                "K=5 virtual subjects. Subject-level paired t-intervals and exploratory TOST (df=4) "
                "use scipy.stats.t.sf(). Paper reference metrics are descriptive only (no formal test)."
            ),
        },
        "metrics": metrics_dict,
        "tbr_diagnostics": tbr_diag,
    }

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved machine-readable results to {output_json}")

    if output_report:
        generate_markdown_report(payload, output_report)
        print(f"Saved evaluation markdown report to {output_report}")

    return payload


def generate_markdown_report(payload: Dict, out_path: Path):
    meta = payload["metadata"]
    metrics = payload["metrics"]
    tbr = payload["tbr_diagnostics"]

    md = f"""# SIM002 Held-Out TEST Scientific Evaluation Report

**Evaluated At (UTC):** {meta['evaluated_at_utc']}  
**Git Commit:** `{meta['git_commit']}`  
**Checkpoint:** `{Path(meta['checkpoint_path']).name}`  
**Scaler Dir:** `{meta['scaler_dir']}`  
**Data Source:** `{meta['data_source']}`  
**CGM Sensor Clamp:** `{meta['cgm_clamp_mgdl']} mg/dL` (`ForwardEulerSimulatorPop`, `ts = 5.0 min`)  

---

## 1. Cohort Hierarchy & Data Integrity
- **Independent Virtual Subjects:** $K = {meta['n_subjects']}$ (`{', '.join(meta['subjects'])}`)
- **7-Day Trajectories:** {meta['n_trajectories']:,} ({meta['n_trajectories'] // max(1, meta['n_subjects']):,} per subject)
- **Non-Overlapping 5-Hour Episodes:** {meta['n_windows_valid']:,} valid / {meta['n_windows_total']:,} total (`SEQ_LEN={meta['seq_len']}`, `hop={meta['hop']}`, excluded non-finite: {meta['n_windows_nonfinite_excluded']})
- **Total Timesteps:** {meta['n_timesteps_total']:,}
- **Split & Scaler Integrity:** Held-out `SIM002 TEST` cohort was never used in training, validation, or `RobustScaler` fitting. Both Local ODE ground truth and NN rollouts are paired identically on the exact same windows.

---

## 2. Descriptive Comparison (Paper Reference vs. Local ODE vs. NN Digital Twin)
*Values reported across {meta['n_windows_valid']:,} windows (`mean ± SD`). Paper reference comparisons are strictly descriptive; no formal hypothesis test or equivalence claim is performed against published summary statistics.*

| Metric | Unit | Paper Ref ODE | Local ODE Truth | NN Digital Twin | NN − Local ODE | NN − Paper Ref |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for m in ["TIR", "TAR", "TBR", "LBGI", "HBGI", "MG"]:
        r = metrics[m]
        ref = r["paper_reference"]
        md += (
            f"| **{m}** | {ref['unit'] or '—'} | "
            f"{ref['mean']:.1f} ± {ref['std']:.1f} | "
            f"{r['window_ode_mean']:.3f} ± {r['window_ode_std']:.3f} | "
            f"{r['window_nn_mean']:.3f} ± {r['window_nn_std']:.3f} | "
            f"{r['window_diff_mean']:+.3f} | "
            f"{r['nn_minus_paper_mean']:+.3f} |\n"
        )

    md += f"""
---

## 3. Cluster-Aware Subject-Level Paired Analysis ($K = {meta['n_subjects']}$, $df = {meta['n_subjects'] - 1}$)
*To avoid pseudoreplication ($N = {meta['n_windows_valid']:,}$ correlated windows), paired differences $\\Delta = \\text{{NN}} - \\text{{Local ODE}}$ are aggregated to the $K = {meta['n_subjects']}$ independent virtual subjects. Confidence intervals and exploratory TOST use Student's $t$ with $df = {meta['n_subjects'] - 1}$ and `scipy.stats.t.sf()`. Because $K = {meta['n_subjects']}$ provides low statistical power and cannot robustly verify normality, TOST results here are **exploratory only** and must not be over-interpreted as confirmatory bioequivalence.*

| Metric | Exploratory Margin | Subject Diff Mean ± SD | Cluster SE ($df=4$) | Naive Window SE (Invalid) | SE Inflation Factor | 90% $t$-CI ($df=4$) | Exploratory TOST $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for m in ["TIR", "TAR", "TBR", "LBGI", "HBGI", "MG"]:
        r = metrics[m]
        ci90 = r["ci_90_subject"]
        md += (
            f"| **{m}** | $\\pm {r['margin']}$ | "
            f"{r['subject_diff_mean']:+.3f} ± {r['subject_diff_sd']:.3f} | "
            f"{r['subject_cluster_se']:.3f} | "
            f"{r['naive_window_se_invalid']:.4f} | "
            f"{r['se_inflation_factor_vs_naive']:.1f}× | "
            f"[{ci90[0]:+.3f}, {ci90[1]:+.3f}] | "
            f"`{r['exploratory_subject_tost_p']:.4f}` |\n"
        )

    cm = tbr["episode_confusion_matrix"]
    md += f"""
---

## 4. Detailed TBR (<70 mg/dL) & Hypoglycemia Diagnostic Analysis
- **Timestep Level-1 Hypoglycemia (<70 mg/dL):** Local ODE = `{tbr['ode_timestep_tbr_pct']:.3f}%` vs. NN = `{tbr['nn_timestep_tbr_pct']:.3f}%`
- **Timestep Level-2 Hypoglycemia (<54 mg/dL):** Local ODE = `{tbr['ode_timestep_level2_pct']:.3f}%` vs. NN = `{tbr['nn_timestep_level2_pct']:.3f}%`
- **Episode-Level Detection (`TBR > 0`):** `TP={cm['TP']}`, `FN={cm['FN']}`, `FP={cm['FP']}`, `TN={cm['TN']}` (Sensitivity = `{tbr['episode_hypo_sensitivity']:.3f}`, Specificity = `{tbr['episode_hypo_specificity']:.3f}`)
- **Timestep Hypoglycemia Recall:** `{tbr['timestep_hypo_recall']:.3f}`
- **Conditional Glucose Bias During ODE Hypoglycemia (`ODE < 70 mg/dL`):** Mean = `{tbr['conditional_bg_bias_during_ode_hypo_mean']:+.2f} mg/dL`, Median = `{tbr['conditional_bg_bias_during_ode_hypo_median']:+.2f} mg/dL`

| Subject ID | Local ODE TBR (%) | NN TBR (%) | Diff (NN − ODE) | Local ODE <54 (%) | NN <54 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for sid, sdata in tbr["per_subject"].items():
        md += (
            f"| `{sid}` | {sdata['ode_tbr_pct']:.3f}% | {sdata['nn_tbr_pct']:.3f}% | "
            f"{sdata['diff_pct_pts']:+.3f}% | {sdata['ode_l2_pct']:.3f}% | {sdata['nn_l2_pct']:.3f}% |\n"
        )

    infl_factors = [
        metrics[m]["se_inflation_factor_vs_naive"]
        for m in ["TIR", "TAR", "TBR", "LBGI", "HBGI", "MG"]
        if np.isfinite(metrics[m]["se_inflation_factor_vs_naive"])
    ]
    infl_range = (
        f"{min(infl_factors):.1f}×–{max(infl_factors):.1f}×"
        if infl_factors
        else "N/A"
    )
    tbr_m = metrics["TBR"]
    tbr_status = (
        "meets the exploratory ±1.0% margin"
        if tbr_m["exploratory_within_margin"]
        else "does not establish equivalence within the exploratory ±1.0% margin"
    )
    df_subj = max(meta["n_subjects"] - 1, 1)
    t_crit_95 = float(st.t.ppf(0.95, df=df_subj))

    md += f"""
---

## 5. Methodological Limitations & Conservative Conclusions
1. **Pseudoreplication Correction:** Naive window-level standard errors underestimate true subject-cluster uncertainty by {infl_range} across clinical metrics due to repeated trajectories and episodes within the same {meta['n_subjects']} virtual subjects.
2. **Small Independent Sample ($K = {meta['n_subjects']}$):** With only {meta['n_subjects']} held-out subjects ($df = {df_subj}$), formal equivalence testing has wide confidence intervals ($t_{{0.95, {df_subj}}} = {t_crit_95:.3f}$) and limited inferential power.
3. **No Formal Paper Equivalence Test:** Because raw subject/window distributions from Roquemen-Echeverri et al. are not available, comparisons to published paper values are strictly descriptive benchmarks.
4. **Hypoglycemia (TBR) Diagnostics:** Observed subject-level TBR difference is `{tbr_m['subject_diff_mean']:+.3f}%` (exploratory TOST $p = {tbr_m['exploratory_subject_tost_p']:.4f}$, which {tbr_status}). During true Local ODE hypoglycemia (`ODE < 70 mg/dL`), conditional glucose bias is `{tbr['conditional_bg_bias_during_ode_hypo_mean']:+.2f} mg/dL` with episode sensitivity `{tbr['episode_hypo_sensitivity']:.3f}` and timestep recall `{tbr['timestep_hypo_recall']:.3f}`.
"""
    out_path.write_text(md, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Scientifically Audited SIM002 TEST Evaluation")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT), help="Model checkpoint path")
    parser.add_argument("--scaler-dir", type=str, default=str(DEFAULT_SCALER_DIR), help="Path containing scalers")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Dataset root directory")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Cache directory")
    parser.add_argument("--batch-size", type=int, default=EVAL_BATCH_SIZE, help="Batch size")
    parser.add_argument("--output-json", type=str, default=None, help="Output JSON path")
    parser.add_argument("--output-report", type=str, default=None, help="Output Markdown report path")
    args = parser.parse_args()

    evaluate(
        checkpoint_path=Path(args.checkpoint),
        scaler_dir=Path(args.scaler_dir),
        dataset_dir=Path(args.dataset_dir),
        cache_dir=Path(args.cache_dir),
        batch_size=args.batch_size,
        output_json=Path(args.output_json) if args.output_json else None,
        output_report=Path(args.output_report) if args.output_report else None,
    )


if __name__ == "__main__":
    main()
