#!/usr/bin/env python3
"""
scripts/diagnose_training_hypo_hpc.py

Read-only HPC training & validation pipeline diagnostic for investigating
hypoglycemia (TBR < 70 mg/dL) under-prediction without touching TEST data.

Analyzes:
  1. Cached TRAIN (segmented by SIM002/SIM004/SIM005), 1M FramedWindowSampler pool,
     and VAL distributions directly from memory-mapped binary cache.
  2. Fitted RobustScaler parameters vs official reference scalers and empirical
     state floors (state_min).
  3. PopulationLoss component shares and parameter gradient norms on TRAIN/VAL
     batches using the trained checkpoint (L_fit ranges, per-state MSE, and
     soft barrier penalty under both 'sum' and 'mean' reductions).
  4. SIM002 VALIDATION 10-state rollout residuals across horizon and glycemic zone
     (excluding t=0 anchor steps from diagnostic bias).
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from pickle import load
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
T1DSIM_AI_SRC = REPO_ROOT / "T1DSim_AI" / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(T1DSIM_AI_SRC) not in sys.path:
    sys.path.insert(0, str(T1DSIM_AI_SRC))

from t1dsim_ai.population_model import CGMOHSUSimStateSpaceModel_V2
from t1dsim_ai.options import n_neurons_pop
from packed_population_model import PackedPopulationModel
from dataset_pipeline import (
    DEFAULT_CACHE_DIR,
    STATE_ORDER,
    TRAJECTORY_LENGTH,
    validate_cache,
    load_cached_split,
)
from train_population_model import (
    ALPHA,
    BETA,
    BATCH_SIZE,
    C1_INDEX,
    DEFAULT_OUTPUT_DIR,
    MODEL_FILENAME,
    SEED,
    SEQ_LEN,
    STATE_WEIGHTS,
    TRAIN_OVERLAP,
    TRAIN_SEQUENCE_LIMIT,
    VAL_OVERLAP,
    ForwardEulerSimulatorPop,
    FramedWindowSampler,
    compute_clinical_rollout_metrics,
    compute_state_min_memmap,
)


def _segment_cgm_stats(x_flat: np.ndarray, start_traj: int, end_traj: int, hop: int) -> Dict:
    """Compute step-level and window-level glycemic statistics for a trajectory slice."""
    r0 = start_traj * TRAJECTORY_LENGTH
    r1 = end_traj * TRAJECTORY_LENGTH
    n_traj = end_traj - start_traj
    if n_traj <= 0:
        return {"n_trajectories": 0}

    cgm = np.asarray(x_flat[r0:r1, 0], dtype=np.float32).reshape(n_traj, TRAJECTORY_LENGTH)
    total_steps = cgm.size
    dcgm = np.diff(cgm, axis=1)

    starts = np.arange(0, TRAJECTORY_LENGTH - SEQ_LEN + 1, hop)
    w_idx = starts[:, None] + np.arange(SEQ_LEN)[None, :]
    win_total = 0
    win_lt70 = 0
    win_lt54 = 0
    win_ge250 = 0
    chunk_traj = 2000
    for s in range(0, n_traj, chunk_traj):
        e = min(s + chunk_traj, n_traj)
        wc = cgm[s:e][:, w_idx]
        win_total += wc.shape[0] * wc.shape[1]
        win_lt70 += int((wc < 70.0).any(axis=2).sum())
        win_lt54 += int((wc < 54.0).any(axis=2).sum())
        win_ge250 += int((wc >= 250.0).any(axis=2).sum())

    # Subsample 2M points max for percentile accuracy without huge sort memory
    flat_cgm = cgm.ravel()
    step = max(1, flat_cgm.size // 2_000_000)
    q = np.percentile(flat_cgm[::step], [1, 5, 10, 25, 50, 75, 90, 95, 99])

    return {
        "n_trajectories": int(n_traj),
        "n_timesteps": int(total_steps),
        "step_pct_lt54": float(100.0 * np.mean(cgm < 54.0)),
        "step_pct_lt70": float(100.0 * np.mean(cgm < 70.0)),
        "step_pct_70_180": float(100.0 * np.mean((cgm >= 70.0) & (cgm <= 180.0))),
        "step_pct_gt180": float(100.0 * np.mean(cgm > 180.0)),
        "step_pct_ge250": float(100.0 * np.mean(cgm >= 250.0)),
        "step_pct_rapid_drop_le_neg10_per_5min": float(100.0 * np.mean(dcgm <= -10.0)),
        "candidate_windows_count": int(win_total),
        "window_pct_has_lt70": float(100.0 * win_lt70 / max(1, win_total)),
        "window_pct_has_lt54": float(100.0 * win_lt54 / max(1, win_total)),
        "window_pct_has_ge250": float(100.0 * win_ge250 / max(1, win_total)),
        "cgm_quantiles_p1_5_10_25_50_75_90_95_99": [float(v) for v in q],
    }


def _grad_norm(model: torch.nn.Module, scalar_loss: torch.Tensor) -> float:
    """Compute global L2 parameter gradient norm for a scalar loss component."""
    model.zero_grad(set_to_none=True)
    if not scalar_loss.requires_grad:
        return 0.0
    scalar_loss.backward(retain_graph=True)
    sq_sum = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq_sum += float(torch.sum(p.grad.detach() ** 2).item())
    return float(np.sqrt(sq_sum))


def run_diagnosis(
    cache_dir: Path,
    model_dir: Path,
    ref_scaler_dir: Path,
    out_dir: Path,
    train_eval_batches: int = 128,
    batch_size: int = BATCH_SIZE,
) -> Dict:
    t0 = time.time()
    cache_dir = Path(cache_dir).resolve()
    model_dir = Path(model_dir).resolve()
    ref_scaler_dir = Path(ref_scaler_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    valid, manifest = validate_cache(cache_dir)
    if not valid or manifest is None:
        raise RuntimeError(f"Valid cache required in {cache_dir}")

    # Load ONLY TRAIN and VAL (never TEST)
    raw_x_train, raw_u_train, _ = load_cached_split(cache_dir, "TRAIN", mode="r")
    raw_x_val, raw_u_val, _ = load_cached_split(cache_dir, "VAL", mode="r")

    counts = manifest["trajectory_counts"]
    n_s2 = int(counts.get("sim002_train_trajectories", 0))
    n_s4 = int(counts.get("sim004_train_trajectories", 0))
    n_s5 = int(counts.get("sim005_train_trajectories", 0))
    n_train_traj = int(counts["train_trajectories"])
    n_val_traj = int(counts["val_trajectories"])

    print("1/4 Auditing TRAIN and VAL raw distributions (TEST untouched)...")
    dist_audit = {
        "TRAIN_ALL": _segment_cgm_stats(raw_x_train, 0, n_train_traj, hop=15),
        "SIM002_TRAIN": _segment_cgm_stats(raw_x_train, 0, n_s2, hop=15),
        "SIM004_TRAIN": _segment_cgm_stats(raw_x_train, n_s2, n_s2 + n_s4, hop=15),
        "SIM005_TRAIN": _segment_cgm_stats(raw_x_train, n_s2 + n_s4, n_train_traj, hop=15),
        "SIM002_VAL": _segment_cgm_stats(raw_x_val, 0, n_val_traj, hop=60),
    }

    # Exact reproduction of FramedWindowSampler(seed=0, max_sequences=1_000_000) subsampling mix
    train_starts = np.arange(0, TRAJECTORY_LENGTH - SEQ_LEN + 1, 15)
    total_cand = n_train_traj * len(train_starts)
    rng = np.random.RandomState(SEED)
    if total_cand > TRAIN_SEQUENCE_LIMIT:
        chosen_flat = rng.choice(total_cand, size=int(TRAIN_SEQUENCE_LIMIT), replace=False)
        chosen_traj = chosen_flat // len(train_starts)
        dist_audit["1M_SUBSAMPLE_SOURCE_SHARE"] = {
            "total_candidate_windows": int(total_cand),
            "kept_windows": int(TRAIN_SEQUENCE_LIMIT),
            "kept_fraction": float(TRAIN_SEQUENCE_LIMIT / total_cand),
            "sim002_pct": float(100.0 * np.mean(chosen_traj < n_s2)),
            "sim004_pct": float(100.0 * np.mean((chosen_traj >= n_s2) & (chosen_traj < n_s2 + n_s4))),
            "sim005_pct": float(100.0 * np.mean(chosen_traj >= n_s2 + n_s4)),
        }

    # Load fitted vs reference scalers
    print("2/4 Auditing scalers and empirical state floors...")
    with open(model_dir / "scaler_states.pkl", "rb") as fh:
        ss_v2 = load(fh)
    with open(model_dir / "scaler_inputs.pkl", "rb") as fh:
        si_v2 = load(fh)
    ref_scalers = {}
    if (ref_scaler_dir / "scaler_states.pkl").exists():
        with open(ref_scaler_dir / "scaler_states.pkl", "rb") as fh:
            ss_ref = load(fh)
        with open(ref_scaler_dir / "scaler_inputs.pkl", "rb") as fh:
            si_ref = load(fh)
        ref_scalers = {
            "states_center": [float(v) for v in ss_ref.center_],
            "states_scale": [float(v) for v in ss_ref.scale_],
            "inputs_center": [float(v) for v in si_ref.center_],
            "inputs_scale": [float(v) for v in si_ref.scale_],
        }

    # Load scaled TRAIN & VAL caches (or transform raw if scaled cache absent)
    scaled_train_x_path = cache_dir / "TRAIN_states_scaled.dat"
    scaled_train_u_path = cache_dir / "TRAIN_inputs_scaled.dat"
    scaled_val_x_path = cache_dir / "VAL_states_scaled.dat"
    scaled_val_u_path = cache_dir / "VAL_inputs_scaled.dat"

    train_rows = n_train_traj * TRAJECTORY_LENGTH
    val_rows = n_val_traj * TRAJECTORY_LENGTH

    if scaled_train_x_path.exists() and scaled_val_x_path.exists():
        x_train_scaled = np.memmap(scaled_train_x_path, dtype=np.float32, mode="r", shape=(train_rows, 10))
        u_train_scaled = np.memmap(scaled_train_u_path, dtype=np.float32, mode="r", shape=(train_rows, 2))
        x_val_scaled = np.array(np.memmap(scaled_val_x_path, dtype=np.float32, mode="r", shape=(val_rows, 10)), copy=True)
        u_val_scaled = np.array(np.memmap(scaled_val_u_path, dtype=np.float32, mode="r", shape=(val_rows, 2)), copy=True)
    else:
        x_train_scaled = ss_v2.transform(raw_x_train).astype(np.float32)
        u_train_scaled = si_v2.transform(raw_u_train).astype(np.float32)
        x_val_scaled = ss_v2.transform(raw_x_val).astype(np.float32)
        u_val_scaled = si_v2.transform(raw_u_val).astype(np.float32)

    state_min = compute_state_min_memmap(x_train_scaled, 10)
    state_min[C1_INDEX] = float((0.0 - ss_v2.center_[C1_INDEX]) / ss_v2.scale_[C1_INDEX])

    # Measure how often raw/scaled VAL states sit right on empirical floor (+-0.01 scaled units)
    near_floor_val_pct = [
        float(100.0 * np.mean(x_val_scaled[:, i] <= float(state_min[i]) + 0.01))
        for i in range(10)
    ]

    lim_inf = float((70.0 - ss_v2.center_[0]) / ss_v2.scale_[0])
    lim_sup = float((250.0 - ss_v2.center_[0]) / ss_v2.scale_[0])
    cgm_min = float((39.0 - ss_v2.center_[0]) / ss_v2.scale_[0])
    cgm_max = float((401.0 - ss_v2.center_[0]) / ss_v2.scale_[0])

    scaler_audit = {
        "state_names": STATE_ORDER,
        "v2_states_center": [float(v) for v in ss_v2.center_],
        "v2_states_scale": [float(v) for v in ss_v2.scale_],
        "v2_inputs_center": [float(v) for v in si_v2.center_],
        "v2_inputs_scale": [float(v) for v in si_v2.scale_],
        "ref_scalers": ref_scalers,
        "lim_inferior_70_scaled": lim_inf,
        "lim_superior_250_scaled": lim_sup,
        "cgm_clamp_39_401_scaled": [cgm_min, cgm_max],
        "state_min_scaled": [float(v) for v in state_min],
        "val_pct_near_floor_within_0_01": dict(zip(STATE_ORDER, near_floor_val_pct)),
    }

    # Load trained model
    print(f"3/4 Auditing loss & gradient decomposition on trained checkpoint ({device})...")
    ckpt_path = model_dir / MODEL_FILENAME
    official_model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    if "weight1" in sd and "weight2" in sd:
        model = PackedPopulationModel(official_model, n_neurons_pop)
        model.load_state_dict(sd)
    else:
        model = official_model
        model.load_state_dict(sd)
    model.to(device)
    model.eval()

    simulator = ForwardEulerSimulatorPop(model, ts=5.0, cgm_min=cgm_min, cgm_max=cgm_max).to(device)
    floor_t = torch.tensor(state_min, dtype=torch.float32, device=device)
    w_t = torch.tensor(STATE_WEIGHTS, dtype=torch.float32, device=device)

    x_train_3d = x_train_scaled.reshape(n_train_traj, TRAJECTORY_LENGTH, 10)
    u_train_3d = u_train_scaled.reshape(n_train_traj, TRAJECTORY_LENGTH, 2)
    x_val_3d = x_val_scaled.reshape(n_val_traj, TRAJECTORY_LENGTH, 10)
    u_val_3d = u_val_scaled.reshape(n_val_traj, TRAJECTORY_LENGTH, 2)

    train_sampler = FramedWindowSampler(
        x_train_3d, u_train_3d, SEQ_LEN, TRAIN_OVERLAP, batch_size, device,
        seed=SEED, max_sequences=TRAIN_SEQUENCE_LIMIT,
    )
    val_sampler = FramedWindowSampler(
        x_val_3d, u_val_3d, SEQ_LEN, VAL_OVERLAP, batch_size, device, seed=SEED + 1
    )

    # Gradient & loss component audit over sample of TRAIN batches
    grad_stats = {
        "n_batches": min(train_eval_batches, train_sampler.n_batches_per_epoch()),
        "l_fit_total": [], "l_fit_hypo_weighted_share": [], "l_fit_hyper_weighted_share": [],
        "l_fit_mid_weighted_share": [],
        "l_cons_mse": [], "l_cons_soft_sum": [], "l_cons_soft_mean": [],
        "mse_per_state": np.zeros(10, dtype=np.float64),
        "soft_sum_per_state": np.zeros(10, dtype=np.float64),
        "soft_mean_per_state": np.zeros(10, dtype=np.float64),
        "pred_pct_below_floor": np.zeros(10, dtype=np.float64),
        "grad_norm_fit_hypo": [], "grad_norm_fit_hyper": [], "grad_norm_fit_mid": [],
        "grad_norm_cons_mse": [], "grad_norm_soft_sum": [], "grad_norm_soft_mean": [],
    }
    n_gb = grad_stats["n_batches"]
    for b_i in range(n_gb):
        need_grads = (b_i < 16)
        with torch.set_grad_enabled(need_grads):
            x0, u_b, x_true = train_sampler.next_batch()
            x_sim = simulator(x0, u_b)
            y_sim = x_sim[1:, :, [0]]
            y_true = x_true[1:, :, [0]]

            sq_err = (y_sim - y_true) ** 2
            m_hypo = y_true <= lim_inf
            m_hyper = y_true >= lim_sup
            m_mid = ~(m_hypo | m_hyper)

            pen = torch.ones_like(y_true)
            pen[torch.logical_and(m_hypo, y_sim > y_true)] = 2.0
            pen[torch.logical_and(m_hyper, y_sim < y_true)] = 6.0

            n_elems = float(y_true.numel())
            l_fit_hypo = torch.sum(sq_err * pen * m_hypo) / n_elems
            l_fit_hyper = torch.sum(sq_err * pen * m_hyper) / n_elems
            l_fit_mid = torch.sum(sq_err * pen * m_mid) / n_elems
            l_fit = l_fit_hypo + l_fit_hyper + l_fit_mid

            err = x_sim[1:] - x_true[1:]
            mse_ps = torch.mean(err ** 2, dim=(0, 1))
            mse_mask = torch.ones_like(mse_ps)
            mse_mask[C1_INDEX] = 0.0
            mse_ps = mse_ps * mse_mask

            soft_viol = torch.clamp(-(x_sim[1:] - floor_t), min=0.0)
            soft_sum_ps = torch.sum(soft_viol, dim=(0, 1))
            soft_mean_ps = torch.mean(soft_viol, dim=(0, 1))

            l_cons_mse = ALPHA * torch.sum(w_t * mse_ps)
            l_cons_soft_sum = ALPHA * BETA * torch.sum(w_t * soft_sum_ps)
            l_cons_soft_mean = ALPHA * BETA * torch.sum(w_t * soft_mean_ps)

            ft = max(1e-12, float(l_fit.item()))
            grad_stats["l_fit_total"].append(float(l_fit.item()))
            grad_stats["l_fit_hypo_weighted_share"].append(float(l_fit_hypo.item()) / ft)
            grad_stats["l_fit_hyper_weighted_share"].append(float(l_fit_hyper.item()) / ft)
            grad_stats["l_fit_mid_weighted_share"].append(float(l_fit_mid.item()) / ft)
            grad_stats["l_cons_mse"].append(float(l_cons_mse.item()))
            grad_stats["l_cons_soft_sum"].append(float(l_cons_soft_sum.item()))
            grad_stats["l_cons_soft_mean"].append(float(l_cons_soft_mean.item()))

            grad_stats["mse_per_state"] += mse_ps.detach().cpu().numpy() / n_gb
            grad_stats["soft_sum_per_state"] += soft_sum_ps.detach().cpu().numpy() / n_gb
            grad_stats["soft_mean_per_state"] += soft_mean_ps.detach().cpu().numpy() / n_gb
            grad_stats["pred_pct_below_floor"] += (
                100.0 * (soft_viol.detach() > 0).float().mean(dim=(0, 1)).cpu().numpy() / n_gb
            )

            # Compute exact gradient norms on first 16 batches to keep diagnostic fast
            if need_grads:
                grad_stats["grad_norm_fit_hypo"].append(_grad_norm(model, l_fit_hypo))
                grad_stats["grad_norm_fit_hyper"].append(_grad_norm(model, l_fit_hyper))
                grad_stats["grad_norm_fit_mid"].append(_grad_norm(model, l_fit_mid))
                grad_stats["grad_norm_cons_mse"].append(_grad_norm(model, l_cons_mse))
                grad_stats["grad_norm_soft_sum"].append(_grad_norm(model, l_cons_soft_sum))
                grad_stats["grad_norm_soft_mean"].append(_grad_norm(model, l_cons_soft_mean))

    model.zero_grad(set_to_none=True)

    loss_grad_summary = {
        "n_train_batches_evaluated": n_gb,
        "mean_l_fit": float(np.mean(grad_stats["l_fit_total"])),
        "fit_share_le_70": float(np.mean(grad_stats["l_fit_hypo_weighted_share"])),
        "fit_share_70_to_250": float(np.mean(grad_stats["l_fit_mid_weighted_share"])),
        "fit_share_ge_250": float(np.mean(grad_stats["l_fit_hyper_weighted_share"])),
        "mean_alpha_l_cons_mse": float(np.mean(grad_stats["l_cons_mse"])),
        "mean_alpha_l_cons_soft_sum": float(np.mean(grad_stats["l_cons_soft_sum"])),
        "mean_alpha_l_cons_soft_mean": float(np.mean(grad_stats["l_cons_soft_mean"])),
        "mean_grad_norm_fit_le_70": float(np.mean(grad_stats["grad_norm_fit_hypo"])),
        "mean_grad_norm_fit_mid": float(np.mean(grad_stats["grad_norm_fit_mid"])),
        "mean_grad_norm_fit_ge_250": float(np.mean(grad_stats["grad_norm_fit_hyper"])),
        "mean_grad_norm_cons_mse": float(np.mean(grad_stats["grad_norm_cons_mse"])),
        "mean_grad_norm_soft_sum": float(np.mean(grad_stats["grad_norm_soft_sum"])),
        "mean_grad_norm_soft_mean": float(np.mean(grad_stats["grad_norm_soft_mean"])),
        "per_state_mse_unweighted": dict(zip(STATE_ORDER, grad_stats["mse_per_state"].tolist())),
        "per_state_soft_sum": dict(zip(STATE_ORDER, grad_stats["soft_sum_per_state"].tolist())),
        "per_state_soft_mean": dict(zip(STATE_ORDER, grad_stats["soft_mean_per_state"].tolist())),
        "per_state_pred_pct_below_floor": dict(zip(STATE_ORDER, grad_stats["pred_pct_below_floor"].tolist())),
    }

    # 4. Complete SIM002 VALIDATION rollout & 10-state compartment bias audit (t=1..60)
    print("4/4 Auditing SIM002 VALIDATION 10-state rollout residuals (TEST untouched)...")
    all_val_pairs = val_sampler.pairs
    sim_states_list = []
    true_states_list = []
    with torch.no_grad():
        for s in range(0, len(all_val_pairs), batch_size):
            bp = all_val_pairs[s : min(s + batch_size, len(all_val_pairs))]
            x0, u_b, x_t = val_sampler.batch_from_pairs(bp)
            x_s = simulator(x0, u_b)
            # Forecasted steps 1..60 only: transpose to (B, 60, 10)
            sim_states_list.append(x_s[1:].permute(1, 0, 2).cpu().numpy())
            true_states_list.append(x_t[1:].permute(1, 0, 2).cpu().numpy())

    sim_val_3d = np.concatenate(sim_states_list, axis=0)   # (27225, 60, 10) scaled
    true_val_3d = np.concatenate(true_states_list, axis=0) # (27225, 60, 10) scaled

    y_sim_val = sim_val_3d[:, :, 0] * ss_v2.scale_[0] + ss_v2.center_[0]
    y_true_val = true_val_3d[:, :, 0] * ss_v2.scale_[0] + ss_v2.center_[0]
    val_metrics = compute_clinical_rollout_metrics(y_sim_val, y_true_val)

    hypo_mask = y_true_val < 70.0
    non_hypo_mask = ~hypo_mask
    diff_scaled = sim_val_3d - true_val_3d

    per_state_hypo_residual_scaled = {}
    per_state_hypo_residual_raw = {}
    for idx, sname in enumerate(STATE_ORDER):
        h_s = float(np.mean(diff_scaled[:, :, idx][hypo_mask])) if np.any(hypo_mask) else float("nan")
        nh_s = float(np.mean(diff_scaled[:, :, idx][non_hypo_mask]))
        per_state_hypo_residual_scaled[sname] = {"during_ode_lt70": h_s, "during_ode_ge70": nh_s}
        per_state_hypo_residual_raw[sname] = {
            "during_ode_lt70": float(h_s * ss_v2.scale_[idx]),
            "during_ode_ge70": float(nh_s * ss_v2.scale_[idx]),
        }

    # Horizon bias progression during ODE < 70 mg/dL
    horizon_bins = [(0, 12, "5-60m"), (12, 24, "65-120m"), (24, 36, "125-180m"), (36, 48, "185-240m"), (48, 60, "245-300m")]
    horizon_bias = {}
    for a, b, lbl in horizon_bins:
        hm = y_true_val[:, a:b] < 70.0
        horizon_bias[lbl] = {
            "ode_tbr_pct": float(100.0 * np.mean(hm)),
            "nn_tbr_pct": float(100.0 * np.mean(y_sim_val[:, a:b] < 70.0)),
            "cond_bias_mgdl": float(np.mean((y_sim_val[:, a:b] - y_true_val[:, a:b])[hm])) if np.any(hm) else float("nan"),
        }

    payload = {
        "metadata": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cache_dir": str(cache_dir),
            "model_dir": str(model_dir),
            "device": str(device),
            "elapsed_seconds": float(time.time() - t0),
            "test_split_untouched": True,
        },
        "distribution_audit": dist_audit,
        "scaler_audit": scaler_audit,
        "loss_and_gradient_audit": loss_grad_summary,
        "validation_rollout_audit": {
            "forecast_steps_1_to_60_metrics": val_metrics,
            "per_state_residual_scaled": per_state_hypo_residual_scaled,
            "per_state_residual_raw_units": per_state_hypo_residual_raw,
            "horizon_hypo_bias_progression": horizon_bias,
        },
    }

    json_path = out_dir / "DIAGNOSIS_RESULTS.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # Human-readable summary markdown
    md = f"""# Population Model Training & Hypoglycemia Diagnostic Report (HPC)

**Scope:** Read-only audit of cached `TRAIN` and `SIM002 VALIDATION` (`TEST` untouched).  
**Model:** `{model_dir / MODEL_FILENAME}` | **Runtime:** `{payload['metadata']['elapsed_seconds']:.1f}s`

## 1. Data & Subsampling Distribution
| Split / Subset | Trajectories | Step <70 (%) | Step >=250 (%) | Window <70 (%) | Window >=250 (%) |
|---|---:|---:|---:|---:|---:|
| `TRAIN_ALL` | {dist_audit['TRAIN_ALL']['n_trajectories']:,} | {dist_audit['TRAIN_ALL']['step_pct_lt70']:.3f}% | {dist_audit['TRAIN_ALL']['step_pct_ge250']:.3f}% | {dist_audit['TRAIN_ALL']['window_pct_has_lt70']:.2f}% | {dist_audit['TRAIN_ALL']['window_pct_has_ge250']:.2f}% |
| `SIM002_TRAIN` | {dist_audit['SIM002_TRAIN']['n_trajectories']:,} | {dist_audit['SIM002_TRAIN']['step_pct_lt70']:.3f}% | {dist_audit['SIM002_TRAIN']['step_pct_ge250']:.3f}% | {dist_audit['SIM002_TRAIN']['window_pct_has_lt70']:.2f}% | {dist_audit['SIM002_TRAIN']['window_pct_has_ge250']:.2f}% |
| `SIM004_TRAIN` | {dist_audit['SIM004_TRAIN']['n_trajectories']:,} | {dist_audit['SIM004_TRAIN']['step_pct_lt70']:.3f}% | {dist_audit['SIM004_TRAIN']['step_pct_ge250']:.3f}% | {dist_audit['SIM004_TRAIN']['window_pct_has_lt70']:.2f}% | {dist_audit['SIM004_TRAIN']['window_pct_has_ge250']:.2f}% |
| `SIM005_TRAIN` | {dist_audit['SIM005_TRAIN']['n_trajectories']:,} | {dist_audit['SIM005_TRAIN']['step_pct_lt70']:.3f}% | {dist_audit['SIM005_TRAIN']['step_pct_ge250']:.3f}% | {dist_audit['SIM005_TRAIN']['window_pct_has_lt70']:.2f}% | {dist_audit['SIM005_TRAIN']['window_pct_has_ge250']:.2f}% |
| `SIM002_VAL` | {dist_audit['SIM002_VAL']['n_trajectories']:,} | {dist_audit['SIM002_VAL']['step_pct_lt70']:.3f}% | {dist_audit['SIM002_VAL']['step_pct_ge250']:.3f}% | {dist_audit['SIM002_VAL']['window_pct_has_lt70']:.2f}% | {dist_audit['SIM002_VAL']['window_pct_has_ge250']:.2f}% |

## 2. Loss Component & Gradient Norm Breakdown (Trained Model on TRAIN Batches)
- `L_fit` total: `{loss_grad_summary['mean_l_fit']:.6f}` (`<=70` share `{100*loss_grad_summary['fit_share_le_70']:.2f}%`, `70-250` share `{100*loss_grad_summary['fit_share_70_to_250']:.2f}%`, `>=250` share `{100*loss_grad_summary['fit_share_ge_250']:.2f}%`)
- `alpha * L_cons_mse`: `{loss_grad_summary['mean_alpha_l_cons_mse']:.6f}`
- `alpha * L_cons_soft` (`sum` vs `mean`): `{loss_grad_summary['mean_alpha_l_cons_soft_sum']:.6f}` vs `{loss_grad_summary['mean_alpha_l_cons_soft_mean']:.6f}`
- Grad norms `||dL/dtheta||`: `fit<=70={loss_grad_summary['mean_grad_norm_fit_le_70']:.4f}`, `fit_mid={loss_grad_summary['mean_grad_norm_fit_mid']:.4f}`, `fit>=250={loss_grad_summary['mean_grad_norm_fit_ge_250']:.4f}`, `cons_mse={loss_grad_summary['mean_grad_norm_cons_mse']:.4f}`, `soft_sum={loss_grad_summary['mean_grad_norm_soft_sum']:.4f}`, `soft_mean={loss_grad_summary['mean_grad_norm_soft_mean']:.4f}`

## 3. SIM002 VALIDATION Rollout (`t=1..60`, Excluding Initial `t=0`)
- `VAL TBR`: NN `{val_metrics['val_tbr_nn']:.3f}%` vs ODE `{val_metrics['val_tbr_ode']:.3f}%` (diff `{val_metrics['val_tbr_diff_pp']:+.3f} pp`)
- `VAL Conditional Bias (ODE < 70 mg/dL)`: `{val_metrics['val_hypo_cond_bias_mgdl']:+.2f} mg/dL` | Ep Sensitivity `{val_metrics['val_hypo_ep_sensitivity']:.3f}` | Timestep Recall `{val_metrics['val_hypo_timestep_recall']:.3f}`
"""
    md_path = out_dir / "DIAGNOSIS_REPORT.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved diagnostic outputs to:\n  {json_path}\n  {md_path}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="HPC Training & Hypoglycemia Diagnostic (Read-Only, No TEST)")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--ref-scaler-dir", type=str, default=str(REPO_ROOT / "models" / "PopulationModel"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "reports" / "training_hypo_audit"))
    parser.add_argument("--train-eval-batches", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    run_diagnosis(
        cache_dir=Path(args.cache_dir),
        model_dir=Path(args.model_dir),
        ref_scaler_dir=Path(args.ref_scaler_dir),
        out_dir=Path(args.out_dir),
        train_eval_batches=args.train_eval_batches,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
