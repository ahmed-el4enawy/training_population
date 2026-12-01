#!/usr/bin/env python3
"""
scripts/diagnose_q1_dynamics_hpc.py

Read-only HPC root-cause diagnostic isolating why Q1 exhibits +13.39 mg/dL bias
during ODE hypoglycemia (<70 mg/dL) on SIM002 VALIDATION (TEST untouched).

Quantifies:
  1. Exact 1-step derivative residuals dQ1_nn(x_true, u) - dQ1_true across
     glycemic regimes (<54, 54-70, 70-81 [create_SHP g<4.5 switch], 81-120,
     120-180, 180-250, >=250 mg/dL) and falling vs rising glucose slopes.
  2. Teacher-forced upstream-state ablation during 60-step rollout:
     full autonomous 10-state rollout vs. feeding ground-truth (X1, X3, Q2, C2)
     into net_dQ1, separating intrinsic net_dQ1 bias from upstream compartment drift.
  3. Exact physical values of TRAIN state_min[0..9] vs cgm_min (39 mg/dL), plus
     loss component & gradient-norm audit across TRAIN batches.
  4. VAL hypoglycemia bias stratified by trajectory problem index (traj_idx % 11),
     window initial glucose Q1(t=0), and presence of 20g carb inputs.
"""

import sys
import json
import time
import argparse
from pathlib import Path
from pickle import load
from typing import Dict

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
    TOTAL_PROBLEMS_PER_FILE,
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
    compute_state_min_memmap,
)

DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "training_hypo_audit" / "q1_dynamics"


def _load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    official = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    if "weight1" in sd and "weight2" in sd:
        model = PackedPopulationModel(official, n_neurons_pop)
        model.load_state_dict(sd)
    else:
        model = official
        model.load_state_dict(sd)
    model.to(device)
    model.eval()
    return model


def _rollout_q1_with_true_upstream(
    model: torch.nn.Module,
    x_true_seq: torch.Tensor,
    u_seq: torch.Tensor,
    cgm_min: float,
    cgm_max: float,
    ts: float = 5.0,
) -> torch.Tensor:
    """
    Roll out ONLY Q1 (index 0) across 60 steps while feeding ground-truth
    upstream states (Q2, X1, X3, C2) at every step.
    x_true_seq: (61, B, 10), u_seq: (61, B, 2)
    """
    q1_step = x_true_seq[0, :, [0]]
    out = [q1_step]
    for step in range(u_seq.shape[0] - 1):
        in_x = x_true_seq[step].clone()
        in_x[:, [0]] = q1_step
        dx = model(in_x, u_seq[step])
        q1_next = torch.clamp(q1_step + ts * dx[:, [0]], min=cgm_min, max=cgm_max)
        q1_step = q1_next
        out.append(q1_step)
    return torch.stack(out, dim=0)  # (61, B, 1)


def run_q1_diagnosis(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    model_dir: Path = DEFAULT_OUTPUT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    batch_size: int = BATCH_SIZE,
    train_grad_batches: int = 64,
) -> Dict:
    t0 = time.time()
    cache_dir = Path(cache_dir).resolve()
    model_dir = Path(model_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    valid, manifest = validate_cache(cache_dir)
    if not valid or manifest is None:
        raise RuntimeError(f"Invalid or missing cache in {cache_dir}")

    counts = manifest["trajectory_counts"]
    n_train_traj = int(counts["train_trajectories"])
    n_val_traj = int(counts["val_trajectories"])

    with open(model_dir / "scaler_states.pkl", "rb") as fh:
        ss = load(fh)
    with open(model_dir / "scaler_inputs.pkl", "rb") as fh:
        si = load(fh)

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
        raw_xt, raw_ut, _ = load_cached_split(cache_dir, "TRAIN", mode="r")
        raw_xv, raw_uv, _ = load_cached_split(cache_dir, "VAL", mode="r")
        x_train_scaled = ss.transform(raw_xt).astype(np.float32)
        u_train_scaled = si.transform(raw_ut).astype(np.float32)
        x_val_scaled = ss.transform(raw_xv).astype(np.float32)
        u_val_scaled = si.transform(raw_uv).astype(np.float32)

    state_min = compute_state_min_memmap(x_train_scaled, 10)
    state_min[C1_INDEX] = float((0.0 - ss.center_[C1_INDEX]) / ss.scale_[C1_INDEX])
    state_min_raw = [float(state_min[i] * ss.scale_[i] + ss.center_[i]) for i in range(10)]

    lim_inf = float((70.0 - ss.center_[0]) / ss.scale_[0])
    lim_sup = float((250.0 - ss.center_[0]) / ss.scale_[0])
    cgm_min = float((39.0 - ss.center_[0]) / ss.scale_[0])
    cgm_max = float((401.0 - ss.center_[0]) / ss.scale_[0])

    model = _load_model(model_dir / MODEL_FILENAME, device)
    simulator = ForwardEulerSimulatorPop(model, ts=5.0, cgm_min=cgm_min, cgm_max=cgm_max).to(device)

    x_val_3d = x_val_scaled.reshape(n_val_traj, TRAJECTORY_LENGTH, 10)
    u_val_3d = u_val_scaled.reshape(n_val_traj, TRAJECTORY_LENGTH, 2)

    # 1. Exact 1-step derivative audit across ALL VAL transitions (no rollout compounding)
    print("1/4 Computing exact 1-step dQ1 residuals across glycemic regimes on SIM002 VALIDATION...")
    dq1_pred_list, dq1_true_list, q1_curr_list = [], [], []
    with torch.no_grad():
        for t_s in range(0, n_val_traj, 64):
            t_e = min(t_s + 64, n_val_traj)
            xt = torch.from_numpy(x_val_3d[t_s:t_e, :-1].reshape(-1, 10)).to(device)
            ut = torch.from_numpy(u_val_3d[t_s:t_e, :-1].reshape(-1, 2)).to(device)
            xt_next = x_val_3d[t_s:t_e, 1:, 0].reshape(-1)
            xt_curr = x_val_3d[t_s:t_e, :-1, 0].reshape(-1)

            dx = model(xt, ut)[:, 0].cpu().numpy()
            # Predicted 5-min step delta in mg/dL vs actual 5-min delta in mg/dL
            dq1_pred_mgdl = (5.0 * dx) * ss.scale_[0]
            dq1_true_mgdl = (xt_next - xt_curr) * ss.scale_[0]
            q1_curr_mgdl = xt_curr * ss.scale_[0] + ss.center_[0]

            dq1_pred_list.append(dq1_pred_mgdl)
            dq1_true_list.append(dq1_true_mgdl)
            q1_curr_list.append(q1_curr_mgdl)

    dq1_pred_all = np.concatenate(dq1_pred_list)
    dq1_true_all = np.concatenate(dq1_true_list)
    q1_curr_all = np.concatenate(q1_curr_list)
    dq1_err = dq1_pred_all - dq1_true_all

    bins = [
        ("lt_54", -1e9, 54.0),
        ("54_to_70", 54.0, 70.0),
        ("70_to_81_createSHP_switch", 70.0, 81.0),
        ("81_to_120", 81.0, 120.0),
        ("120_to_180", 120.0, 180.0),
        ("180_to_250", 180.0, 250.0),
        ("ge_250", 250.0, 1e9),
    ]
    one_step_by_bin = {}
    for name, lo, hi in bins:
        m = (q1_curr_all >= lo) & (q1_curr_all < hi)
        m_fall = m & (dq1_true_all <= -5.0)
        m_rise = m & (dq1_true_all >= 5.0)
        one_step_by_bin[name] = {
            "n_steps": int(m.sum()),
            "mean_step_err_mgdl": float(np.mean(dq1_err[m])) if np.any(m) else float("nan"),
            "rmse_step_mgdl": float(np.sqrt(np.mean(dq1_err[m] ** 2))) if np.any(m) else float("nan"),
            "mean_err_when_falling_le_neg5": float(np.mean(dq1_err[m_fall])) if np.any(m_fall) else float("nan"),
            "mean_err_when_rising_ge_pos5": float(np.mean(dq1_err[m_rise])) if np.any(m_rise) else float("nan"),
        }

    # 2. Autonomous 10-state rollout vs. Q1-only rollout with teacher-forced true upstream states
    print("2/4 Comparing autonomous 10-state rollout vs. teacher-forced upstream states on VAL...")
    val_sampler = FramedWindowSampler(x_val_3d, u_val_3d, SEQ_LEN, VAL_OVERLAP, batch_size, device, seed=SEED + 1)
    pairs = val_sampler.pairs

    auto_y, tf_y, true_y, init_y, has_rescue_carb = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(pairs), batch_size):
            bp = pairs[s : min(s + batch_size, len(pairs))]
            x0, u_b, x_t = val_sampler.batch_from_pairs(bp)
            x_auto = simulator(x0, u_b)
            q1_tf = _rollout_q1_with_true_upstream(model, x_t, u_b, cgm_min, cgm_max, ts=5.0)

            auto_y.append(x_auto[1:, :, 0].cpu().numpy().T * ss.scale_[0] + ss.center_[0])
            tf_y.append(q1_tf[1:, :, 0].cpu().numpy().T * ss.scale_[0] + ss.center_[0])
            true_y.append(x_t[1:, :, 0].cpu().numpy().T * ss.scale_[0] + ss.center_[0])
            init_y.append(x0[:, 0].cpu().numpy() * ss.scale_[0] + ss.center_[0])

            u_carbs_raw = u_b[1:, :, 1].cpu().numpy().T * si.scale_[1] + si.center_[1]
            has_rescue_carb.append(np.any(np.isclose(u_carbs_raw, 20.0, atol=0.5), axis=1))

    y_auto = np.concatenate(auto_y, axis=0)
    y_tf = np.concatenate(tf_y, axis=0)
    y_true = np.concatenate(true_y, axis=0)
    y_init = np.concatenate(init_y, axis=0)
    win_has_20g = np.concatenate(has_rescue_carb, axis=0)

    hypo_m = y_true < 70.0
    rollout_isolation = {
        "ode_tbr_pct": float(100.0 * np.mean(hypo_m)),
        "autonomous_10state_tbr_pct": float(100.0 * np.mean(y_auto < 70.0)),
        "autonomous_hypo_cond_bias_mgdl": float(np.mean((y_auto - y_true)[hypo_m])) if np.any(hypo_m) else float("nan"),
        "autonomous_nonhypo_bias_mgdl": float(np.mean((y_auto - y_true)[~hypo_m])) if np.any(~hypo_m) else float("nan"),
        "true_upstream_q1_only_tbr_pct": float(100.0 * np.mean(y_tf < 70.0)),
        "true_upstream_q1_only_hypo_cond_bias_mgdl": float(np.mean((y_tf - y_true)[hypo_m])) if np.any(hypo_m) else float("nan"),
        "true_upstream_q1_only_nonhypo_bias_mgdl": float(np.mean((y_tf - y_true)[~hypo_m])) if np.any(~hypo_m) else float("nan"),
    }

    # 3. Stratification by dosing problem (0..10), initial glucose Q1(0), and 20g carb events
    print("3/4 Stratifying VAL hypoglycemia bias by problem ID, Q1(0), and 20g carb events...")
    prob_ids = (pairs[:, 0] % TOTAL_PROBLEMS_PER_FILE).astype(int)
    by_problem = {}
    for p_id in range(TOTAL_PROBLEMS_PER_FILE):
        pm = prob_ids == p_id
        hm = hypo_m[pm]
        by_problem[f"problem_{p_id}"] = {
            "n_windows": int(pm.sum()),
            "ode_tbr_pct": float(100.0 * np.mean(hm)),
            "nn_tbr_pct": float(100.0 * np.mean(y_auto[pm] < 70.0)),
            "cond_bias_mgdl": float(np.mean((y_auto[pm] - y_true[pm])[hm])) if np.any(hm) else float("nan"),
        }

    by_init_q1 = {}
    for lbl, lo, hi in [("lt_70", -1e9, 70.0), ("70_to_90", 70.0, 90.0), ("ge_90", 90.0, 1e9)]:
        im = (y_init >= lo) & (y_init < hi)
        hm = hypo_m[im]
        by_init_q1[lbl] = {
            "n_windows": int(im.sum()),
            "ode_tbr_pct": float(100.0 * np.mean(hm)) if np.any(im) else float("nan"),
            "nn_tbr_pct": float(100.0 * np.mean(y_auto[im] < 70.0)) if np.any(im) else float("nan"),
            "cond_bias_mgdl": float(np.mean((y_auto[im] - y_true[im])[hm])) if np.any(hm) else float("nan"),
        }

    by_20g = {}
    for lbl, flag in [("with_20g_carb_step", True), ("without_20g_carb_step", False)]:
        cm = win_has_20g == flag
        hm = hypo_m[cm]
        by_20g[lbl] = {
            "n_windows": int(cm.sum()),
            "ode_tbr_pct": float(100.0 * np.mean(hm)) if np.any(cm) else float("nan"),
            "nn_tbr_pct": float(100.0 * np.mean(y_auto[cm] < 70.0)) if np.any(cm) else float("nan"),
            "cond_bias_mgdl": float(np.mean((y_auto[cm] - y_true[cm])[hm])) if np.any(hm) else float("nan"),
        }

    # 4. Exact floor & soft-barrier activity check on TRAIN batches
    print("4/4 Auditing TRAIN floor thresholds vs 39 mg/dL clamp and soft-barrier shares...")
    x_tr_3d = x_train_scaled.reshape(n_train_traj, TRAJECTORY_LENGTH, 10)
    u_tr_3d = u_train_scaled.reshape(n_train_traj, TRAJECTORY_LENGTH, 2)
    train_sampler = FramedWindowSampler(
        x_tr_3d, u_tr_3d, SEQ_LEN, TRAIN_OVERLAP, batch_size, device, seed=SEED, max_sequences=TRAIN_SEQUENCE_LIMIT
    )
    floor_t = torch.tensor(state_min, dtype=torch.float32, device=device)

    n_gb = min(train_grad_batches, train_sampler.n_batches_per_epoch())
    fit_hypo_l, fit_mid_l, fit_hyper_l = [], [], []
    soft_sum_ps_acc = np.zeros(10, dtype=np.float64)
    mse_ps_acc = np.zeros(10, dtype=np.float64)
    with torch.no_grad():
        for _ in range(n_gb):
            x0, u_b, x_t = train_sampler.next_batch()
            x_s = simulator(x0, u_b)
            ys, yt = x_s[1:, :, [0]], x_t[1:, :, [0]]
            sq = (ys - yt) ** 2
            mh, mx = yt <= lim_inf, yt >= lim_sup
            mm = ~(mh | mx)
            pen = torch.ones_like(yt)
            pen[torch.logical_and(mh, ys > yt)] = 2.0
            pen[torch.logical_and(mx, ys < yt)] = 6.0
            ne = float(yt.numel())
            fit_hypo_l.append(float((torch.sum(sq * pen * mh) / ne).item()))
            fit_mid_l.append(float((torch.sum(sq * pen * mm) / ne).item()))
            fit_hyper_l.append(float((torch.sum(sq * pen * mx) / ne).item()))

            mse_ps = torch.mean((x_s[1:] - x_t[1:]) ** 2, dim=(0, 1))
            mse_ps[C1_INDEX] = 0.0
            soft_sum_ps = torch.sum(torch.clamp(-(x_s[1:] - floor_t), min=0.0), dim=(0, 1))
            mse_ps_acc += mse_ps.cpu().numpy() / n_gb
            soft_sum_ps_acc += soft_sum_ps.cpu().numpy() / n_gb

    payload = {
        "metadata": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cache_dir": str(cache_dir),
            "model_dir": str(model_dir),
            "elapsed_seconds": float(time.time() - t0),
            "test_split_untouched": True,
        },
        "floor_vs_clamp": {
            "cgm_clamp_min_mgdl": 39.0,
            "state_min_raw": dict(zip(STATE_ORDER, state_min_raw)),
            "state_min_scaled": dict(zip(STATE_ORDER, [float(v) for v in state_min])),
            "q1_floor_below_clamp_so_soft_q1_inactive": bool(state_min_raw[0] < 39.0),
        },
        "one_step_dq1_by_glycemic_bin": one_step_by_bin,
        "rollout_upstream_isolation": rollout_isolation,
        "val_stratified_by_problem": by_problem,
        "val_stratified_by_init_q1": by_init_q1,
        "val_stratified_by_20g_carb": by_20g,
        "train_loss_breakdown": {
            "mean_l_fit_le_70": float(np.mean(fit_hypo_l)),
            "mean_l_fit_70_250": float(np.mean(fit_mid_l)),
            "mean_l_fit_ge_250": float(np.mean(fit_hyper_l)),
            "mean_alpha_l_cons_mse": float(ALPHA * np.sum(STATE_WEIGHTS * mse_ps_acc)),
            "mean_alpha_l_cons_soft_sum": float(ALPHA * BETA * np.sum(STATE_WEIGHTS * soft_sum_ps_acc)),
            "per_state_soft_sum": dict(zip(STATE_ORDER, soft_sum_ps_acc.tolist())),
        },
    }

    json_path = out_dir / "Q1_DYNAMICS_RESULTS.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_lines = [
        "# Q1 Dynamics & Hypoglycemia Root-Cause Diagnostic Report",
        "",
        f"**Model:** `{model_dir / MODEL_FILENAME}` | **Runtime:** `{payload['metadata']['elapsed_seconds']:.1f}s` | **TEST:** Untouched",
        "",
        "## 1. Autonomous 10-State Rollout vs. Teacher-Forced Upstream States (`VAL`, `t=1..60`)",
        f"- **ODE TBR:** `{rollout_isolation['ode_tbr_pct']:.3f}%`",
        f"- **Autonomous 10-State NN:** `TBR={rollout_isolation['autonomous_10state_tbr_pct']:.3f}%`, Hypo Bias=`{rollout_isolation['autonomous_hypo_cond_bias_mgdl']:+.2f} mg/dL`, Non-Hypo Bias=`{rollout_isolation['autonomous_nonhypo_bias_mgdl']:+.2f} mg/dL`",
        f"- **Q1-Only with True Upstream States (`X1, X3, Q2, C2`):** `TBR={rollout_isolation['true_upstream_q1_only_tbr_pct']:.3f}%`, Hypo Bias=`{rollout_isolation['true_upstream_q1_only_hypo_cond_bias_mgdl']:+.2f} mg/dL`, Non-Hypo Bias=`{rollout_isolation['true_upstream_q1_only_nonhypo_bias_mgdl']:+.2f} mg/dL`",
        "",
        "## 2. Exact 1-Step `dQ1` Residual (mg/dL per 5-min step, No Rollout Accumulation)",
        "| Glucose Bin | Steps | Mean 5m Err | RMSE 5m | Err Falling (`<= -5`) | Err Rising (`>= +5`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bname, bval in one_step_by_bin.items():
        md_lines.append(
            f"| `{bname}` | {bval['n_steps']:,} | {bval['mean_step_err_mgdl']:+.3f} | {bval['rmse_step_mgdl']:.3f} | "
            f"{bval['mean_err_when_falling_le_neg5']:+.3f} | {bval['mean_err_when_rising_ge_pos5']:+.3f} |"
        )
    md_lines += [
        "",
        "## 3. VAL Hypoglycemia Stratification (`t=1..60`)",
        "### By Initial Window Glucose `Q1(0)`",
        "| Initial `Q1(0)` | Windows | ODE TBR (%) | NN TBR (%) | Cond Bias (`ODE<70`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for lbl in ["lt_70", "70_to_90", "ge_90"]:
        v = by_init_q1[lbl]
        md_lines.append(
            f"| `{lbl}` | {v['n_windows']:,} | {v['ode_tbr_pct']:.3f}% | {v['nn_tbr_pct']:.3f}% | {v['cond_bias_mgdl']:+.2f} mg/dL |"
        )
    md_lines += [
        "",
        "### By 20g Carb Input Presence",
        "| Subgroup | Windows | ODE TBR (%) | NN TBR (%) | Cond Bias (`ODE<70`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for lbl in ["with_20g_carb_step", "without_20g_carb_step"]:
        v = by_20g[lbl]
        md_lines.append(
            f"| `{lbl}` | {v['n_windows']:,} | {v['ode_tbr_pct']:.3f}% | {v['nn_tbr_pct']:.3f}% | {v['cond_bias_mgdl']:+.2f} mg/dL |"
        )
    md_lines += [
        "",
        "### By Trajectory Problem Index (`0..10`)",
        "| Problem ID | Windows | ODE TBR (%) | NN TBR (%) | Cond Bias (`ODE<70`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for p_id in range(TOTAL_PROBLEMS_PER_FILE):
        v = by_problem[f"problem_{p_id}"]
        md_lines.append(
            f"| `problem_{p_id}` | {v['n_windows']:,} | {v['ode_tbr_pct']:.3f}% | {v['nn_tbr_pct']:.3f}% | {v['cond_bias_mgdl']:+.2f} mg/dL |"
        )
    md_lines += [
        "",
        "## 4. Floor & Loss Breakdown on TRAIN Batches",
        f"- `Q1` empirical TRAIN min = `{state_min_raw[0]:.2f} mg/dL` (`q1_floor_below_clamp_so_soft_q1_inactive={payload['floor_vs_clamp']['q1_floor_below_clamp_so_soft_q1_inactive']}`)",
        f"- `L_fit`: `<=70={payload['train_loss_breakdown']['mean_l_fit_le_70']:.5f}`, `70-250={payload['train_loss_breakdown']['mean_l_fit_70_250']:.5f}`, `>=250={payload['train_loss_breakdown']['mean_l_fit_ge_250']:.5f}`",
        f"- `alpha * L_cons_mse={payload['train_loss_breakdown']['mean_alpha_l_cons_mse']:.5f}` vs `alpha * L_cons_soft_sum={payload['train_loss_breakdown']['mean_alpha_l_cons_soft_sum']:.5f}`",
    ]
    md_path = out_dir / "Q1_DYNAMICS_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved Q1 dynamics diagnostic to:\n  {json_path}\n  {md_path}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="HPC Q1 Dynamics Root-Cause Diagnostic (Read-Only, No TEST)")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--train-grad-batches", type=int, default=64)
    args = parser.parse_args()

    run_q1_diagnosis(
        cache_dir=Path(args.cache_dir),
        model_dir=Path(args.model_dir),
        out_dir=Path(args.out_dir),
        batch_size=args.batch_size,
        train_grad_batches=args.train_grad_batches,
    )


if __name__ == "__main__":
    main()
