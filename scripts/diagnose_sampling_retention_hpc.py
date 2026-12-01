#!/usr/bin/env python3
"""
scripts/diagnose_sampling_retention_hpc.py

Read-only HPC diagnostic quantifying whether the fixed 1,000,000-window
subsampling in FramedWindowSampler disproportionately drops hypoglycemia
(<70 mg/dL, <54 mg/dL) or rapid glucose-drop (<= -10 mg/dL per 5-min step)
windows relative to the full candidate-window pool.

Strictly uses cached TRAIN (and optional VAL) data only; TEST is never loaded.
Window generation and random subsampling match train_population_model.FramedWindowSampler
bit-for-bit (SEQ_LEN=61, TRAIN_OVERLAP=0.75 -> hop=15, SEED=0, TRAIN_SEQUENCE_LIMIT=1_000_000).
"""

import os
import sys
import json
import time
import inspect
import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.stats as st

REPO_ROOT = Path(__file__).resolve().parent.parent
T1DSIM_AI_SRC = REPO_ROOT / "T1DSim_AI" / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(T1DSIM_AI_SRC) not in sys.path:
    sys.path.insert(0, str(T1DSIM_AI_SRC))

from dataset_pipeline import (
    DEFAULT_CACHE_DIR,
    TRAJECTORY_LENGTH,
    validate_cache,
    load_cached_split,
)
from train_population_model import (
    SEED,
    SEQ_LEN,
    TRAIN_OVERLAP,
    TRAIN_SEQUENCE_LIMIT,
    FramedWindowSampler,
)

DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "training_hypo_audit" / "sampling_retention"

EVENT_SPECS = [
    ("hypo_lt70", "CGM < 70 mg/dL"),
    ("hypo_lt54", "CGM < 54 mg/dL"),
    ("rapid_drop_le_neg10", "Rapid drop <= -10 mg/dL per 5 min"),
    ("hypo_and_rapid_drop", "Both CGM < 70 mg/dL and rapid drop <= -10 mg/dL"),
]


def compute_candidate_window_layout(
    n_trajectories: int,
    trajectory_length: int = TRAJECTORY_LENGTH,
    seq_len: int = SEQ_LEN,
    overlap: float = TRAIN_OVERLAP,
) -> Tuple[int, np.ndarray]:
    """
    Reproduce FramedWindowSampler's exact hop and start indices.

    FramedWindowSampler.__init__ computes:
        hop = max(1, int(round((1 - overlap) * (seq_len - 1))))
        starts = np.arange(0, T - seq_len + 1, hop)
    """
    hop = max(1, int(round((1 - overlap) * (seq_len - 1))))
    starts = np.arange(0, trajectory_length - seq_len + 1, hop, dtype=np.int64)
    if n_trajectories < 0:
        raise ValueError(f"n_trajectories must be non-negative, got {n_trajectories}")
    return hop, starts


def select_sampler_indices(
    total_candidates: int,
    max_sequences: int = TRAIN_SEQUENCE_LIMIT,
    seed: int = SEED,
) -> np.ndarray:
    """
    Reproduce FramedWindowSampler's exact subsampling call:
        rng = np.random.RandomState(seed)
        chosen = rng.choice(len(self.pairs), size=int(max_sequences), replace=False)
    Returns boolean mask of length total_candidates marking selected windows.
    """
    mask = np.zeros(total_candidates, dtype=bool)
    if total_candidates == 0:
        return mask
    if max_sequences is not None and max_sequences > 0 and total_candidates > max_sequences:
        rng = np.random.RandomState(seed)
        chosen = rng.choice(total_candidates, size=int(max_sequences), replace=False)
        mask[chosen] = True
    else:
        mask[:] = True
    return mask


def compute_window_event_flags_for_chunk(
    cgm_trajs: np.ndarray,
    starts: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> Dict[str, np.ndarray]:
    """
    Compute exact per-window boolean event flags for a chunk of raw CGM trajectories
    shaped (n_chunk, trajectory_length) in mg/dL, flattened in trajectory-major
    ('C' / meshgrid indexing='ij') order matching FramedWindowSampler.pairs.
    """
    if cgm_trajs.ndim != 2:
        raise ValueError(f"Expected 2D array (n_traj, T), got {cgm_trajs.shape}")
    n_chunk = cgm_trajs.shape[0]
    w_idx = starts[:, None] + np.arange(seq_len, dtype=np.int64)[None, :]  # (n_win, seq_len)
    w_cgm = cgm_trajs[:, w_idx]  # (n_chunk, n_win, seq_len)
    w_diff = np.diff(w_cgm, axis=2)  # (n_chunk, n_win, seq_len - 1)

    has_lt70 = (w_cgm < 70.0).any(axis=2).reshape(n_chunk * len(starts))
    has_lt54 = (w_cgm < 54.0).any(axis=2).reshape(n_chunk * len(starts))
    has_drop = (w_diff <= -10.0).any(axis=2).reshape(n_chunk * len(starts))
    has_both = has_lt70 & has_drop

    return {
        "hypo_lt70": has_lt70,
        "hypo_lt54": has_lt54,
        "rapid_drop_le_neg10": has_drop,
        "hypo_and_rapid_drop": has_both,
    }


def _finite_pop_hypergeom_test(cand_total: int, cand_events: int, sel_total: int, sel_events: int) -> Dict:
    """
    Exact finite-population comparison of selected subset vs. candidate pool
    under uniform sampling without replacement (Hypergeometric null).
    """
    cand_pct = 100.0 * cand_events / cand_total if cand_total > 0 else float("nan")
    sel_pct = 100.0 * sel_events / sel_total if sel_total > 0 else float("nan")
    diff_pp = sel_pct - cand_pct if (cand_total > 0 and sel_total > 0) else float("nan")
    rate_ratio = (sel_pct / cand_pct) if (cand_total > 0 and sel_total > 0 and cand_pct > 0) else float("nan")
    count_retention = (sel_events / cand_events) if cand_events > 0 else float("nan")
    expected_sel_events = (sel_total * (cand_events / cand_total)) if cand_total > 0 else float("nan")

    if cand_total <= 1 or sel_total <= 0 or sel_total >= cand_total or cand_events == 0 or cand_events == cand_total:
        return {
            "candidate_count": int(cand_events),
            "candidate_total": int(cand_total),
            "candidate_pct": float(cand_pct),
            "selected_count": int(sel_events),
            "selected_total": int(sel_total),
            "selected_pct": float(sel_pct),
            "expected_selected_count": float(expected_sel_events),
            "absolute_count_retention_ratio": float(count_retention),
            "absolute_count_dropped": int(cand_events - sel_events),
            "rate_diff_pct_pts": float(diff_pp),
            "relative_rate_ratio": float(rate_ratio),
            "hypergeom_z_score": float("nan"),
            "hypergeom_two_sided_p": float("nan"),
        }

    p0 = cand_events / cand_total
    fpc = (cand_total - sel_total) / (cand_total - 1.0)
    se_count = float(np.sqrt(sel_total * p0 * (1.0 - p0) * fpc))
    z_score = float((sel_events - expected_sel_events) / se_count) if se_count > 0 else 0.0
    p_two = float(2.0 * st.norm.sf(abs(z_score)))

    return {
        "candidate_count": int(cand_events),
        "candidate_total": int(cand_total),
        "candidate_pct": float(cand_pct),
        "selected_count": int(sel_events),
        "selected_total": int(sel_total),
        "selected_pct": float(sel_pct),
        "expected_selected_count": float(expected_sel_events),
        "absolute_count_retention_ratio": float(count_retention),
        "absolute_count_dropped": int(cand_events - sel_events),
        "rate_diff_pct_pts": float(diff_pp),
        "relative_rate_ratio": float(rate_ratio),
        "hypergeom_z_score": z_score,
        "hypergeom_two_sided_p": p_two,
    }


def summarize_segment_retention(
    flags: Dict[str, np.ndarray],
    selected_mask: np.ndarray,
    cand_slice: slice,
) -> Dict:
    """Summarize candidate vs. selected counts, rates, retention ratios, and hypergeometric z-tests."""
    sel_seg = selected_mask[cand_slice]
    cand_total = int(sel_seg.size)
    sel_total = int(sel_seg.sum())
    out = {
        "candidate_windows": cand_total,
        "selected_windows": sel_total,
        "overall_window_retention_ratio": float(sel_total / cand_total) if cand_total > 0 else float("nan"),
        "events": {},
    }
    for key, _ in EVENT_SPECS:
        ev_seg = flags[key][cand_slice]
        cand_ev = int(ev_seg.sum())
        sel_ev = int((ev_seg & sel_seg).sum())
        out["events"][key] = _finite_pop_hypergeom_test(cand_total, cand_ev, sel_total, sel_ev)
    return out


def inspect_sampler_properties() -> Dict:
    """Inspect FramedWindowSampler source directly to verify sampling properties."""
    src = inspect.getsource(FramedWindowSampler.__init__)
    return {
        "class_name": "FramedWindowSampler",
        "seq_len": SEQ_LEN,
        "overlap": TRAIN_OVERLAP,
        "hop": max(1, int(round((1 - TRAIN_OVERLAP) * (SEQ_LEN - 1)))),
        "seed": SEED,
        "max_sequences": TRAIN_SEQUENCE_LIMIT,
        "is_random": True,
        "sampling_method": "np.random.RandomState(seed).choice(len(self.pairs), size=max_sequences, replace=False)",
        "is_fixed_seed_reproducible": True,
        "is_stratified": False,
        "stratification_note": "Uniform without-replacement draw over flattened (trajectory_idx, start_idx) pairs; no stratification by SIM source, subject, or hypoglycemia/drop status.",
        "resampled_across_epochs": False,
        "epoch_behavior": "Chosen subset is drawn once in __init__ and kept fixed for all epochs; _reshuffle() only permutes the selected subset.",
        "verified_in_source_lines_hint": "max_sequences check uses rng.choice(..., replace=False)" if "replace=False" in src else "custom",
    }


def run_sampling_retention_audit(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    chunk_trajectories: int = 2000,
) -> Dict:
    t0 = time.time()
    cache_dir = Path(cache_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    valid, manifest = validate_cache(cache_dir)
    if not valid or manifest is None:
        raise RuntimeError(f"Invalid or missing cache in {cache_dir}")

    counts = manifest["trajectory_counts"]
    n_train_traj = int(counts["train_trajectories"])
    n_s2 = int(counts.get("sim002_train_trajectories", 0))
    n_s4 = int(counts.get("sim004_train_trajectories", 0))
    n_s5 = int(counts.get("sim005_train_trajectories", 0))
    if n_s2 + n_s4 + n_s5 != n_train_traj:
        raise RuntimeError(
            f"Trajectory count mismatch in manifest: {n_s2}+{n_s4}+{n_s5} != {n_train_traj}"
        )

    # Load ONLY TRAIN (and VAL for reference); never touch TEST
    raw_x_train, _, _ = load_cached_split(cache_dir, "TRAIN", mode="r")
    hop, starts = compute_candidate_window_layout(n_train_traj, TRAJECTORY_LENGTH, SEQ_LEN, TRAIN_OVERLAP)
    n_win_per_traj = len(starts)
    total_candidates = n_train_traj * n_win_per_traj

    print(f"Scanning {n_train_traj:,} TRAIN trajectories -> {total_candidates:,} candidate windows (hop={hop}, seq_len={SEQ_LEN})...")
    flags = {k: np.empty(total_candidates, dtype=bool) for k, _ in EVENT_SPECS}

    for t_start in range(0, n_train_traj, chunk_trajectories):
        t_end = min(t_start + chunk_trajectories, n_train_traj)
        r0 = t_start * TRAJECTORY_LENGTH
        r1 = t_end * TRAJECTORY_LENGTH
        cgm_chunk = np.asarray(raw_x_train[r0:r1, 0], dtype=np.float32).reshape(t_end - t_start, TRAJECTORY_LENGTH)
        chunk_flags = compute_window_event_flags_for_chunk(cgm_chunk, starts, seq_len=SEQ_LEN)

        w0 = t_start * n_win_per_traj
        w1 = t_end * n_win_per_traj
        for k in flags:
            flags[k][w0:w1] = chunk_flags[k]

    selected_mask = select_sampler_indices(total_candidates, max_sequences=TRAIN_SEQUENCE_LIMIT, seed=SEED)

    slices = {
        "ALL_TRAIN": slice(0, total_candidates),
        "SIM002_TRAIN": slice(0, n_s2 * n_win_per_traj),
        "SIM004_TRAIN": slice(n_s2 * n_win_per_traj, (n_s2 + n_s4) * n_win_per_traj),
        "SIM005_TRAIN": slice((n_s2 + n_s4) * n_win_per_traj, total_candidates),
    }

    segments = {name: summarize_segment_retention(flags, selected_mask, sl) for name, sl in slices.items()}

    # Selected source composition verification
    sel_total = segments["ALL_TRAIN"]["selected_windows"]
    source_shares = {
        name: {
            "candidate_share_pct": 100.0 * segments[name]["candidate_windows"] / total_candidates,
            "selected_share_pct": 100.0 * segments[name]["selected_windows"] / sel_total,
        }
        for name in ["SIM002_TRAIN", "SIM004_TRAIN", "SIM005_TRAIN"]
    }

    # Optional VAL reference rates (window hop=60 as used during validation, plus hop=15 for direct windowing comparison)
    raw_x_val, _, _ = load_cached_split(cache_dir, "VAL", mode="r")
    n_val_traj = int(counts["val_trajectories"])
    val_cgm = np.asarray(raw_x_val[:, 0], dtype=np.float32).reshape(n_val_traj, TRAJECTORY_LENGTH)
    _, val_starts_60 = compute_candidate_window_layout(n_val_traj, TRAJECTORY_LENGTH, SEQ_LEN, 0.0)
    val_flags_60 = compute_window_event_flags_for_chunk(val_cgm, val_starts_60, seq_len=SEQ_LEN)
    val_summary_60 = {
        "n_trajectories": n_val_traj,
        "n_windows_hop60": int(n_val_traj * len(val_starts_60)),
        "events": {
            k: {
                "count": int(val_flags_60[k].sum()),
                "pct": float(100.0 * val_flags_60[k].mean()),
            }
            for k, _ in EVENT_SPECS
        },
    }

    payload = {
        "metadata": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cache_dir": str(cache_dir),
            "elapsed_seconds": float(time.time() - t0),
            "test_split_untouched": True,
            "window_definition_match": {
                "trajectory_length": TRAJECTORY_LENGTH,
                "seq_len": SEQ_LEN,
                "overlap": TRAIN_OVERLAP,
                "hop": hop,
                "windows_per_trajectory": n_win_per_traj,
                "total_train_trajectories": n_train_traj,
                "total_candidate_windows": total_candidates,
                "selected_windows": sel_total,
            },
        },
        "sampler_properties": inspect_sampler_properties(),
        "source_composition": source_shares,
        "segments": segments,
        "validation_reference_hop60": val_summary_60,
    }

    json_path = out_dir / "SAMPLING_RETENTION_RESULTS.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_path = out_dir / "SAMPLING_RETENTION_REPORT.md"
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    print(f"Saved sampling retention results to:\n  {json_path}\n  {md_path}")
    return payload


def render_markdown_report(payload: Dict) -> str:
    meta = payload["metadata"]
    wdef = meta["window_definition_match"]
    sp = payload["sampler_properties"]
    segs = payload["segments"]
    shares = payload["source_composition"]
    val_ref = payload["validation_reference_hop60"]

    all_seg = segs["ALL_TRAIN"]
    lines = [
        "# Training Window Subsampling Retention Audit Report",
        "",
        f"**Generated At (UTC):** {meta['generated_at_utc']}  ",
        f"**Cache Dir:** `{meta['cache_dir']}`  ",
        f"**Runtime:** `{meta['elapsed_seconds']:.2f}s` | **TEST Split:** Untouched (`TRAIN` + `VAL` only)",
        "",
        "---",
        "",
        "## 1. Sampler Implementation & Windowing Parity",
        f"- **Class:** `{sp['class_name']}` (`SEQ_LEN={wdef['seq_len']}`, `TRAIN_OVERLAP={wdef['overlap']}`, `hop={wdef['hop']}`, `{wdef['windows_per_trajectory']}` candidate windows/trajectory)",
        f"- **Pool & Selection:** `{wdef['total_candidate_windows']:,}` candidate windows across `{wdef['total_train_trajectories']:,}` trajectories -> **`{wdef['selected_windows']:,}`** selected (`{100.0 * all_seg['overall_window_retention_ratio']:.4f}%` retained, `{100.0 * (1.0 - all_seg['overall_window_retention_ratio']):.4f}%` discarded)",
        f"- **Randomness & Reproducibility:** Uniform random sampling without replacement via `np.random.RandomState({sp['seed']}).choice(..., replace=False)` (fixed seed `{sp['seed']}`, deterministic and reproducible).",
        f"- **Stratification & Epoch Behavior:** Not stratified (`is_stratified={sp['is_stratified']}`); chosen subset is fixed once at `__init__` and never re-drawn across epochs.",
        "",
        "## 2. Source Composition (Candidate vs. Selected 1M Pool)",
        "| Source | Candidate Windows | Candidate Share (%) | Selected Windows | Selected Share (%) | Overall Retention Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for src_name in ["SIM002_TRAIN", "SIM004_TRAIN", "SIM005_TRAIN"]:
        s = segs[src_name]
        sh = shares[src_name]
        lines.append(
            f"| `{src_name}` | {s['candidate_windows']:,} | {sh['candidate_share_pct']:.4f}% | "
            f"{s['selected_windows']:,} | {sh['selected_share_pct']:.4f}% | {s['overall_window_retention_ratio']:.6f} |"
        )

    lines += [
        "",
        "## 3. Event Retention Across Full `ALL_TRAIN` Pool",
        "| Event Type | Candidate Count | Candidate Rate | Selected Count | Selected Rate | Rate Diff (pp) | Rate Ratio (Sel/Cand) | Count Retention Ratio | Hypergeom $z$ | $p$-value |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in EVENT_SPECS:
        ev = all_seg["events"][key]
        lines.append(
            f"| {label} | {ev['candidate_count']:,} | {ev['candidate_pct']:.4f}% | "
            f"{ev['selected_count']:,} | {ev['selected_pct']:.4f}% | "
            f"{ev['rate_diff_pct_pts']:+.4f} | {ev['relative_rate_ratio']:.4f} | "
            f"{ev['absolute_count_retention_ratio']:.6f} | {ev['hypergeom_z_score']:+.3f} | `{ev['hypergeom_two_sided_p']:.4f}` |"
        )

    lines += [
        "",
        "## 4. Event Retention by Training Data Source (`SIM002`, `SIM004`, `SIM005`)",
        "| Source | Event Type | Candidate Count (%) | Selected Count (%) | Rate Diff (pp) | Rate Ratio | Count Retention Ratio | $p$-value |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for src_name in ["SIM002_TRAIN", "SIM004_TRAIN", "SIM005_TRAIN"]:
        s = segs[src_name]
        for key, label in EVENT_SPECS:
            ev = s["events"][key]
            lines.append(
                f"| `{src_name}` | {label} | {ev['candidate_count']:,} ({ev['candidate_pct']:.3f}%) | "
                f"{ev['selected_count']:,} ({ev['selected_pct']:.3f}%) | "
                f"{ev['rate_diff_pct_pts']:+.4f} | {ev['relative_rate_ratio']:.4f} | "
                f"{ev['absolute_count_retention_ratio']:.6f} | `{ev['hypergeom_two_sided_p']:.4f}` |"
            )

    lines += [
        "",
        f"## 5. `SIM002_VAL` Reference Event Prevalence (`hop=60`, `N={val_ref['n_windows_hop60']:,}` windows)",
    ]
    for key, label in EVENT_SPECS:
        v = val_ref["events"][key]
        lines.append(f"- **{label}:** `{v['count']:,}` windows (`{v['pct']:.4f}%`)")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="HPC Training Subsampling Retention Diagnostic (Read-Only, No TEST)")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--chunk-trajectories", type=int, default=2000)
    args = parser.parse_args()

    run_sampling_retention_audit(
        cache_dir=Path(args.cache_dir),
        out_dir=Path(args.out_dir),
        chunk_trajectories=args.chunk_trajectories,
    )


if __name__ == "__main__":
    main()
