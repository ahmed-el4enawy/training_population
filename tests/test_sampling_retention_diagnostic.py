"""
tests/test_sampling_retention_diagnostic.py

Lightweight unit tests verifying that scripts/diagnose_sampling_retention_hpc.py
matches FramedWindowSampler's exact windowing and selection behavior, computes
event flags accurately (<70, <54, rapid drop <= -10, joint), and evaluates
retention ratios / hypergeometric statistics properly on small synthetic arrays.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_population_model import FramedWindowSampler, SEQ_LEN, TRAIN_OVERLAP, SEED
from scripts.diagnose_sampling_retention_hpc import (
    compute_candidate_window_layout,
    select_sampler_indices,
    compute_window_event_flags_for_chunk,
    summarize_segment_retention,
    inspect_sampler_properties,
)


class TestSamplingRetentionDiagnostic(unittest.TestCase):
    def test_exact_parity_with_framed_window_sampler(self):
        n_traj, T = 5, 2016
        x = np.zeros((n_traj, T, 10), dtype=np.float32)
        u = np.zeros((n_traj, T, 2), dtype=np.float32)
        max_seq = 200

        sampler = FramedWindowSampler(
            x, u, seq_len=SEQ_LEN, overlap=TRAIN_OVERLAP,
            batch_size=16, device=torch.device("cpu"), seed=SEED, max_sequences=max_seq
        )
        hop, starts = compute_candidate_window_layout(n_traj, T, SEQ_LEN, TRAIN_OVERLAP)
        self.assertEqual(hop, sampler.hop)
        total_cand = n_traj * len(starts)

        sel_mask = select_sampler_indices(total_cand, max_sequences=max_seq, seed=SEED)
        self.assertEqual(int(sel_mask.sum()), len(sampler.pairs))

        # Reconstruct selected (traj, start) from sampler.pairs and verify 100% identity with sel_mask
        start_to_idx = {int(s): i for i, s in enumerate(starts)}
        flat_from_sampler = np.array(
            [int(t_i) * len(starts) + start_to_idx[int(s_i)] for t_i, s_i in sampler.pairs],
            dtype=np.int64,
        )
        expected_mask = np.zeros(total_cand, dtype=bool)
        expected_mask[flat_from_sampler] = True
        np.testing.assert_array_equal(sel_mask, expected_mask)

    def test_event_flags_and_retention_statistics(self):
        # 2 synthetic trajectories of length 2016:
        # Traj 0: constant 120 mg/dL (0 events)
        # Traj 1: drops cleanly from 120 -> 105 (-15 step) at index 10, then reaches 50 mg/dL at index 12
        T = 2016
        cgm = np.full((2, T), 120.0, dtype=np.float32)
        cgm[1, 11] = 105.0  # diff at index 10->11 = -15 <= -10
        cgm[1, 12] = 50.0   # < 54 and < 70, also diff 11->12 = -55 <= -10

        _, starts = compute_candidate_window_layout(2, T, SEQ_LEN, TRAIN_OVERLAP)
        flags = compute_window_event_flags_for_chunk(cgm, starts, seq_len=SEQ_LEN)

        # Only window 0 of traj 1 covers indices 0..60 (since next start is index 15 > 12)
        n_w = len(starts)
        self.assertEqual(int(flags["hypo_lt70"].sum()), 1)
        self.assertEqual(int(flags["hypo_lt54"].sum()), 1)
        self.assertEqual(int(flags["rapid_drop_le_neg10"].sum()), 1)
        self.assertEqual(int(flags["hypo_and_rapid_drop"].sum()), 1)
        self.assertTrue(bool(flags["hypo_and_rapid_drop"][n_w]))  # traj 1, window 0

        # Deterministic synthetic mask picking half of windows including traj 1, window 0
        mask = np.zeros(2 * n_w, dtype=bool)
        mask[::2] = True
        mask[n_w] = True
        seg = summarize_segment_retention(flags, mask, slice(0, 2 * n_w))
        self.assertEqual(seg["candidate_windows"], 2 * n_w)
        ev = seg["events"]["hypo_and_rapid_drop"]
        self.assertEqual(ev["candidate_count"], 1)
        self.assertEqual(ev["selected_count"], 1)
        self.assertAlmostEqual(ev["absolute_count_retention_ratio"], 1.0)
        self.assertGreater(ev["relative_rate_ratio"], 1.0)

    def test_sampler_metadata_inspection(self):
        props = inspect_sampler_properties()
        self.assertTrue(props["is_random"])
        self.assertTrue(props["is_fixed_seed_reproducible"])
        self.assertFalse(props["is_stratified"])
        self.assertFalse(props["resampled_across_epochs"])
        self.assertEqual(props["seed"], 0)

    def test_render_markdown_report_smoke(self):
        from scripts.diagnose_sampling_retention_hpc import render_markdown_report, EVENT_SPECS
        ev_stub = {
            "candidate_count": 100, "candidate_total": 1000, "candidate_pct": 10.0,
            "selected_count": 16, "selected_total": 160, "selected_pct": 10.0,
            "expected_selected_count": 16.0, "absolute_count_retention_ratio": 0.16,
            "absolute_count_dropped": 84, "rate_diff_pct_pts": 0.0, "relative_rate_ratio": 1.0,
            "hypergeom_z_score": 0.0, "hypergeom_two_sided_p": 1.0,
        }
        seg_stub = {
            "candidate_windows": 1000, "selected_windows": 160, "overall_window_retention_ratio": 0.16,
            "events": {k: ev_stub for k, _ in EVENT_SPECS},
        }
        payload = {
            "metadata": {
                "generated_at_utc": "2026-12-01T00:00:00Z", "cache_dir": "/tmp/cache",
                "elapsed_seconds": 1.2, "test_split_untouched": True,
                "window_definition_match": {
                    "seq_len": 61, "overlap": 0.75, "hop": 15, "windows_per_trajectory": 131,
                    "total_train_trajectories": 100, "total_candidate_windows": 1000, "selected_windows": 160,
                },
            },
            "sampler_properties": inspect_sampler_properties(),
            "source_composition": {
                k: {"candidate_share_pct": 33.3, "selected_share_pct": 33.3}
                for k in ["SIM002_TRAIN", "SIM004_TRAIN", "SIM005_TRAIN"]
            },
            "segments": {
                k: seg_stub for k in ["ALL_TRAIN", "SIM002_TRAIN", "SIM004_TRAIN", "SIM005_TRAIN"]
            },
            "validation_reference_hop60": {
                "n_trajectories": 10, "n_windows_hop60": 330,
                "events": {k: {"count": 10, "pct": 3.03} for k, _ in EVENT_SPECS},
            },
        }
        md = render_markdown_report(payload)
        self.assertIn("Training Window Subsampling Retention Audit Report", md)
        self.assertIn("SIM005_TRAIN", md)


if __name__ == "__main__":
    unittest.main()
