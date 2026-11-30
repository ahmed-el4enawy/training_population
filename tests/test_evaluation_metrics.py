"""
tests/test_evaluation_metrics.py

Unit tests for clinical consensus metrics (TIR, TAR, TBR, LBGI, HBGI, MG),
numerically stable paired TOST (scipy.stats.t.sf), hierarchical subject-level
cluster analysis, TBR diagnostics, and TEST subject isolation.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import scipy.stats as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate_population_model import (
    window_outcomes_batch,
    paired_tost,
    subject_cluster_paired_analysis,
    compute_tbr_diagnostics,
    _resolve_test_subject_ids,
)
from dataset_pipeline import HELD_OUT_SUBJECTS_TEST, HELD_OUT_SUBJECTS_VAL


class TestEvaluationMetrics(unittest.TestCase):
    def test_clinical_metrics_boundary_conditions(self):
        # Case 1: All values in range [70, 180] -> TIR = 100%, TAR = 0%, TBR = 0%
        bg_in_range = np.full((1, 61), 120.0)
        out1 = window_outcomes_batch(bg_in_range)
        self.assertAlmostEqual(out1["TIR"][0], 100.0)
        self.assertAlmostEqual(out1["TAR"][0], 0.0)
        self.assertAlmostEqual(out1["TBR"][0], 0.0)
        self.assertAlmostEqual(out1["MG"][0], 120.0)

        # Case 2: All values above range (> 180) -> TAR = 100%
        bg_above = np.full((1, 61), 250.0)
        out2 = window_outcomes_batch(bg_above)
        self.assertAlmostEqual(out2["TAR"][0], 100.0)
        self.assertAlmostEqual(out2["TIR"][0], 0.0)
        self.assertGreater(out2["HBGI"][0], 0.0)
        self.assertAlmostEqual(out2["LBGI"][0], 0.0)

        # Case 3: All values below range (< 70) -> TBR = 100%
        bg_below = np.full((1, 61), 50.0)
        out3 = window_outcomes_batch(bg_below)
        self.assertAlmostEqual(out3["TBR"][0], 100.0)
        self.assertAlmostEqual(out3["TIR"][0], 0.0)
        self.assertGreater(out3["LBGI"][0], 0.0)
        self.assertAlmostEqual(out3["HBGI"][0], 0.0)

    def test_paired_tost_equivalent_and_tail_stability(self):
        rng = np.random.RandomState(42)
        actual = rng.uniform(70.0, 180.0, size=100)
        sim = actual + rng.normal(0.0, 0.1, size=100)  # tiny noise well within margin 5.0

        _, _, _, _, p_val, is_equiv = paired_tost(sim, actual, margin=5.0)
        self.assertTrue(is_equiv)
        self.assertLess(p_val, 0.05)

        # Extreme t-statistic (> 10): scipy.stats.t.sf stays strictly > 0 and finite (1 - cdf would underflow to 0.0)
        actual_ext = np.linspace(100.0, 120.0, 50)
        sim_ext = actual_ext + rng.normal(0.0, 0.01, size=50)
        _, _, _, _, p_ext, is_eq_ext = paired_tost(sim_ext, actual_ext, margin=5.0)
        self.assertTrue(is_eq_ext)
        self.assertGreater(p_ext, 0.0)
        self.assertLess(p_ext, 1e-10)

    def test_paired_tost_non_equivalent(self):
        rng = np.random.RandomState(7)
        actual = rng.uniform(70.0, 180.0, size=100)
        sim = actual + 15.0  # shift exceeds margin 5.0

        _, _, _, _, p_val, is_equiv = paired_tost(sim, actual, margin=5.0)
        self.assertFalse(is_equiv)
        self.assertGreater(p_val, 0.05)

    def test_subject_cluster_analysis_prevents_pseudoreplication(self):
        # 5 subjects, 100 windows each; each subject has a distinct systematic offset
        rng = np.random.RandomState(123)
        subject_offsets = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
        sids = []
        act_list = []
        sim_list = []
        for idx, off in enumerate(subject_offsets):
            sid = f"04200{idx}"
            a = rng.normal(5.0, 0.2, size=100)
            s = a + off + rng.normal(0.0, 0.05, size=100)
            sids.extend([sid] * 100)
            act_list.append(a)
            sim_list.append(s)

        act_arr = np.concatenate(act_list)
        sim_arr = np.concatenate(sim_list)
        sid_arr = np.asarray(sids)

        res = subject_cluster_paired_analysis(sim_arr, act_arr, sid_arr, margin=1.0, alpha=0.05)
        self.assertEqual(res["k_subjects"], 5)
        self.assertEqual(res["df"], 4)
        self.assertEqual(res["n_windows"], 500)
        # Cluster SE must be substantially larger than invalid naive window SE
        self.assertGreater(res["subject_cluster_se"], 5.0 * res["naive_window_se_invalid"])
        # Because between-subject SD is ~2.37, 90% CI half-width (df=4) exceeds +/-1.0 margin
        self.assertFalse(res["exploratory_within_margin"])
        self.assertGreater(res["exploratory_subject_tost_p"], 0.05)

    def test_tbr_diagnostics_and_subject_isolation(self):
        # Create 2 windows: window 0 has ODE hypoglycemia (50 mg/dL) that NN misses (85 mg/dL);
        # window 1 is euglycemic (110 mg/dL) in both.
        actual_bg = np.vstack([np.full((1, 61), 50.0), np.full((1, 61), 110.0)])
        sim_bg = np.vstack([np.full((1, 61), 85.0), np.full((1, 61), 110.0)])
        sids = np.array(["042006", "042007"])

        diag = compute_tbr_diagnostics(sim_bg, actual_bg, sids)
        self.assertAlmostEqual(diag["ode_timestep_tbr_pct"], 50.0)
        self.assertAlmostEqual(diag["nn_timestep_tbr_pct"], 0.0)
        self.assertAlmostEqual(diag["episode_hypo_sensitivity"], 0.0)
        self.assertAlmostEqual(diag["conditional_bg_bias_during_ode_hypo_mean"], 35.0)
        self.assertEqual(diag["episode_confusion_matrix"], {"TP": 0, "FN": 1, "FP": 0, "TN": 1})

        # Fallback subject ordering must strictly belong to HELD_OUT_SUBJECTS_TEST and exclude VAL
        traj_sids, source = _resolve_test_subject_ids(Path("/nonexistent/dataset/dir"), 825)
        self.assertEqual(source, "inferred_from_sorted_heldout_subjects")
        self.assertEqual(set(traj_sids), HELD_OUT_SUBJECTS_TEST)
        self.assertTrue(set(traj_sids).isdisjoint(HELD_OUT_SUBJECTS_VAL))


if __name__ == "__main__":
    unittest.main()
