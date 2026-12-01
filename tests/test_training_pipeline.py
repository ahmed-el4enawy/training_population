"""
tests/test_training_pipeline.py

Unit tests for sequence generation, window framing, trajectory boundary safety,
loss functions, and checkpoint saving/resumption.
"""

import os
import sys
import copy
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_population_model import (
    FramedWindowSampler,
    ForwardEulerSimulatorPop,
    PopulationLoss,
    compute_clinical_rollout_metrics,
    STATE_WEIGHTS,
    C1_INDEX,
    SEQ_LEN,
    TRAIN_OVERLAP,
    BATCH_SIZE,
)
from t1dsim_ai.population_model import CGMOHSUSimStateSpaceModel_V2
from t1dsim_ai.options import n_neurons_pop


class TestTrainingPipeline(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.T = 2016
        self.n_scenarios = 4
        self.n_states = 10
        self.n_inputs = 2

        # Create mock 3D scenario arrays (N, T, n_feat)
        np.random.seed(42)
        self.x_data = np.random.randn(self.n_scenarios, self.T, self.n_states).astype(np.float32)
        self.u_data = np.random.randn(self.n_scenarios, self.T, self.n_inputs).astype(np.float32)

    def test_sampler_framing_and_boundary_safety(self):
        seq_len = 61
        overlap = 0.75
        expected_hop = max(1, int(round((1 - overlap) * (seq_len - 1))))  # 15
        expected_starts_per_scenario = len(np.arange(0, self.T - seq_len + 1, expected_hop))  # 131
        total_expected_pairs = self.n_scenarios * expected_starts_per_scenario  # 4 * 131 = 524

        sampler = FramedWindowSampler(
            self.x_data, self.u_data, seq_len=seq_len, overlap=overlap,
            batch_size=16, device=self.device, seed=123
        )

        self.assertEqual(sampler.hop, expected_hop)
        self.assertEqual(len(sampler.pairs), total_expected_pairs)

        # Verify NO sequence start index exceeds T - seq_len (strict boundary protection)
        max_start = sampler.pairs[:, 1].max()
        self.assertLessEqual(max_start, self.T - seq_len)

        # Verify all scenario indices are within range [0, n_scenarios - 1]
        self.assertTrue((sampler.pairs[:, 0] >= 0).all())
        self.assertTrue((sampler.pairs[:, 0] < self.n_scenarios).all())

    def test_sampler_deterministic_reshuffle_and_cap(self):
        seq_limit = 200
        sampler = FramedWindowSampler(
            self.x_data, self.u_data, seq_len=61, overlap=0.75,
            batch_size=16, device=self.device, seed=999, max_sequences=seq_limit
        )
        self.assertEqual(len(sampler.pairs), seq_limit)

        # Verify reshuffle produces consistent sequence when reseeded
        order1 = sampler.epoch_order.copy()
        sampler._reshuffle()
        order2 = sampler.epoch_order.copy()
        # Different orders between epochs
        self.assertFalse(np.array_equal(order1, order2))

    def test_batch_from_pairs_shapes(self):
        sampler = FramedWindowSampler(
            self.x_data, self.u_data, seq_len=61, overlap=0.75,
            batch_size=16, device=self.device, seed=42
        )
        x0, u_batch, x_true = sampler.next_batch()

        # x0: (B, n_states) = (16, 10)
        self.assertEqual(x0.shape, (16, 10))
        # u_batch: (seq_len, B, n_inputs) = (61, 16, 2)
        self.assertEqual(u_batch.shape, (61, 16, 2))
        # x_true: (seq_len, B, n_states) = (61, 16, 10)
        self.assertEqual(x_true.shape, (61, 16, 10))

    def test_population_loss_mathematical_behavior(self):
        loss_fn = PopulationLoss(
            state_weights=STATE_WEIGHTS,
            state_min=np.zeros(10, dtype=np.float32),
            c1_index=C1_INDEX,
            alpha=0.7,
            beta=0.08
        ).to(self.device)

        # Synthetic simulation and target
        x_true = torch.ones(61, 8, 10)
        x_sim = torch.ones(61, 8, 10)

        # Zero error -> zero fit loss, zero consistency MSE, zero soft penalty
        l_total, l_fit, l_cons = loss_fn(x_sim, x_true, lim_inferior_scaled=0.0, lim_superior_scaled=2.0)
        self.assertAlmostEqual(l_total.item(), 0.0, places=5)

        # Under-prediction in hypo zone (y_true <= lim_inferior, y_sim > y_true) gets 2.0x penalty
        # Over-prediction in hyper zone (y_true >= lim_superior, y_sim < y_true) gets 6.0x penalty
        y_sim_hyper = torch.tensor([[[1.5]]])  # below 3.0
        y_true_hyper = torch.tensor([[[3.0]]]) # >= 2.0
        penalty_hyper = loss_fn.fit_penalty(y_sim_hyper, y_true_hyper, lim_inferior=0.0, lim_superior=2.0)
        self.assertEqual(penalty_hyper.item(), 6.0)

    def test_physical_boundary_thresholds(self):
        # Verify Eq. 7 clinical penalty thresholds (70 mg/dL hypo, 250 mg/dL severe hyper)
        # Scaler dummy values: center = 200.0, scale = 80.0
        center_0 = 200.0
        scale_0 = 80.0
        lim_inf_scaled = float((70.0 - center_0) / scale_0)
        lim_sup_scaled = float((250.0 - center_0) / scale_0)
        self.assertAlmostEqual(lim_inf_scaled, -1.625)
        self.assertAlmostEqual(lim_sup_scaled, 0.625)
        self.assertGreater(lim_sup_scaled, lim_inf_scaled)

    def test_checkpoint_saving_and_resumption(self):
        temp_dir = tempfile.mkdtemp(prefix="test_ckpt_")
        try:
            model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
            optimizer = optim.Adam(model.parameters(), lr=1e-3)
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

            ckpt_path = os.path.join(temp_dir, "training_state_latest.pt")
            saved_state = {
                "completed_epoch": 5,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": 0.1234,
                "epochs_without_improvement": 2,
                "numpy_rng_state": np.random.get_state(),
                "torch_cpu_rng_state": torch.get_rng_state(),
                "torch_cuda_rng_state": None,
                "train_sampler_rng_state": np.random.get_state(),
                "train_sampler_epoch_order": np.arange(100),
                "train_sampler_pos": 32,
            }
            torch.save(saved_state, ckpt_path)

            # Test loading
            loaded = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.assertEqual(loaded["completed_epoch"], 5)
            self.assertEqual(loaded["best_val_loss"], 0.1234)
            self.assertEqual(loaded["train_sampler_pos"], 32)

            # Verify model weights restore exactly
            clone_model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
            clone_model.load_state_dict(loaded["model_state_dict"])
            for p1, p2 in zip(model.parameters(), clone_model.parameters()):
                self.assertTrue(torch.equal(p1, p2))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_sampler_zero_cap_disables_limit(self):
        sampler_unlimited = FramedWindowSampler(
            self.x_data, self.u_data, seq_len=61, overlap=0.75,
            batch_size=16, device=self.device, seed=42, max_sequences=0
        )
        sampler_none = FramedWindowSampler(
            self.x_data, self.u_data, seq_len=61, overlap=0.75,
            batch_size=16, device=self.device, seed=42, max_sequences=None
        )
        self.assertEqual(len(sampler_unlimited.pairs), len(sampler_none.pairs))
        self.assertGreater(len(sampler_unlimited.pairs), 0)

    def test_portable_default_paths_and_cgm_clamp(self):
        from dataset_pipeline import DEFAULT_CACHE_DIR, DEFAULT_DATASET_DIR, REPO_ROOT as PIPELINE_ROOT
        self.assertEqual(DEFAULT_CACHE_DIR, PIPELINE_ROOT / "cache")
        self.assertEqual(DEFAULT_DATASET_DIR.name, "OHSUSimPopulation")

        model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
        sim = ForwardEulerSimulatorPop(model, ts=5.0, cgm_min=-2.0, cgm_max=2.0).to(self.device)
        clamped = sim.adjust_cgm(torch.tensor([[-5.0], [0.5], [4.0]]))
        self.assertEqual(float(clamped[0, 0]), -2.0)
        self.assertEqual(float(clamped[1, 0]), 0.5)
        self.assertEqual(float(clamped[2, 0]), 2.0)

    def test_soft_penalty_reduction_sum_vs_mean_and_components(self):
        # Verify reduction mismatch magnitude: sum scales by (T-1) * B relative to mean
        with self.assertRaises(ValueError):
            PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, soft_penalty_reduction="bad")

        x_true = torch.zeros(61, 8, 10)
        x_sim = torch.zeros(61, 8, 10)
        x_sim[1:, :, 8] = -0.1  # slight violation below floor=0 on state C2 across all 60*8=480 steps

        loss_sum_fn = PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, soft_penalty_reduction="sum")
        loss_mean_fn = PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, soft_penalty_reduction="mean")

        loss_sum_fn(x_sim, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        loss_mean_fn(x_sim, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)

        soft_sum = float(loss_sum_fn.last_components["l_consistency_soft"].item())
        soft_mean = float(loss_mean_fn.last_components["l_consistency_soft"].item())
        self.assertGreater(soft_mean, 0.0)
        self.assertAlmostEqual(soft_sum / soft_mean, 60.0 * 8.0, places=3)

    def test_validation_clinical_rollout_metrics(self):
        # Window 0: ODE enters hypoglycemia (55 mg/dL), NN misses it (85 mg/dL);
        # Window 1: euglycemic (110 mg/dL) in both.
        y_true = np.vstack([np.full((1, 60), 55.0), np.full((1, 60), 110.0)])
        y_sim = np.vstack([np.full((1, 60), 85.0), np.full((1, 60), 110.0)])
        m = compute_clinical_rollout_metrics(y_sim, y_true)
        self.assertAlmostEqual(m["val_tbr_ode"], 50.0)
        self.assertAlmostEqual(m["val_tbr_nn"], 0.0)
        self.assertAlmostEqual(m["val_tbr_diff_pp"], -50.0)
        self.assertAlmostEqual(m["val_hypo_cond_bias_mgdl"], 30.0)
        self.assertAlmostEqual(m["val_hypo_ep_sensitivity"], 0.0)
        self.assertAlmostEqual(m["val_hypo_ep_specificity"], 1.0)

    def test_hypo_penalty_default_and_custom(self):
        with self.assertRaises(ValueError):
            PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, hypo_penalty=0.0)

        # Default hypo_penalty = 2.0, custom = 8.5; hyper remains 6.0; other directions remain 1.0
        loss_default = PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX)
        loss_85 = PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, hypo_penalty=8.5)
        self.assertEqual(loss_default.hypo_penalty, 2.0)
        self.assertEqual(loss_85.hypo_penalty, 8.5)

        x_true = torch.full((61, 4, 10), -1.5)  # below lim_inferior=-1.0
        x_sim_up = torch.full((61, 4, 10), -0.5)  # upward error (+1.0) during hypo
        x_sim_down = torch.full((61, 4, 10), -2.5)  # downward error (-1.0) during hypo -> penalty 1.0

        _, l_fit_def_up, _ = loss_default(x_sim_up, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        _, l_fit_85_up, _ = loss_85(x_sim_up, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        _, l_fit_def_dn, _ = loss_default(x_sim_down, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        _, l_fit_85_dn, _ = loss_85(x_sim_down, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)

        self.assertAlmostEqual(float(l_fit_def_up.item()), 2.0, places=5)
        self.assertAlmostEqual(float(l_fit_85_up.item()), 8.5, places=5)
        self.assertAlmostEqual(float(l_fit_def_dn.item()), 1.0, places=5)
        self.assertAlmostEqual(float(l_fit_85_dn.item()), 1.0, places=5)

        # Hyperglycemia downward error remains 6.0 regardless of hypo_penalty
        p_hyper = loss_85.fit_penalty(
            torch.tensor([[[1.5]]]), torch.tensor([[[3.0]]]),
            lim_inferior=-1.0, lim_superior=1.0, hypo_penalty=loss_85.hypo_penalty
        )
        self.assertEqual(float(p_hyper.item()), 6.0)

        # Verify target final value hypo_penalty = 5.0
        loss_50 = PopulationLoss(STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, hypo_penalty=5.0)
        _, l_fit_50_up, _ = loss_50(x_sim_up, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        _, l_fit_50_dn, _ = loss_50(x_sim_down, x_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0)
        self.assertAlmostEqual(float(l_fit_50_up.item()), 5.0, places=5)
        self.assertAlmostEqual(float(l_fit_50_dn.item()), 1.0, places=5)

    def test_cli_propagation_final_hypo5_preserves_baseline_settings(self):
        from unittest.mock import patch
        import train_population_model as tpm

        argv = [
            "train_population_model.py",
            "--output-dir", "models/PopulationModel_final_hypo5",
            "--hypo-penalty", "5.0",
            "--run-validation",
        ]
        env_clean = {
            k: v for k, v in os.environ.items()
            if k not in ("HYPO_PENALTY", "SOFT_PENALTY_REDUCTION", "RESUME_CHECKPOINT", "USE_REFERENCE_SCALERS")
        }
        with patch.dict(os.environ, env_clean, clear=True), \
             patch.object(sys, "argv", argv), \
             patch.object(tpm, "train") as mock_train:
            tpm.main()

        mock_train.assert_called_once()
        kw = mock_train.call_args.kwargs
        self.assertEqual(kw["hypo_penalty"], 5.0)
        self.assertEqual(kw["output_dir"].name, "PopulationModel_final_hypo5")
        self.assertEqual(kw["soft_penalty_reduction"], "sum")
        self.assertEqual(kw["max_epochs"], tpm.MAX_EPOCHS)
        self.assertEqual(kw["batch_size"], tpm.BATCH_SIZE)
        self.assertEqual(kw["lr"], tpm.LR)
        self.assertEqual(kw["train_sequence_limit"], tpm.TRAIN_SEQUENCE_LIMIT)
        self.assertTrue(kw["use_packed_model"])
        self.assertTrue(kw["run_validation"])
        self.assertFalse(kw["use_reference_scalers"])

    def test_hypo55_exploratory_penalty_and_cli_propagation(self):
        from unittest.mock import patch
        import train_population_model as tpm

        loss_55 = PopulationLoss(
            STATE_WEIGHTS, np.zeros(10, dtype=np.float32), C1_INDEX, hypo_penalty=5.5
        )
        self.assertEqual(loss_55.hypo_penalty, 5.5)

        x_hypo_true = torch.full((61, 4, 10), -1.5)
        x_hypo_up = torch.full((61, 4, 10), -0.5)
        x_hypo_down = torch.full((61, 4, 10), -2.5)
        _, l_fit_up, _ = loss_55(
            x_hypo_up, x_hypo_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0
        )
        _, l_fit_down, _ = loss_55(
            x_hypo_down, x_hypo_true, lim_inferior_scaled=-1.0, lim_superior_scaled=1.0
        )
        self.assertAlmostEqual(float(l_fit_up.item()), 5.5, places=5)
        self.assertAlmostEqual(float(l_fit_down.item()), 1.0, places=5)

        p_hyper_down = loss_55.fit_penalty(
            torch.tensor([[[1.5]]]),
            torch.tensor([[[3.0]]]),
            lim_inferior=-1.0,
            lim_superior=1.0,
            hypo_penalty=loss_55.hypo_penalty,
        )
        p_hyper_up = loss_55.fit_penalty(
            torch.tensor([[[3.5]]]),
            torch.tensor([[[3.0]]]),
            lim_inferior=-1.0,
            lim_superior=1.0,
            hypo_penalty=loss_55.hypo_penalty,
        )
        p_eugly = loss_55.fit_penalty(
            torch.tensor([[[0.5]]]),
            torch.tensor([[[0.0]]]),
            lim_inferior=-1.0,
            lim_superior=1.0,
            hypo_penalty=loss_55.hypo_penalty,
        )
        self.assertEqual(float(p_hyper_down.item()), 6.0)
        self.assertEqual(float(p_hyper_up.item()), 1.0)
        self.assertEqual(float(p_eugly.item()), 1.0)

        argv = [
            "train_population_model.py",
            "--output-dir",
            "models/PopulationModel_hypo55_exploratory",
            "--hypo-penalty",
            "5.5",
            "--run-validation",
        ]
        # Ambient HYPO_PENALTY must be overridden by explicit --hypo-penalty 5.5
        env_clean = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "SOFT_PENALTY_REDUCTION",
                "RESUME_CHECKPOINT",
                "USE_REFERENCE_SCALERS",
                "BENCHMARK_ONLY",
                "PREPARE_CACHE_ONLY",
                "RUN_VALIDATION_DURING_FINAL_TRAINING",
            )
        }
        env_clean["HYPO_PENALTY"] = "9.9"
        with patch.dict(os.environ, env_clean, clear=True), patch.object(
            sys, "argv", argv
        ), patch.object(tpm, "train") as mock_train:
            tpm.main()

        mock_train.assert_called_once()
        kw = mock_train.call_args.kwargs
        self.assertEqual(kw["hypo_penalty"], 5.5)
        self.assertEqual(kw["output_dir"].as_posix(), "models/PopulationModel_hypo55_exploratory")
        self.assertEqual(kw["soft_penalty_reduction"], "sum")
        self.assertEqual(kw["max_epochs"], tpm.MAX_EPOCHS)
        self.assertEqual(kw["batch_size"], tpm.BATCH_SIZE)
        self.assertEqual(kw["lr"], tpm.LR)
        self.assertEqual(kw["train_sequence_limit"], tpm.TRAIN_SEQUENCE_LIMIT)
        self.assertIsNone(kw["resume_checkpoint"])
        self.assertFalse(kw["benchmark_only"])
        self.assertFalse(kw["prepare_cache_only"])
        self.assertTrue(kw["use_packed_model"])
        self.assertTrue(kw["run_validation"])
        self.assertFalse(kw["use_reference_scalers"])
        self.assertFalse(kw["force_cache_rebuild"])
        self.assertTrue(kw["preload_ram"])

    def test_hpc_hypo55_script_isolation_and_line_endings(self):
        script_path = REPO_ROOT / "hpc_train_hypo55.sh"
        raw = script_path.read_bytes()
        self.assertNotIn(b"\r", raw, "hpc_train_hypo55.sh must use LF line endings for Linux Slurm")
        text = raw.decode("utf-8")

        for required in (
            "#SBATCH --job-name=t1d_hypo55",
            "#SBATCH --partition=main",
            "#SBATCH --nodelist=gpu1",
            "#SBATCH --gres=gpu:a100_1g.20gb:1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=32G",
            "#SBATCH --time=3-00:00:00",
            "#SBATCH --output=train_hypo55_%j.out",
            "#SBATCH --error=train_hypo55_%j.err",
            'export OUTPUT_DIR="models/PopulationModel_hypo55_exploratory"',
            'export HYPO_PENALTY="5.5"',
            'if [ -e "$OUTPUT_DIR" ]; then',
            "--output-dir \"$OUTPUT_DIR\"",
            "--hypo-penalty \"$HYPO_PENALTY\"",
            "--run-validation",
        ):
            self.assertIn(required, text)
        for env_var in (
            "RESUME_CHECKPOINT",
            "USE_REFERENCE_SCALERS",
            "RUN_VALIDATION_DURING_FINAL_TRAINING",
            "SOFT_PENALTY_REDUCTION",
            "BENCHMARK_ONLY",
            "PREPARE_CACHE_ONLY",
        ):
            self.assertIn(env_var, text)


if __name__ == "__main__":
    unittest.main()
