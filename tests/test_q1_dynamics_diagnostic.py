"""
tests/test_q1_dynamics_diagnostic.py

Lightweight in-memory/temp unit tests for scripts/diagnose_q1_dynamics_hpc.py.
Uses tiny synthetic arrays and dummy checkpoints; does not touch real datasets or TEST.
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from pickle import dump

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
T1DSIM_AI_SRC = REPO_ROOT / "T1DSim_AI" / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(T1DSIM_AI_SRC) not in sys.path:
    sys.path.insert(0, str(T1DSIM_AI_SRC))

from dataset_pipeline import CACHE_SCHEMA_VERSION, TRAJECTORY_LENGTH, TOTAL_PROBLEMS_PER_FILE
from t1dsim_ai.population_model import CGMOHSUSimStateSpaceModel_V2
from t1dsim_ai.options import n_neurons_pop
from scripts.diagnose_q1_dynamics_hpc import _rollout_q1_with_true_upstream, run_q1_diagnosis


class _ConstDxQ1Model(torch.nn.Module):
    def __init__(self, dq1_val: float):
        super().__init__()
        self.dq1_val = dq1_val

    def forward(self, in_x: torch.Tensor, in_u: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(in_x)
        out[:, 0] = self.dq1_val
        return out


class TestQ1DynamicsDiagnostic(unittest.TestCase):
    def test_rollout_q1_with_true_upstream(self):
        # Constant dx_Q1 = -0.1 scaled/min -> ts=5.0 gives -0.5 scaled per step, clamped at cgm_min
        model = _ConstDxQ1Model(-0.1)
        x_true = torch.zeros(61, 2, 10)
        x_true[:, :, 1:] = 3.0  # upstream ground-truth marker preserved at each step
        u_seq = torch.zeros(61, 2, 2)
        q1_traj = _rollout_q1_with_true_upstream(model, x_true, u_seq, cgm_min=-2.0, cgm_max=5.0, ts=5.0)
        self.assertEqual(q1_traj.shape, (61, 2, 1))
        self.assertAlmostEqual(float(q1_traj[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(q1_traj[1, 0, 0]), -0.5)
        self.assertAlmostEqual(float(q1_traj[4, 0, 0]), -2.0)
        self.assertAlmostEqual(float(q1_traj[60, 0, 0]), -2.0)

    def test_run_q1_diagnosis_synthetic_end_to_end(self):
        tmp = Path(tempfile.mkdtemp(prefix="test_q1_diag_"))
        try:
            cache_dir = tmp / "cache"
            model_dir = tmp / "model"
            out_dir = tmp / "out"
            cache_dir.mkdir()
            model_dir.mkdir()

            n_train = TOTAL_PROBLEMS_PER_FILE  # 11
            n_val = TOTAL_PROBLEMS_PER_FILE    # 11
            train_rows = n_train * TRAJECTORY_LENGTH
            val_rows = n_val * TRAJECTORY_LENGTH

            x_tr = np.full((train_rows, 10), 120.0, dtype=np.float32)
            x_tr[:10, 0] = 60.0
            x_tr[10:20, 0] = 260.0
            x_tr[:, 1:9] = 1.0
            x_tr[:, 9] = 0.0
            u_tr = np.zeros((train_rows, 2), dtype=np.float32)

            x_va = np.full((val_rows, 10), 120.0, dtype=np.float32)
            x_va[:100, 0] = 62.0  # hypoglycemia region on VAL
            x_va[:, 1:9] = 1.0
            x_va[:, 9] = 0.0
            u_va = np.zeros((val_rows, 2), dtype=np.float32)

            ss = RobustScaler()
            ss.center_ = np.array([120.0] + [1.0] * 8 + [0.0], dtype=np.float64)
            ss.scale_ = np.array([50.0] + [1.0] * 8 + [1.0], dtype=np.float64)
            ss.n_features_in_ = 10

            si = RobustScaler()
            si.center_ = np.zeros(2, dtype=np.float64)
            si.scale_ = np.ones(2, dtype=np.float64)
            si.n_features_in_ = 2

            with open(model_dir / "scaler_states.pkl", "wb") as fh:
                dump(ss, fh)
            with open(model_dir / "scaler_inputs.pkl", "wb") as fh:
                dump(si, fh)

            model = CGMOHSUSimStateSpaceModel_V2(n_feat=n_neurons_pop)
            torch.save(model.state_dict(), model_dir / "population_model_trained.pt")

            for name, arr in [
                ("TRAIN_states", x_tr), ("TRAIN_inputs", u_tr),
                ("VAL_states", x_va), ("VAL_inputs", u_va),
            ]:
                mm = np.memmap(cache_dir / f"{name}.dat", dtype=np.float32, mode="w+", shape=arr.shape)
                mm[:] = arr
                mm.flush()
                del mm

            manifest = {
                "CACHE_SCHEMA_VERSION": CACHE_SCHEMA_VERSION,
                "trajectory_counts": {"train_trajectories": n_train, "val_trajectories": n_val},
                "shapes": {
                    "TRAIN_states": list(x_tr.shape), "TRAIN_inputs": list(u_tr.shape),
                    "VAL_states": list(x_va.shape), "VAL_inputs": list(u_va.shape),
                },
            }
            (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            payload = run_q1_diagnosis(
                cache_dir=cache_dir, model_dir=model_dir, out_dir=out_dir, batch_size=32, train_grad_batches=2
            )
            self.assertTrue(payload["metadata"]["test_split_untouched"])
            self.assertTrue((out_dir / "Q1_DYNAMICS_RESULTS.json").exists())
            self.assertTrue((out_dir / "Q1_DYNAMICS_REPORT.md").exists())
            self.assertEqual(len(payload["val_stratified_by_problem"]), TOTAL_PROBLEMS_PER_FILE)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
