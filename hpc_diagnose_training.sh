#!/bin/bash
#SBATCH --job-name=t1d_diag
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=diag_%j.out
#SBATCH --error=diag_%j.err

set -euo pipefail

export CACHE_DIR="${CACHE_DIR:-/tmp/cugp012/cache}"

echo "=========================================="
echo "T1D Training & Hypoglycemia Diagnostic Job"
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Hostname:    $(hostname)"
echo "Date:        $(date)"
echo "Home Dir:    $(pwd)"
echo "Cache Dir:   $CACHE_DIR"
echo "=========================================="

if [ -n "${PYTHON_BIN:-}" ] && [ -x "${PYTHON_BIN}" ]; then
    :
elif [ -x "$HOME/t1d_env/bin/python" ]; then
    PYTHON_BIN="$HOME/t1d_env/bin/python"
elif [ -x "/nfs/slurm/cugp012/t1d_env/bin/python" ]; then
    PYTHON_BIN="/nfs/slurm/cugp012/t1d_env/bin/python"
elif [ -x "/nfs/slurm/cugp012/envs/t1d/bin/python" ]; then
    PYTHON_BIN="/nfs/slurm/cugp012/envs/t1d/bin/python"
elif command -v python &> /dev/null; then
    PYTHON_BIN="python"
else
    PYTHON_BIN="python3"
fi
echo "Using Python: $PYTHON_BIN ($($PYTHON_BIN --version))"

"$PYTHON_BIN" -u scripts/diagnose_training_hypo_hpc.py \
    --cache-dir "$CACHE_DIR" \
    --model-dir models/PopulationModel_v2 \
    --ref-scaler-dir models/PopulationModel \
    --out-dir reports/training_hypo_audit "$@"
