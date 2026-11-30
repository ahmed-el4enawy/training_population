#!/bin/bash
#SBATCH --job-name=t1d_eval
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=eval_%j.out
#SBATCH --error=eval_%j.err

set -euo pipefail

export DATASET_DIR="${DATASET_DIR:-/tmp/cugp012/GeneratedDataset_Job17983}"
export CACHE_DIR="${CACHE_DIR:-/tmp/cugp012/cache}"

echo "=========================================="
echo "T1D Population SIM002 TEST Evaluation Job"
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Hostname:    $(hostname)"
echo "Date:        $(date)"
echo "Home Dir:    $(pwd)"
echo "Dataset Dir: $DATASET_DIR"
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

# Write to dedicated corrected output filenames so prior EVALUATION_RESULTS.json / EVALUATION_REPORT.md are preserved untouched
"$PYTHON_BIN" -u evaluate_population_model.py \
    --checkpoint models/PopulationModel_v2/population_model_trained.pt \
    --scaler-dir models/PopulationModel_v2 \
    --dataset-dir "$DATASET_DIR" \
    --cache-dir "$CACHE_DIR" \
    --output-json EVALUATION_RESULTS_CORRECTED.json \
    --output-report EVALUATION_REPORT_CORRECTED.md "$@"
