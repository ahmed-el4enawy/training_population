#!/bin/bash
#SBATCH --job-name=t1d_hypo55
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:a100_1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=train_hypo55_%j.out
#SBATCH --error=train_hypo55_%j.err

set -euo pipefail

# Prevent inherited environment variables from altering the controlled exploratory run
unset RESUME_CHECKPOINT USE_REFERENCE_SCALERS RUN_VALIDATION_DURING_FINAL_TRAINING SOFT_PENALTY_REDUCTION BENCHMARK_ONLY PREPARE_CACHE_ONLY

export DATASET_DIR="${DATASET_DIR:-/tmp/cugp012/GeneratedDataset_Job17983}"
export CACHE_DIR="${CACHE_DIR:-/tmp/cugp012/cache}"
export OUTPUT_DIR="models/PopulationModel_hypo55_exploratory"
export HYPO_PENALTY="5.5"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"

echo "=========================================="
echo "T1D Population Hypo55 Exploratory Training Job (hypo_penalty=5.5)"
echo "Experiment:   Hypo55 Exploratory"
echo "Job ID:       ${SLURM_JOB_ID:-local}"
echo "Hostname:     $(hostname)"
echo "Date:         $(date)"
echo "Home Dir:     $(pwd)"
echo "Git Commit:   $GIT_COMMIT"
echo "Dataset Dir:  $DATASET_DIR"
echo "Cache Dir:    $CACHE_DIR"
echo "Output Dir:   $OUTPUT_DIR"
echo "Hypo Penalty: $HYPO_PENALTY"
echo "Slurm CPUs:   ${SLURM_CPUS_PER_TASK:-unset}"
echo "=========================================="

if [ -e "$OUTPUT_DIR" ]; then
    echo "ERROR: Output directory already exists: $OUTPUT_DIR. Refusing to overwrite or reuse." >&2
    exit 1
fi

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

"$PYTHON_BIN" -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

"$PYTHON_BIN" -u train_population_model.py \
    --dataset-dir "$DATASET_DIR" \
    --cache-dir "$CACHE_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --hypo-penalty "$HYPO_PENALTY" \
    --run-validation "$@"
