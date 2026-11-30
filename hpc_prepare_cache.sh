#!/bin/bash
#SBATCH --job-name=t1d_cache
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=cache_%j.out
#SBATCH --error=cache_%j.err

set -euo pipefail

export DATASET_DIR="${DATASET_DIR:-/tmp/cugp012/GeneratedDataset_Job17983}"
export CACHE_DIR="${CACHE_DIR:-/tmp/cugp012/cache}"
export PREPARE_CACHE_ONLY="1"
mkdir -p "$CACHE_DIR"

echo "=========================================="
echo "T1D Population Cache Preparation Job"
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Hostname:    $(hostname)"
echo "Date:        $(date)"
echo "Home Dir:    $(pwd)"
echo "Dataset Dir: $DATASET_DIR"
echo "Cache Dir:   $CACHE_DIR"
echo "Slurm CPUs:  ${SLURM_CPUS_PER_TASK:-unset}"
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

# Preflight: check dependencies, dataset presence, and /tmp free space via os.statvfs() (df is restricted)
"$PYTHON_BIN" - "$DATASET_DIR" "$CACHE_DIR" << 'EOF'
import os
import sys
from pathlib import Path
import numpy, pandas, scipy, sklearn, torch

ds_dir = Path(sys.argv[1])
cache_dir = Path(sys.argv[2])
if not ds_dir.exists():
    print(f"ERROR: Dataset directory not found: {ds_dir}", file=sys.stderr)
    sys.exit(1)

existing_cache_gb = sum(p.stat().st_size for p in cache_dir.glob("*.dat")) / (1024 ** 3)
st = os.statvfs(cache_dir)
avail_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
needed_gb = max(1.0, 11.0 - existing_cache_gb)
print(f"Dependencies OK | /tmp available={avail_gb:.2f} GiB | existing_cache={existing_cache_gb:.2f} GiB")
if avail_gb < needed_gb:
    print(f"ERROR: Insufficient free space on /tmp ({avail_gb:.2f} GiB < {needed_gb:.2f} GiB).", file=sys.stderr)
    sys.exit(1)
EOF

"$PYTHON_BIN" -u train_population_model.py \
    --dataset-dir "$DATASET_DIR" \
    --cache-dir "$CACHE_DIR" \
    --output-dir models/PopulationModel_v2 \
    --prepare-cache-only "$@"
