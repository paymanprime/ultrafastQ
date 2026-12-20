#!/bin/bash
# Round-4 task B1: one 3D hydrogen run per array element, 800 samples per cycle, runs in $UQ_RUNS (runs_b4/).
# From ~/cluster_bundle_v2_38:
#   N=$(grep -cv '^\s*\(#\|$\)' task4_clamp3d/b1/runlist_b1_band4.txt)
#   sbatch --array=0-$((N-1))%100 --time=36:00:00 task4_clamp3d/b1/slurm_b1_array.sh task4_clamp3d/b1/runlist_b1_band4.txt
# Times by band: band1 01:30:00, band2 03:00:00, band3 08:00:00, band4 36:00:00 (never <= 1 h: QOS test).
#SBATCH --job-name=uq-b4-b1
#SBATCH --account=ACCOUNT
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/b1_%A_%a.out
module load anaconda3/2025.12
set -euo pipefail
LIST=${1:?run list}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$HOME/uq_round4/venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=$HOME/uq_round4/numba_cache
export UQ_RUNS=${UQ_RUNS:-$PWD/runs_b4}
python tdse/run_one.py --backend qprop --list "$LIST" --index "${SLURM_ARRAY_TASK_ID}" --samples-per-cycle 800
