#!/bin/bash
# Round-4 task B2: one argon run per array element (lines "<intensity> <m>").  From ~/cluster_bundle_v2_38:
#   N=$(grep -cv '^\s*\(#\|$\)' task_argon/runlist_b2a.txt)
#   sbatch --array=0-$((N-1))%100 --time=48:00:00 task_argon/slurm_b2_array.sh task_argon/runlist_b2a.txt
# Argon runs on the fine radial grid cost several hydrogen runs (see accept_argon.json); split the list by intensity
# with shorter --time for the weak half if you like (never <= 1 h: QOS test).
#SBATCH --job-name=uq-b4-b2
#SBATCH --account=ACCOUNT
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/b2_%A_%a.out
module load anaconda3/2025.12
set -euo pipefail
LIST=${1:?run list}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$HOME/uq_round4/venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=$HOME/uq_round4/numba_cache
export UQ_RUNS_ARGON=${UQ_RUNS_ARGON:-$PWD/runs_argon}
python task_argon/run_one_argon.py --list "$LIST" --index "${SLURM_ARRAY_TASK_ID}"
