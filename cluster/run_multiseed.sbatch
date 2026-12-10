#!/usr/bin/env bash
#SBATCH --job-name=mp1seeds
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%A_%a.out
#
# Multi-seed MP1 (exploratory; campaign/DEVIATIONS.md D8), one array task per series.
# Add --partition/--account as your cluster requires. Run from the repository root:
#   SET=set_a sbatch --array=0-59 cluster/run_multiseed.sbatch
#   SET=set_b sbatch --array=0-9  cluster/run_multiseed.sbatch
set -euo pipefail
mkdir -p slurm_logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SET=${SET:?set SET=set_a or set_b}
echo "task $SLURM_ARRAY_TASK_ID set $SET cpus $SLURM_CPUS_PER_TASK on $(hostname) $(date -u)"
python -m mixupfin.multiseed --set "$SET" --series "$SLURM_ARRAY_TASK_ID" --seeds 20 --jobs "$SLURM_CPUS_PER_TASK"
