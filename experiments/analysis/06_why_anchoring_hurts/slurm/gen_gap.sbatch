#!/bin/bash
#SBATCH --job-name=whyanch
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --array=0-15
# CPU only: train vs held-out patients, Reference and anchored models
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
umask 077
export MIMIC_VERSION=3.1 OMP_NUM_THREADS=8
source /home/omerdw/final_project/slurm/pipeline/common.sh
cd /home/omerdw/final_project
$EQ_PY experiments/analysis/06_why_anchoring_hurts/code/gen_gap.py $SLURM_ARRAY_TASK_ID 16
