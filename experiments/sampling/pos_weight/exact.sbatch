#!/bin/bash
#SBATCH --job-name=posw_chk
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --time=0-00:30:00
#SBATCH --array=0-7
#SBATCH --output=/home/omerdw/final_project/experiments/sampling/pos_weight/logs/chk_%a.out
set -euo pipefail
umask 077
export MIMIC_VERSION=3.1 OMP_NUM_THREADS=8
source /home/omerdw/final_project/slurm/pipeline/common.sh
$EQ_PY /home/omerdw/final_project/experiments/sampling/pos_weight/exact_check.py $SLURM_ARRAY_TASK_ID 8
