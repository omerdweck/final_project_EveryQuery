#!/bin/bash
#SBATCH --job-name=ablcmp
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=0-04:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx/logs/slurm-%j.out
set -euo pipefail
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
V=$(dirname "$MULTITASK_TASKS_DIR")
$EQ_PY "$HERE/code/ablation_compare.py" --work "$V/xgb_rare_dx" --codes "$HERE/results/codes.parquet" \
  --groups dx lab med proc infusion other every --out-prefix "$HERE/results/history_ablation" --n-boot 200
