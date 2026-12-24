#!/bin/bash
#SBATCH --job-name=histloss
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx/logs/slurm-%j.out
# History lost beyond EQ's last 256 events (CPU, existing rows/features/predictions; no training).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
/home/omerdw/final_project/EveryQuery/.venv/bin/python "$HERE/code/history_loss.py" \
  --work "$V/xgb_rare_dx" --codes "$HERE/results/codes.parquet" \
  --events-dir "$TOKENIZED_EVENTS_DIR/data/held_out" --out-prefix "$HERE/results/history_loss" \
  --n-boot 200 --workers 16
