#!/bin/bash
#SBATCH --job-name=xgbdx_eq
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=0-02:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# EQ Arm 0 on the held-out vocab panel, 30-day rows only: per-row logit and label of each chosen diagnosis,
# for the row-level comparison with XGBoost (analysis 02).
#   sbatch --chdir=experiments/analysis/02_xgb_rare_dx/logs experiments/analysis/02_xgb_rare_dx/slurm/eq_dump.sbatch
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
COMMON=/home/omerdw/final_project/experiments/common
WORK=$(dirname "$MULTITASK_TASKS_DIR")/xgb_rare_dx   # patient-level rows: next to the data, not in git
mkdir -p "$WORK"
eval "$($EQ_PY "$COMMON/runcfg.py" /home/omerdw/final_project/experiments/sampling/00_baseline --shell)"
stage "EQ dump: held-out panel, 30 d rows, $(basename "$HERE")/results/codes.parquet"
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel" \
  --split held_out --out "$WORK/eq_panel_30d.parquet" \
  --dump-codes "$HERE/results/codes.parquet" --dump-horizon 30 --dump-out "$WORK/eq_rows.parquet"
stage "DONE"
