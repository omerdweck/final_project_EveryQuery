#!/bin/bash
#SBATCH --job-name=xgbabl
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx/logs/slurm-%A_%a.out
# History ablation: XGBoost on the last 256 events + the whole-history counts of one event type (array task = type).
# Features come from make_hist_feats.py (already built in WORK; rebuilt here if missing).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
C=$HERE/code
XPY=/home/omerdw/final_project/envs/xgb/bin/python
V=$(dirname "$MULTITASK_TASKS_DIR"); WORK=$V/xgb_rare_dx
GROUPS_=(dx lab med proc infusion other every)
G=${GROUPS_[$SLURM_ARRAY_TASK_ID]}
[ -f "$WORK/feats_h${G}_held_out.parquet" ] || $EQ_PY "$C/make_hist_feats.py" --work "$WORK" --group "$G"
stage "XGBoost per diagnosis (last 256 + whole-history $G)"
$XPY "$C/xgb_panel.py" --work "$WORK" --codes "$HERE/results/codes.parquet" --suffix "_h$G" --n-jobs "$SLURM_CPUS_PER_TASK" \
  | tee "$HERE/results/xgb_train_h$G.log"
stage "DONE"
