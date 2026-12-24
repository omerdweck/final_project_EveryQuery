#!/bin/bash
#SBATCH --job-name=xgblab
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=52G
#SBATCH --time=0-10:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx/logs/slurm-%j.out
# Ceiling check for EQ's weakest codes: XGBoost on common lab-value codes at 1 day, on EQ's input (last 256
# events). Memory from memwatch of the same steps in job 25703908 (features held_out last256: 43.3 GB peak).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
C=$HERE/code
CODES=$HERE/results/common_lab/codes.parquet
XPY=/home/omerdw/final_project/envs/xgb/bin/python
FEAT=/home/omerdw/final_project/experiments/baselines/xgboost/build_features.py
V=$(dirname "$MULTITASK_TASKS_DIR")
WORK=$V/xgb_common_lab
NW=$((SLURM_CPUS_PER_TASK > 16 ? 16 : SLURM_CPUS_PER_TASK))
H=1
stage "rows: ${H}-day contexts + labels"
$XPY "$C/build_rows.py" --split train --panel-dir "$V/eval_vocab_panel_train" --codes "$CODES" --horizon $H --n 150000 --out-dir "$WORK"
$XPY "$C/build_rows.py" --split tuning --panel-dir "$V/eval_vocab_panel_tuning" --codes "$CODES" --horizon $H --n 50000 --seed 1 --out-dir "$WORK"
$XPY "$C/build_rows.py" --split held_out --panel-dir "$V/eval_vocab_panel" --codes "$CODES" --horizon $H --n 150000 --seed 2 --out-dir "$WORK"
for split in train tuning held_out; do
  stage "features (last256): $split"
  $XPY "$FEAT" --events-dir "$TOKENIZED_EVENTS_DIR/data/$split" --contexts "$WORK/contexts_$split.parquet" \
    --out "$WORK/feats_last256_$split.parquet" --workers "$NW" --max-events 256
done
stage "XGBoost per lab code (last256)"
mkdir -p "$HERE/results/common_lab"
$XPY "$C/xgb_panel.py" --work "$WORK" --codes "$CODES" --suffix _last256 --n-jobs "$SLURM_CPUS_PER_TASK" \
  | tee "$HERE/results/common_lab/xgb_train_last256.log"
stage "comparison"
$EQ_PY "$C/lab_compare.py" --work "$WORK" --codes "$CODES" --suffix _last256 --horizon $H \
  --out-prefix "$HERE/results/common_lab/eq_vs_xgb_last256"
stage "DONE"
