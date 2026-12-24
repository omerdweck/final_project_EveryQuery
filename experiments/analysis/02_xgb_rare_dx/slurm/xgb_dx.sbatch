#!/bin/bash
#SBATCH --job-name=xgbdx256
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx/logs/slurm-%j.out
# XGBoost on the last 256 events where every past diagnosis is kept (the rest of the 256 = most recent events),
# on the rows of xgb.sbatch; then EQ vs this variant and the three XGBoost inputs side by side.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/analysis/02_xgb_rare_dx
C=$HERE/code
CODES=$HERE/results/codes.parquet
XPY=/home/omerdw/final_project/envs/xgb/bin/python
FEAT=/home/omerdw/final_project/experiments/baselines/xgboost/build_features.py
V=$(dirname "$MULTITASK_TASKS_DIR")
WORK=$V/xgb_rare_dx
NW=$((SLURM_CPUS_PER_TASK > 16 ? 16 : SLURM_CPUS_PER_TASK))
SFX=_last256dx
for split in train tuning held_out; do
  stage "features (last 256 + past diagnoses): $split"
  $XPY "$FEAT" --events-dir "$TOKENIZED_EVENTS_DIR/data/$split" --contexts "$WORK/contexts_$split.parquet" \
    --out "$WORK/feats${SFX}_$split.parquet" --workers "$NW" --max-events 256 --keep-prefix "DIAGNOSIS//"
done
stage "XGBoost per diagnosis (last 256 + past diagnoses)"
$XPY "$C/xgb_panel.py" --work "$WORK" --codes "$CODES" --suffix "$SFX" --n-jobs "$SLURM_CPUS_PER_TASK" \
  | tee "$HERE/results/xgb_train${SFX}.log"
cp "$WORK/xgb_tasks${SFX}.parquet" "$HERE/results/"
stage "paired comparisons"
$EQ_PY "$C/compare.py" --work "$WORK" --codes "$CODES" --out-prefix "$HERE/results/eq_vs_xgb" --suffix "$SFX"
$EQ_PY "$C/compare_variants.py" --work "$WORK" --codes "$CODES" --out-prefix "$HERE/results/xgb_variants" --n-boot 200
stage "DONE"
