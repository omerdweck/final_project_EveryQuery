#!/bin/bash
#SBATCH --job-name=eq_xgb256
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# XGBoost restricted to EveryQuery's input: only the last 256 timed events before the prediction time.
# Same cohorts, task labels, held-out rows, models and metrics as xgb.sbatch (reused from its WORK dir);
# only the features change. Separates "weak because the information is outside the 256-event context"
# (the gap closes) from "weak because EveryQuery learned the task less well" (the gap stays).
#   sbatch --chdir=experiments/baselines/xgboost/logs xgb_last256.sbatch      (after xgb.sbatch)
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
N=${MAX_EVENTS:-256}
HERE=/home/omerdw/final_project/experiments/baselines/xgboost
XPY=/home/omerdw/final_project/envs/xgb/bin/python
EVAL=/home/omerdw/final_project/eval
BASE_EVAL=$TRAINING_OUTPUT_DIR/baseline_paper/2026-11-17/12-56-32/eval_table7_in_icu
SRC=$(dirname "$MULTITASK_TASKS_DIR")/xgb_baseline
WORK=${SRC}_last$N
RES=$HERE/results
mkdir -p "$WORK"
for d in grid_train grid_tuning grid_held_out; do ln -sfn "$SRC/$d" "$WORK/$d"; done
NW=$((SLURM_CPUS_PER_TASK > 16 ? 16 : SLURM_CPUS_PER_TASK))

for split in train tuning held_out; do
  stage "$split: features, last $N events"
  $XPY "$HERE/build_features.py" --events-dir "$TOKENIZED_EVENTS_DIR/data/$split" \
    --contexts "$SRC/contexts_$split.parquet" --out "$WORK/feats_$split.parquet" --workers "$NW" --max-events "$N"
done

stage "train one XGBoost per task, predict held-out"
$XPY "$HERE/train_eval.py" --work "$WORK" --heldout-grid "$WORK/grid_held_out/eval/held_out" \
  --n-jobs "$SLURM_CPUS_PER_TASK" | tee "$RES/train_eval_last$N.log"

stage "metrics + paired comparison with EveryQuery Arm 0"
EQ_evaluate_multitask predictions_parquet="$WORK/predictions.parquet" metrics_stem="$WORK/metrics"
$XPY "$HERE/compare_eq_xgb.py" --eq "$BASE_EVAL/predictions.parquet" --xgb "$WORK/predictions.parquet" \
  --out-prefix "$RES/eq_vs_xgb_last$N"
cp "$WORK/shap_top.parquet" "$RES/xgb_last${N}_shap_top.parquet"
stage "DONE"
