#!/bin/bash
#SBATCH --job-name=eq_xgb
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# Task-specific XGBoost baselines for the 38 Table 7 tasks (MIMIC-IV v3.1, ICU-24h in_icu cohort):
#   ICU-24h contexts of train / tuning -> the same 38 designed tasks labeled there (EveryQuery's own labeler)
#   -> bag-of-codes features (strictly before the prediction time) -> one XGBoost per task (early stopping on
#   tuning) -> held-out predictions on the exact rows EveryQuery is scored on -> EQ_evaluate_multitask
#   (identical metric code) -> paired EQ-vs-XGB comparison (patient-clustered bootstrap) + TreeSHAP top features.
#     sbatch --chdir=experiments/baselines/xgboost/logs xgb.sbatch
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
HERE=/home/omerdw/final_project/experiments/baselines/xgboost
XPY=/home/omerdw/final_project/envs/xgb/bin/python
EVAL=/home/omerdw/final_project/eval
TASKS=$EVAL/v3.1/mimic_table7_tasks.yaml
BASE_RUN=$TRAINING_OUTPUT_DIR/baseline_paper/2026-11-17/12-56-32
BASE_EVAL=$BASE_RUN/eval_table7_in_icu
WORK=$(dirname "$MULTITASK_TASKS_DIR")/xgb_baseline
RES=$HERE/results
mkdir -p "$WORK" "$RES"
NW=$((SLURM_CPUS_PER_TASK > 16 ? 16 : SLURM_CPUS_PER_TASK))

stage "freeze the held-out grid EveryQuery Arm 0 was scored on"
rm -rf "$WORK/grid_held_out" && mkdir -p "$WORK/grid_held_out/eval"
cp -r "$EVAL_SEQ_TASKS_DIR/table7_icu24h_in_icu/eval/held_out" "$WORK/grid_held_out/eval/"
cp "$BASE_EVAL/contexts_icu24h.parquet" "$WORK/contexts_held_out.parquet"

for split in train tuning; do
  stage "$split: ICU-24h in_icu contexts + the 38 tasks labeled by EveryQuery's labeler"
  $EQ_PY -I "$EVAL/build_icu24h_contexts.py" "$TOKENIZED_EVENTS_DIR" "$split" "$WORK/contexts_$split.parquet" in_icu
  EQ_generate_evaluation_query_sequences \
    data_dir="$TOKENIZED_EVENTS_DIR" out_dir="$WORK/grid_$split" query_codes="$TENSORIZED_COHORT_DIR" \
    split="$split" contexts_path="$WORK/contexts_$split.parquet" sequences_path="$TASKS" \
    ontology_dir="$ONTOLOGY_DIR" min_task_positives=null overwrite=true
done

for split in train tuning held_out; do
  stage "$split: features"
  $XPY "$HERE/build_features.py" --events-dir "$TOKENIZED_EVENTS_DIR/data/$split" \
    --contexts "$WORK/contexts_$split.parquet" --out "$WORK/feats_$split.parquet" --workers "$NW"
done

stage "train one XGBoost per task, predict held-out"
$XPY "$HERE/train_eval.py" --work "$WORK" --heldout-grid "$WORK/grid_held_out/eval/held_out" \
  --n-jobs "$SLURM_CPUS_PER_TASK" | tee "$RES/train_eval.log"

stage "metrics with EveryQuery's own evaluator (same code as Arm 0)"
EQ_evaluate_multitask predictions_parquet="$WORK/predictions.parquet" metrics_stem="$WORK/metrics"
$EQ_PY -I "$EVAL/compare_to_paper.py" "$WORK/metrics.by_task.parquet" "$TASKS" \
  "$EVAL/mimic_table7_paper_reference.csv" "$RES/xgb_vs_paper.csv"

stage "paired comparison with EveryQuery Arm 0 (weak-event classification, H1)"
$XPY "$HERE/compare_eq_xgb.py" --eq "$BASE_EVAL/predictions.parquet" --xgb "$WORK/predictions.parquet" \
  --out-prefix "$RES/eq_vs_xgb"
cp "$WORK/metrics.by_task.parquet" "$RES/xgb_metrics.by_task.parquet"
cp "$WORK/tasks.parquet" "$RES/xgb_tasks.parquet"
cp "$WORK/shap_top.parquet" "$RES/xgb_shap_top.parquet"
stage "DONE"
