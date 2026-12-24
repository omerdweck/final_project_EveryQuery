#!/bin/bash
#SBATCH --job-name=eq05_eval
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=10G   # measured peak 6.0G (labels step) (memwatch, 2026-12-20)
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/05_eval_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# Step 6: evaluate a trained run on the paper's 38 MIMIC-IV ICU tasks (Table 7):
#   ICU-24h cohort -> labeled grid -> predictions -> per-task AUROC -> comparison with the paper.
#   sbatch 05_eval.sbatch <model_run_dir> [cohort: all|in_icu] [tasks.yaml]
#     all     every ICU stay (the paper's n)          -> <model_run_dir>/eval_table7/
#     in_icu  stays still ongoing at 24h              -> <model_run_dir>/eval_table7_in_icu/
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
source /home/omerdw/final_project/slurm/pipeline/common.sh

RUN=${1:?usage: sbatch 05_eval.sbatch <model_run_dir|latest> [all|in_icu] [tasks.yaml]}
if [ "$RUN" = latest ]; then  # newest run of EXP_NAME (default baseline_paper) for this MIMIC version
  RUN=$(ls -d "$TRAINING_OUTPUT_DIR/${EXP_NAME:-baseline_paper}"/*/*/ 2>/dev/null | sort | tail -1)
  RUN=${RUN%/}
  [ -n "$RUN" ] || die "no runs under $TRAINING_OUTPUT_DIR/${EXP_NAME:-baseline_paper}"
  echo "latest run: $RUN"
fi
COHORT=${2:-all}
EVAL=/home/omerdw/final_project/eval
TASKS=${3:-$EVAL/mimic_table7_tasks.yaml}
SUFFIX=$([ "$COHORT" = all ] && echo "" || echo "_$COHORT")
OUT=$RUN/eval_table7$SUFFIX
# Per-run grid (inside the run dir): concurrent evaluations must not overwrite one shared grid.
GRID=$OUT/grid_table7_icu24h
mkdir -p "$OUT"
[ -s "$RUN/best_model.ckpt" ] || [ -d "$RUN/checkpoints" ] || die "no checkpoints in $RUN"

stage "cohort ($COHORT): held-out ICU stays, 24h after ICU admission"
$EQ_PY -I $EVAL/build_icu24h_contexts.py "$TOKENIZED_EVENTS_DIR" held_out "$OUT/contexts_icu24h.parquet" "$COHORT"

stage "label the 38 designed tasks on that cohort"
EQ_generate_evaluation_query_sequences \
  data_dir="$TOKENIZED_EVENTS_DIR" \
  out_dir="$GRID" \
  query_codes="$TENSORIZED_COHORT_DIR" \
  split=held_out \
  contexts_path="$OUT/contexts_icu24h.parquet" \
  sequences_path="$TASKS" \
  ontology_dir="$ONTOLOGY_DIR" \
  min_task_positives=40 \
  overwrite=true

stage "predict"
EQ_predict_multitask \
  model_run_dir="$RUN" \
  tasks_dir="$GRID/eval" \
  output_parquet="$OUT/predictions.parquet" \
  split=held_out \
  device=cuda \
  enable_progress_bar=false \
  overwrite=true

stage "per-task AUROC (1000 bootstrap resamples)"
EQ_evaluate_multitask \
  predictions_parquet="$OUT/predictions.parquet" \
  metrics_stem="$OUT/metrics"

stage "compare with the paper (Table 7)"
$EQ_PY -I $EVAL/compare_to_paper.py "$OUT/metrics.by_task.parquet" "$TASKS" \
  $EVAL/mimic_table7_paper_reference.csv "$OUT/comparison_vs_paper.csv"
stage "DONE"
