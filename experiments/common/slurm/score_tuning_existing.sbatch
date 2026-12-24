#!/bin/bash
#SBATCH --job-name=eq_tune_score
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=18G   # measured peak 14.8G (tuning panel) (memwatch, 2026-12-20)
#SBATCH --time=0-08:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Score already-trained runs on the tuning panel (selection). New runs get this in eval.sbatch.
#   sbatch --chdir=experiments/common/logs experiments/common/slurm/score_tuning_existing.sbatch EXP_DIR...
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
COMMON=/home/omerdw/final_project/experiments/common
TPANEL=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel_tuning
for EXP in "$@"; do
  EXP=$(realpath "$EXP")
  eval "$($EQ_PY "$COMMON/runcfg.py" "$EXP" --shell)"
  [ -s "$EXP/results/tuning_panel_metrics.parquet" ] && continue
  DELTA=(); [ -s "$EXP/results/prior_delta.parquet" ] && DELTA=(--delta "$EXP/results/prior_delta.parquet")
  stage "tuning panel: $RUN_ID"
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$TPANEL" --split tuning \
    --out "$EXP/results/tuning_panel_metrics.parquet" "${DELTA[@]}"
done
stage "DONE"
