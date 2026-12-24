#!/bin/bash
#SBATCH --job-name=eq_tuning_panel
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL

# All-vocabulary horizon panel on the *tuning* split (natural distribution), for model / configuration
# selection; the held-out panel stays untouched until the final evaluation (review, Section 7.2).
# Same construction as the held-out panel (2M contexts, horizons 1/7/30/90/365 d, seed 7).
#   sbatch --chdir=experiments/common/logs experiments/common/slurm/tuning_panel.sbatch
# Score a run on it:  vocab_panel_score.py --run-dir RUN --panel-dir $V/eval_vocab_panel_tuning --split tuning --out ...
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
PANEL_DIR=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel_tuning   # own dir: panel.json is per panel
stage "tuning panel -> $PANEL_DIR/tuning"
$EQ_PY /home/omerdw/final_project/experiments/common/vocab_panel_labels.py data_dir="$TOKENIZED_EVENTS_DIR" \
  out_dir="$PANEL_DIR" query_codes="$TENSORIZED_COHORT_DIR" split=tuning n_contexts=2000000 max_workers=12
stage "DONE"
