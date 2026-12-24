#!/bin/bash
#SBATCH --job-name=xgbdx
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=1-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
# XGBoost vs EQ on rare diagnoses of the vocab panel (analysis 02), after eq_dump.sbatch:
#   train vocab panel (same sampler as EQ's panels) -> 30-day rows of train / tuning / held-out (held-out =
#   EQ's dumped rows) -> bag-of-codes features (whole history, and the last 256 events = EQ's input) ->
#   one XGBoost per diagnosis (Table 7 baseline settings) -> paired comparison on the same held-out rows.
#   sbatch --dependency=afterok:<eq_dump job> --chdir=experiments/analysis/02_xgb_rare_dx/logs experiments/analysis/02_xgb_rare_dx/slurm/xgb.sbatch
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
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
N_TRAIN=${N_TRAIN:-150000}; N_TUNE=${N_TUNE:-50000}; N_TEST=${N_TEST:-150000}

if [ ! -f "$V/eval_vocab_panel_train_artifacts/panel.json" ]; then
  stage "train vocab panel (750K contexts = 150K per horizon)"
  $EQ_PY /home/omerdw/final_project/experiments/common/vocab_panel_labels.py data_dir="$TOKENIZED_EVENTS_DIR" \
    out_dir="$V/eval_vocab_panel_train" query_codes="$TENSORIZED_COHORT_DIR" split=train n_contexts=750000 max_workers=16
fi

stage "rows: 30-day contexts + labels"
$XPY "$C/build_rows.py" --split train --panel-dir "$V/eval_vocab_panel_train" --codes "$CODES" --n "$N_TRAIN" --out-dir "$WORK"
$XPY "$C/build_rows.py" --split tuning --panel-dir "$V/eval_vocab_panel_tuning" --codes "$CODES" --n "$N_TUNE" --seed 1 --out-dir "$WORK"
$XPY "$C/build_rows.py" --split held_out --eq-dump "$WORK/eq_rows.parquet" --codes "$CODES" --n "$N_TEST" --seed 2 --out-dir "$WORK"

for VAR in all last256; do
  SFX=""; ME=0; [ "$VAR" = last256 ] && { SFX=_last256; ME=256; }
  for split in train tuning held_out; do
    stage "features ($VAR): $split"
    $XPY "$FEAT" --events-dir "$TOKENIZED_EVENTS_DIR/data/$split" --contexts "$WORK/contexts_$split.parquet" \
      --out "$WORK/feats${SFX}_$split.parquet" --workers "$NW" --max-events "$ME"
  done
  stage "XGBoost per diagnosis ($VAR)"
  $XPY "$C/xgb_panel.py" --work "$WORK" --codes "$CODES" --suffix "$SFX" --n-jobs "$SLURM_CPUS_PER_TASK" \
    | tee "$HERE/results/xgb_train${SFX}.log"
  stage "paired comparison ($VAR)"
  $EQ_PY "$C/compare.py" --work "$WORK" --codes "$CODES" --out-prefix "$HERE/results/eq_vs_xgb" --suffix "$SFX"
  cp "$WORK/xgb_tasks${SFX}.parquet" "$HERE/results/"
done
stage "DONE"
