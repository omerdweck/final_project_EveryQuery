#!/bin/bash
#SBATCH --job-name=grid_gpu
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
# the pheno nodes carry an rtx_3090 AND a gtx_1080: the constraint picks the node, not the card, and torch has
# no kernels for the 1080 (sm_61).  Keep off them; the guard below fails fast on any other card.
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12]
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=24G   # measured peak 1M 14.6G, 5M 20.3G, 10M 29.3G: submit_stage.sh sets it per N (memwatch, 2026-12-20)
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Grid stage, GPU array task: train + eval of the run on line SLURM_ARRAY_TASK_ID+1 of the list file, in one
# allocation, so an array throttle (%3) bounds the GPUs in use.  Whichever of rtx_4090 / rtx_3090 frees up first;
# the card is recorded in <exp>/results/gpu.txt.  A run whose training already finished skips to eval.
#   sbatch --array=0-K%3 grid_gpu.sbatch <runs.txt>        (submit_stage.sh does this)
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
EXP=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${1:?usage: grid_gpu.sbatch <runs.txt>}")
[ -n "$EXP" ] || { echo "no run for task $SLURM_ARRAY_TASK_ID"; exit 1; }
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
PIPE=/home/omerdw/final_project/slurm/pipeline
HERE=/home/omerdw/final_project/experiments/sampling_pipeline
eval "$($EQ_PY /home/omerdw/final_project/experiments/common/runcfg.py "$EXP" --shell)"
mkdir -p "$EXP/logs" "$EXP/results"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "run: $RUN_ID   gpu: $GPU   node: $(hostname)"
case "$GPU" in *"RTX 4090"*|*"RTX 3090"*) ;; *) echo "wrong card ($GPU), refusing to run"; exit 1;; esac
printf '%s\t%s\t%s\n' "$GPU" "$(hostname)" "$SLURM_JOB_ID" > "$EXP/results/gpu.txt"
export MIMIC_VERSION="$RUN_MIMIC_VERSION" EXP_NAME="$RUN_EXP_NAME" TASK_LABELS_DIR="$RUN_LABELS_DIR_RESOLVED"

if [ -z "$RUN_RUN_DIR_RESOLVED" ]; then
  # step checkpoints every 10% of training: N prompts x 2 epochs / batch 96
  EVERY=$(( ${RUN_N_PROMPTS:-5000000} * 2 / 96 / 10 ))
  CK="+trainer.callbacks.step_checkpoint={_target_: lightning.pytorch.callbacks.ModelCheckpoint, dirpath: \${trainer.default_root_dir}/step_checkpoints, every_n_train_steps: $EVERY, save_top_k: -1, save_weights_only: true}"
  SEED=()
  [ -n "${RUN_TRAIN_SEED:-}" ] && SEED=(seed="$RUN_TRAIN_SEED")
  bash "$PIPE/04_train.sbatch" "$CK" "${SEED[@]}"
  # A crash inside training can end an epoch early and still leave a best_model.ckpt
  # (A_N10M_m2_r5 stopped at step 109,374 of 208,333): refuse to evaluate a short run.
  WANT=$(( ${RUN_N_PROMPTS:-5000000} * 2 / 96 ))
  MET=$(ls -t "/home/omerdw/final_project/data/v$RUN_MIMIC_VERSION/results/$RUN_EXP_NAME"/*/*/loggers/lightning_logs/*/metrics.csv 2>/dev/null | head -1)
  GOT=$(awk -F, 'NR>1 && $4!="" {if ($4+0 > m) m = $4+0} END {print m+0}' "$MET" 2>/dev/null || echo 0)
  echo "trained steps: $GOT of $WANT ($MET)"
  if [ "$GOT" -lt $(( WANT - 10 )) ]; then
    # EarlyStopping (patience 20) is a legitimate end: REF100 stopped at 203,118 (2026-12-24)
    if $EQ_PY /home/omerdw/final_project/experiments/common/early_stopped.py "$MET"; then echo "EarlyStopping ended training at $GOT of $WANT: evaluating"
    else echo "training stopped early ($GOT < $WANT), refusing to evaluate"; exit 1; fi
  fi
else
  echo "already trained: $RUN_RUN_DIR_RESOLVED"
fi

# The run's own Reference (baseline == itself) scores itself; others leave the baseline to its own job.
[ "$(basename "$RUN_BASELINE")" = "$RUN_ID" ] || export SKIP_BASELINE_SCORE=1
bash "$HERE/slurm/eval.sbatch" "$EXP"

# pre_event runs only (pre_event_launch.sh): free the label matrices of a trained and evaluated run
if [ -e "$(dirname "$EXP")/_jobs/DROP_LABELS" ] && [ -s "$EXP/results/tuning_panel_metrics.parquet" ]; then
  case "$TASK_LABELS_DIR" in
    */data/v3.1_min100/pre_event/"$RUN_ID") rm -f "$TASK_LABELS_DIR"/train/*.labels.npy; echo "label matrices of $RUN_ID deleted";;
  esac
fi

# refresh the visual dashboard (experiments/sampling/grid/dashboard.html); never fails the job
$EQ_PY /home/omerdw/final_project/experiments/sampling_pipeline/grid_dashboard.py || echo "dashboard rebuild failed (ignored)"
