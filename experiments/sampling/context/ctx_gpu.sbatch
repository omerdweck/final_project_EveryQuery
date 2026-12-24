#!/bin/bash
#SBATCH --job-name=ctx1024
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=18G   # measured peak of a 1M train + eval: 14.6G (memwatch, 2026-12-20)
#SBATCH --time=0-10:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/sampling/context/logs/ctx_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
# Context-window pilot: max_seq_len 1024 vs 256, everything else identical; two jobs in parallel:
#   sbatch ctx_gpu.sbatch 256     # train CTX256_N1M -> eval -> row dump
#   sbatch ctx_gpu.sbatch 1024    # probe (600 steps) -> CTX1024_N1M, 2 epochs if projected <= MAX_HOURS, else
#                                 # 1 epoch for BOTH windows (this job trains both) -> eval -> row dump
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
EXPS=/home/omerdw/final_project/experiments
CTX=$EXPS/sampling/context
COMMON=$EXPS/common
PIPE=/home/omerdw/final_project/slurm/pipeline
DUMP=$EQ_ROOT/v3.1/context_window; mkdir -p "$DUMP"
CODES=$EXPS/analysis/02_xgb_rare_dx/results/codes.parquet
WIN=${1:?usage: ctx_gpu.sbatch <256|1024>}
case "$WIN" in 256|1024) ;; *) die "window must be 256 or 1024";; esac
MAX_HOURS=${MAX_HOURS:-2.9}
STEPS_EPOCH=$(( 1000000 / 96 ))
export TASK_LABELS_DIR=$EQ_ROOT/v3.1/grid/REF_N1M
echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  node: $(hostname)"

ck() { echo "+trainer.callbacks.step_checkpoint={_target_: lightning.pytorch.callbacks.ModelCheckpoint, dirpath: \${trainer.default_root_dir}/step_checkpoints, every_n_train_steps: $1, save_top_k: -1, save_weights_only: true}"; }
resolve() { eval "$($EQ_PY "$COMMON/runcfg.py" "$1" --shell)"; }

train() {  # <exp dir> <window> <epochs>
  local exp=$1 win=$2 ep=$3 want met got
  resolve "$exp"
  if [ -n "$RUN_RUN_DIR_RESOLVED" ]; then echo "already trained: $RUN_RUN_DIR_RESOLVED"; return; fi
  want=$(( STEPS_EPOCH * ep ))
  EXP_NAME=$RUN_EXP_NAME bash "$PIPE/04_train.sbatch" "$(ck $(( want / 10 )))" \
    datamodule.config.max_seq_len="$win" trainer.max_epochs="$ep"
  met=$(ls -t "$TRAINING_OUTPUT_DIR/$RUN_EXP_NAME"/*/*/loggers/lightning_logs/*/metrics.csv | head -1)
  got=$($EQ_PY -c "import csv,sys; print(max(int(r['step']) for r in csv.DictReader(open(sys.argv[1])) if r['step']))" "$met")
  echo "trained steps: $got of $want ($met)"
  # metrics are logged every 50 steps
  if [ "$got" -lt $(( want - 60 )) ]; then
    $EQ_PY "$COMMON/early_stopped.py" "$met" || die "training stopped early ($got < $want)"
  fi
}
dump() {  # <exp dir>: per-row scores of the 40 diagnoses at 30 days
  resolve "$1"
  stage "row dump: $RUN_ID"
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$EQ_ROOT/v3.1/eval_vocab_panel" \
    --out "$DUMP/panel30d_$RUN_ID.parquet" --dump-codes "$CODES" --dump-horizon 30 --dump-out "$DUMP/rows_$RUN_ID.parquet"
}
evaluate() {  # <exp dir>
  resolve "$1"
  bash "$PIPE/05_eval.sbatch" "$RUN_RUN_DIR_RESOLVED" in_icu /home/omerdw/final_project/eval/v3.1/mimic_table7_tasks.yaml
  stage "held-out panel: $RUN_ID"
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$EQ_ROOT/v3.1/eval_vocab_panel" \
    --out "$1/results/panel_metrics.parquet"
}

if [ "$WIN" = 256 ]; then
  stage "train 256, 2 epochs"
  train "$CTX/CTX256_N1M" 256 2
  evaluate "$CTX/CTX256_N1M"
  dump "$CTX/CTX256_N1M"
  stage "DONE"; exit 0
fi

BIG=$CTX/CTX1024_N1M; SMALL=$CTX/CTX256_N1M; EPOCHS=2
resolve "$BIG"
if [ -z "$RUN_RUN_DIR_RESOLVED" ]; then
  stage "probe: 600 steps at 1024"
  P=$TRAINING_OUTPUT_DIR/_memprobe/ctx1024_$SLURM_JOB_ID
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$CTX/logs/probe_gpu_$SLURM_JOB_ID.csv" & SMI=$!
  EXP_NAME=_memprobe/ctx1024_$SLURM_JOB_ID bash "$PIPE/04_train.sbatch" "$(ck 100)" \
    datamodule.config.max_seq_len=1024 +trainer.max_steps=600 || die "probe failed (out of GPU memory? then batch 48 x accumulate 2)"
  kill $SMI || true
  D=$(ls -d "$P"/*/*/ | head -1)
  grep -E "max_seq_len|max_position_embeddings" "$D/resolved_config.yaml"
  cat "$D"/loggers/lightning_logs/*/metrics.csv
  echo "probe GPU peak MiB: $(cut -d, -f1 "$CTX/logs/probe_gpu_$SLURM_JOB_ID.csv" | sort -n | tail -1)"
  # step checkpoints 100 -> 500: before the first validation (step 520); +7% for the 40 validations
  read -r HOURS OK < <($EQ_PY - "$D/step_checkpoints" $(( STEPS_EPOCH * 2 )) "$MAX_HOURS" <<'PY'
import sys
from pathlib import Path
t = {int(p.stem.split("step=")[1]): p.stat().st_mtime for p in Path(sys.argv[1]).glob("*.ckpt")}
h = (t[500] - t[100]) / 400 * int(sys.argv[2]) * 1.07 / 3600
print(f"{h:.2f}", int(h <= float(sys.argv[3])))
PY
)
  echo "PROBE: projected 1024 training, 2 epochs: $HOURS h (limit $MAX_HOURS)"
  case "$P" in */results/_memprobe/ctx1024_*) rm -rf "$P";; esac
  if [ "$OK" != 1 ]; then
    EPOCHS=1; BIG=$CTX/CTX1024_N1M_ep1; SMALL=$CTX/CTX256_N1M_ep1
    for w in 1024 256; do
      e=$CTX/CTX${w}_N1M_ep1; mkdir -p "$e/logs" "$e/results"; cp "$CTX/CTX1024_N1M/sampler.yaml" "$e/"
      sed -e "s/^id: .*/id: CTX${w}_N1M_ep1/" -e "s/^title: .*/title: \"Context window $w, 1 epoch (N = 1M)\"/" \
          -e "s/^exp_name: .*/exp_name: ctx${w}_N1M_ep1/" -e "s/^max_seq_len: .*/max_seq_len: $w/" \
          -e "s#^baseline: .*#baseline: CTX256_N1M_ep1#" "$CTX/CTX1024_N1M/run.yaml" > "$e/run.yaml"
    done
    echo "over the limit: 1 epoch for both windows"
  fi
fi
stage "train 1024, $EPOCHS epoch(s)"
train "$BIG" 1024 "$EPOCHS"
if [ "$EPOCHS" = 1 ]; then stage "train 256, 1 epoch"; train "$SMALL" 256 1; evaluate "$SMALL"; dump "$SMALL"; fi
evaluate "$BIG"
dump "$BIG"
stage "summary"
$EQ_PY "$COMMON/summarize_run.py" "$BIG" || echo "summary failed (ignored)"
echo "COMPARE: --ctx $BIG --ref $SMALL"
stage "DONE"
