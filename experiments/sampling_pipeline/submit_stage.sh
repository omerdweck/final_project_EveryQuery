#!/bin/bash
# Submit one budget stage of the Method A grid (METHOD_A_GRID_PLAN.md), at most 3 jobs at a time.
#   bash submit_stage.sh 1M labels    # create the run folders, CPU labels only (3 at a time)
#   bash submit_stage.sh 1M gpu       # train + eval (3 at a time), after the labels; add a job id to wait on
#   bash submit_stage.sh 1M all       # both, the GPU array waiting on the labels
# The stage's own Reference (1M, 10M) builds its labels first: the others need its realized label statistics.
set -euo pipefail
N=${1:?usage: submit_stage.sh <1M|5M|10M> <labels|gpu|all> [dependency job id]}
WHAT=${2:-all}
WAIT=${3:-}
HERE=/home/omerdw/final_project/experiments/sampling_pipeline
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
GRID=/home/omerdw/final_project/experiments/sampling/grid
mkdir -p "$GRID/_stage_$N"
LIST="$GRID/_stage_$N/runs.txt"
$EQ_PY "$HERE/grid.py" "$N" > "$LIST"
K=$(($(wc -l < "$LIST") - 1))
LOG="$GRID/_stage_$N"
echo "stage $N: $((K + 1)) runs -> $LIST"
common=(--parsable --kill-on-invalid-dep=yes --chdir="$LOG")
# Label memory: 1M peaked ~67GB, 5M ~93GB (64G cap crashed one 5M run); 10M gets 256G.
labmem=(); [ "$N" = 10M ] && labmem=(--mem=256G)
lab=""
if [ "$WHAT" = labels ] || [ "$WHAT" = all ]; then
  if head -1 "$LIST" | grep -q "/REF_N$N\$"; then
    sed -n 1p "$LIST" > "$LOG/ref.txt"; sed -n '2,$p' "$LIST" > "$LOG/rest.txt"
    ref=$(sbatch "${common[@]}" "${labmem[@]}" --array=0-0 --job-name="lab_$N" --output="$LOG/labels_%A_%a.out" \
          "$HERE/slurm/grid_labels.sbatch" "$LOG/ref.txt")
    lab=$(sbatch "${common[@]}" "${labmem[@]}" --array=0-$((K - 1))%3 --job-name="lab_$N" --dependency=afterok:"$ref" \
          --output="$LOG/labels_%A_%a.out" "$HERE/slurm/grid_labels.sbatch" "$LOG/rest.txt")
    echo "labels: reference $ref, then $lab (array of $K, 3 at a time)"
    lab="$ref:$lab"
  else
    lab=$(sbatch "${common[@]}" "${labmem[@]}" --array=0-$K%3 --job-name="lab_$N" --output="$LOG/labels_%A_%a.out" \
          "$HERE/slurm/grid_labels.sbatch" "$LIST")
    echo "labels: $lab (array of $((K + 1)), 3 at a time)"
  fi
fi
if [ "$WHAT" = gpu ] || [ "$WHAT" = all ]; then
  dep=()
  d=${lab:-$WAIT}
  [ -n "$d" ] && dep=(--dependency=afterok:"$d")
  # CPU memory per GPU, from measured peaks (memwatch probes 2026-12-20, train + eval; page cache excluded):
  # 1M 14.6G, 5M 20.3G, 10M 29.3G (dataset load at start; training then 20-27G).  The HPC limit is 24G per GPU.
  case "$N" in 1M) gmem=18G;; 5M) gmem=24G;; 10M) gmem=32G;; *) gmem=24G;; esac
  g=$(sbatch "${common[@]}" "${dep[@]}" --mem-per-gpu="$gmem" --array=0-$K%3 --job-name="gpu_$N" --output="$LOG/gpu_%A_%a.out" \
      "$HERE/slurm/grid_gpu.sbatch" "$LIST")
  echo "gpu: $g (array of $((K + 1)), 3 at a time)"
fi
