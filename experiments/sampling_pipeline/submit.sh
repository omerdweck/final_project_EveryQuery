#!/bin/bash
# Run one sampling experiment as a SLURM chain (each step starts only if the previous succeeded):
#   labels (CPU ~1.5h) -> train (GPU ~4h, shared slurm/pipeline/04_train.sbatch, baseline hyper-parameters,
#   + a checkpoint every 10%) -> eval (GPU ~2h)
#
#   bash submit.sh <exp_dir>                 # labels -> train -> eval
#   bash submit.sh <exp_dir> labels-only     # only build + check the training labels (no GPU)
#   bash submit.sh <exp_dir> train           # train -> eval (labels exist)
#   bash submit.sh <exp_dir> eval            # eval only
set -euo pipefail
EXP=$(realpath "${1:?usage: submit.sh <exp_dir> [labels-only|train|eval]}")
FROM=${2:-labels}
HERE=/home/omerdw/final_project/experiments/sampling_pipeline
PIPE=/home/omerdw/final_project/slurm/pipeline
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
[ -s "$EXP/run.yaml" ] && [ -s "$EXP/sampler.yaml" ] || { echo "$EXP needs run.yaml and sampler.yaml"; exit 1; }
eval "$($EQ_PY "$HERE/../common/runcfg.py" "$EXP" --shell)"
mkdir -p "$EXP/logs"
STEP_CKPT='+trainer.callbacks.step_checkpoint={_target_: lightning.pytorch.callbacks.ModelCheckpoint, dirpath: ${trainer.default_root_dir}/step_checkpoints, every_n_train_steps: 10417, save_top_k: -1, save_weights_only: true}'
common=(--parsable --kill-on-invalid-dep=yes --chdir="$EXP/logs"
        --export=ALL,MIMIC_VERSION="$RUN_MIMIC_VERSION",EXP_NAME="$RUN_EXP_NAME",TASK_LABELS_DIR="$RUN_LABELS_DIR_RESOLVED")
dep=()
sub() { sbatch "${common[@]}" "${dep[@]}" "$@" | tail -1 | cut -d';' -f1; }
tag=${RUN_ID:0:12}
if [ "$FROM" = labels ] || [ "$FROM" = labels-only ]; then
  id=$(sub --job-name="${tag}_lab" --output="$EXP/logs/labels_%j.out" "$HERE/slurm/labels.sbatch" "$EXP")
  echo "labels -> job $id"; dep=(--dependency=afterok:"$id")
  [ "$FROM" = labels-only ] && exit 0
fi
if [ "$FROM" = labels ] || [ "$FROM" = train ]; then
  SEED=()
  [ -n "${RUN_TRAIN_SEED:-}" ] && SEED=(seed="$RUN_TRAIN_SEED")   # run.yaml train_seed (default: config 140799)
  id=$(sub --job-name="${tag}_train" --output="$EXP/logs/train_%j.out" "$PIPE/04_train.sbatch" "$STEP_CKPT" "${SEED[@]}")
  echo "train  -> job $id"; dep=(--dependency=afterok:"$id")
fi
id=$(sub --job-name="${tag}_eval" --output="$EXP/logs/eval_%j.out" "$HERE/slurm/eval.sbatch" "$EXP")
echo "eval   -> job $id"
