#!/bin/bash
#SBATCH --job-name=memprobe
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12]
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=0-08:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/memwatch/memprobe_%j.out
# Measure the real memory of one grid GPU job (grid_gpu.sbatch: train + eval) without touching any result:
#   sbatch memprobe_grid_gpu.sbatch <exp_dir> [max_train_steps]
# Training: the run's own labels and settings (04_train.sbatch, same workers), into
#   data/v3.1/results/_memprobe/<run>/ (deleted at the end), stopped after max_train_steps (default: full run).
# Eval: every step of eval.sbatch on the run's existing trained model, read through a run folder of
#   symlinks in $SLURM_TMPDIR, writing only there (2 of the step checkpoints: each is the same process).
# Report: memwatch peak per stage at the end of the log.
set -euo pipefail
umask 077
EXP=$(realpath "${1:?usage: memprobe_grid_gpu.sbatch <exp_dir> [max_train_steps]}")
STEPS=${2:-}
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
memwatch_start
COMMON=/home/omerdw/final_project/experiments/common
eval "$($EQ_PY "$COMMON/runcfg.py" "$EXP" --shell)"
echo "probe: $RUN_ID  N=$RUN_N_PROMPTS  steps=${STEPS:-full}  gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  node: $(hostname)"
REAL_RUN=$RUN_RUN_DIR_RESOLVED
[ -d "$REAL_RUN" ] || die "no trained run for $RUN_ID"

# ---- training (as grid_gpu.sbatch calls it) ----
export EXP_NAME="_memprobe/$RUN_ID" TASK_LABELS_DIR="$RUN_LABELS_DIR_RESOLVED"
PROBE_OUT="$TRAINING_OUTPUT_DIR/$EXP_NAME"
case "$PROBE_OUT" in */results/_memprobe/*) ;; *) die "unexpected probe output $PROBE_OUT";; esac
memwatch_trap 'rm -rf "$PROBE_OUT"'
EVERY=$(( RUN_N_PROMPTS * 2 / 96 / 10 ))
CK="+trainer.callbacks.step_checkpoint={_target_: lightning.pytorch.callbacks.ModelCheckpoint, dirpath: \${trainer.default_root_dir}/step_checkpoints, every_n_train_steps: $EVERY, save_top_k: -1, save_weights_only: true}"
EXTRA=()
[ -n "$STEPS" ] && EXTRA=(+trainer.max_steps="$STEPS")
[ -n "${RUN_TRAIN_SEED:-}" ] && EXTRA+=(seed="$RUN_TRAIN_SEED")
bash /home/omerdw/final_project/slurm/pipeline/04_train.sbatch "$CK" "${EXTRA[@]}" || echo "probe: training exited $? (memory still measured)"

# ---- eval (eval.sbatch, outputs redirected) ----
T=${SLURM_TMPDIR:-$(mktemp -d)}/memprobe_$RUN_ID
FAKE=$T/run; OUT=$T/results
mkdir -p "$FAKE/step_checkpoints" "$OUT/panel_steps"
for f in "$REAL_RUN"/* "$REAL_RUN"/.hydra; do
  case "$(basename "$f")" in eval_table7*|step_checkpoints) ;; *) ln -s "$f" "$FAKE/";; esac
done
ls "$REAL_RUN"/step_checkpoints/*.ckpt | head -2 | xargs -I{} ln -s {} "$FAKE/step_checkpoints/"
TASKS=/home/omerdw/final_project/eval/v$MIMIC_VERSION/mimic_table7_tasks.yaml
bash /home/omerdw/final_project/slurm/pipeline/05_eval.sbatch "$FAKE" in_icu "$TASKS"
PANEL_DIR=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel
DELTA=()
[ -s "$EXP/results/prior_delta.parquet" ] && DELTA=(--delta "$EXP/results/prior_delta.parquet")
stage "panel: this run"
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$FAKE" --panel-dir "$PANEL_DIR" --out "$OUT/panel_metrics.parquet" "${DELTA[@]}"
stage "tuning panel"
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$FAKE" --panel-dir "${PANEL_DIR}_tuning" --split tuning \
  --out "$OUT/tuning_panel_metrics.parquet" "${DELTA[@]}"
stage "panel along training (2 step checkpoints)"
for ck in "$FAKE"/step_checkpoints/*.ckpt; do
  step=$($EQ_PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['global_step'])" "$ck")
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$FAKE" --ckpt "$ck" --panel-dir "$PANEL_DIR" \
    --max-batches 800 --out "$OUT/panel_steps/step=$step.parquet"
done
stage "DONE"
