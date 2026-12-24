#!/bin/bash
#SBATCH --job-name=eq04_train
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=24G   # measured peak 5M 20.3G (memwatch, 2026-12-20)
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/04_train_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# Step 5: train EQ-multitask with the paper's hyperparameters (Table 3). Differences from the repo
# config: 6 layers (repo 12), lr 5e-4 (repo 2e-4), 2 epochs over the 5M contexts (repo 1) so the
# run is 5M*2/96 = 104,167 steps with 5% = 5,208 warmup steps, exactly Table 3.
# Everything else (hidden 384, 6 heads, batch 96, AdamW (0.9,0.98) eps 1e-8 wd 0.05, cosine,
# bf16-mixed, max_seq_len 256, rope time) is already the repo default.
# Extra Hydra overrides pass through: sbatch 04_train.sbatch seed=1
# EXP_NAME (env, default baseline_paper) names the run folder: $TRAINING_OUTPUT_DIR/$EXP_NAME/<date>/<time>
# TASK_LABELS_DIR (env, default $MULTITASK_TASKS_DIR) selects the training-label set (experiments/ sampling runs).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
source /home/omerdw/final_project/slurm/pipeline/common.sh
cd "$EQ_REPO"

stage "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

stage "EQ_train (paper Table 3 config)"
# The Python process sometimes segfaults on exit (exit 139) after training finished and best_model.ckpt
# was written (seen 2026-12-07 on 09_frac50).  Treat a non-zero exit as success only if this job wrote
# a new best_model.ckpt; otherwise fail as before (so the dependent eval job is not run).
START_MARK=$(mktemp); memwatch_trap 'rm -f "$START_MARK"'
set +e
EQ_train --config-name=conditional_multitask_ar_config \
  output_dir="$TRAINING_OUTPUT_DIR/${EXP_NAME:-baseline_paper}" \
  datamodule.config.tensorized_cohort_dir="$TENSORIZED_COHORT_DIR" \
  datamodule.config.task_labels_dir="${TASK_LABELS_DIR:-$MULTITASK_TASKS_DIR}" \
  datamodule.num_workers=$((SLURM_CPUS_PER_TASK - 2)) \
  lightning_module.model.ontology_dir="$ONTOLOGY_DIR" \
  lightning_module.model.config_overrides.num_hidden_layers=6 \
  lightning_module.optimizer.lr=5e-4 \
  trainer.max_epochs=2 \
  +trainer.enable_progress_bar=false \
  '~trainer.logger' \
  '+trainer.logger={_target_: lightning.pytorch.loggers.CSVLogger, save_dir: ${trainer.default_root_dir}/loggers}' \
  "$@"
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
  ckpt=$(find "$TRAINING_OUTPUT_DIR/${EXP_NAME:-baseline_paper}" -name best_model.ckpt -newer "$START_MARK" 2>/dev/null | head -1)
  if [ -n "$ckpt" ]; then
    echo "WARNING: EQ_train exited with $rc after writing $ckpt (crash on exit); treating the training as complete."
  else
    echo "EQ_train failed with exit code $rc and wrote no best_model.ckpt"; exit "$rc"
  fi
fi

stage "DONE"
ls -d "$TRAINING_OUTPUT_DIR/${EXP_NAME:-baseline_paper}"/*/*/checkpoints
