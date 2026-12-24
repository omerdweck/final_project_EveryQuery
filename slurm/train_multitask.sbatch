#!/bin/bash
#SBATCH --job-name=eq_train
#SBATCH --partition=main
#SBATCH --gres=gpu:rtx_3090:1          # needs Ampere+ for bf16-mixed: rtx_3090 / rtx_4090 / rtx_6000 / rtx_pro_6000 / l40s (NOT gtx_1080 / rtx_2080)
#SBATCH --cpus-per-task=10             # datamodule.num_workers=8 + main process
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/%u/final_project/slurm/logs/train_%j.out
#SBATCH --error=/home/%u/final_project/slurm/logs/train_%j.err

set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
source /home/omerdw/final_project/EveryQuery/env.sh

echo "host=$(hostname) job=$SLURM_JOB_ID gpu=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))'

# Logger: W&B if WANDB_ENTITY is set, otherwise CSV under <run>/loggers/
if [[ -n "${WANDB_ENTITY:-}" ]]; then
    LOGGER_ARGS=()
else
    LOGGER_ARGS=('~trainer.logger' '+trainer.logger={_target_: lightning.pytorch.loggers.CSVLogger, save_dir: ${trainer.default_root_dir}/loggers}')
fi

# Add `lightning_module.model.ontology_dir="$ONTOLOGY_DIR"` if you built an ontology.
# Extra Hydra overrides can be passed on the sbatch command line: sbatch train_multitask.sbatch trainer.max_epochs=2
EQ_train --config-name=conditional_multitask_ar_config \
    output_dir="$TRAINING_OUTPUT_DIR" \
    datamodule.config.tensorized_cohort_dir="$TENSORIZED_COHORT_DIR" \
    datamodule.config.task_labels_dir="$MULTITASK_TASKS_DIR" \
    datamodule.num_workers=8 \
    +trainer.enable_progress_bar=false \
    "${LOGGER_ARGS[@]}" \
    "$@"
