#!/bin/bash
#SBATCH --job-name=posw
#SBATCH --partition=main
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=18G   # 1M runs peak at 14.6G (memwatch); this is 0.5M
#SBATCH --time=0-02:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/sampling/pos_weight/logs/%x_%A_%a.out
# Loss-weight pilot: 500K contexts x 2 epochs. Array index = 3 x seed + arm (arm 0 baseline, 1 = x10, 2 = x3).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
S=$(( SLURM_ARRAY_TASK_ID / 3 + 1 )); ARM=(base w10 w3); A=${ARM[$(( SLURM_ARRAY_TASK_ID % 3 ))]}
D=$EQ_ROOT/v3.1/pos_weight; OUT=/home/omerdw/final_project/experiments/sampling/pos_weight/results; R=${A}_s$S
W=(); [ $A = base ] || W=(lightning_module.model.pos_weight_path=$D/$A.npy)
export TASK_LABELS_DIR=$D/s$S
stage "train $R on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
EXP_NAME=pos_weight/$R bash /home/omerdw/final_project/slurm/pipeline/04_train.sbatch seed=$(( 140798 + S )) "${W[@]}"
RUN=$(ls -d "$TRAINING_OUTPUT_DIR/pos_weight/$R"/*/* | tail -1)
grep pos_weight_path "$RUN/resolved_config.yaml"
# last checkpoint, not best: "best" is chosen by each arm's own weighted loss. AUROC/AUPRC only (logits keep the weight's shift)
for P in tuning:eval_vocab_panel_tuning held_out:eval_vocab_panel; do
  stage "panel ${P%%:*}"
  $EQ_PY /home/omerdw/final_project/experiments/common/vocab_panel_score.py --run-dir "$RUN" --ckpt last --split ${P%%:*} \
    --panel-dir "$EQ_ROOT/v3.1/${P##*:}" --max-batches 2400 --num-workers 8 --out "$OUT/$R.${P%%:*}.parquet"
done
stage DONE
