#!/bin/bash
#SBATCH --job-name=eq_prep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/%u/final_project/slurm/logs/prep_%j.out
#SBATCH --error=/home/%u/final_project/slurm/logs/prep_%j.err

# Steps 1 + 3 of the README (preprocess, then training labels for train and tuning).
# Expects a raw MEDS cohort at $DATA_DIR (data/{split}/*.parquet, metadata/codes.parquet).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
source /home/omerdw/final_project/EveryQuery/env.sh

EQ_process_data \
    input_dir="$DATA_DIR" \
    intermediate_dir="$TOKENIZED_EVENTS_DIR" \
    output_dir="$TENSORIZED_COHORT_DIR"

for split in train tuning; do
    EQ_generate_multitask_sequences \
        data_dir="$TOKENIZED_EVENTS_DIR" \
        out_dir="$MULTITASK_TASKS_DIR" \
        query_codes="$TENSORIZED_COHORT_DIR" \
        split="$split" \
        num_bounds=5 \
        max_workers="$SLURM_CPUS_PER_TASK"
done
