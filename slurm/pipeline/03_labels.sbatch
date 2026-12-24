#!/bin/bash
#SBATCH --job-name=eq03_labels
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/03_labels_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# Step 4: training labels. Paper §3.3: 5M training contexts, 5 windows each; the sampler's
# defaults are the paper's window distribution. Tuning only needs enough rows for validation
# (limit_val_batches=100 x batch 96), so it gets 200k.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
source /home/omerdw/final_project/slurm/pipeline/common.sh

for spec in "train 5000000" "tuning 200000"; do
  set -- $spec
  stage "EQ_generate_multitask_sequences split=$1 n=$2"
  EQ_generate_multitask_sequences \
    data_dir="$TOKENIZED_EVENTS_DIR" \
    out_dir="$MULTITASK_TASKS_DIR" \
    query_codes="$TENSORIZED_COHORT_DIR" \
    split="$1" \
    num_training_examples="$2" \
    num_bounds=5 \
    ontology_dir="$ONTOLOGY_DIR" \
    max_workers=8
  [ -s "$MULTITASK_TASKS_DIR/$1/_multitask_manifest.json" ] || die "no manifest for $1"
  du -sh "$MULTITASK_TASKS_DIR/$1"
done
stage "DONE"
