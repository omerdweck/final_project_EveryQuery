#!/bin/bash
#SBATCH --job-name=grid_lab
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Grid stage, CPU array task: training labels of the run on line SLURM_ARRAY_TASK_ID+1 of the list file.
#   sbatch --array=0-K%3 grid_labels.sbatch <runs.txt>      (submit_stage.sh does this)
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
EXP=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${1:?usage: grid_labels.sbatch <runs.txt>}")
[ -n "$EXP" ] || { echo "no run for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "run: $EXP"
mkdir -p "$EXP/logs"
exec bash /home/omerdw/final_project/experiments/sampling_pipeline/slurm/labels.sbatch "$EXP"
