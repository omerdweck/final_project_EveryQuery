#!/bin/bash
#SBATCH --job-name=tshap_t7
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12],cs-4090-09
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-gpu=12G   # same model + one grid as explain.sbatch (measured peak 8.4G, memwatch, 2026-12-20)
#SBATCH --time=12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Table 7 comparison: grouped TimeSHAP (feature level) of the Table 7 rows in results/table7/cohort.parquet
# (built by code/table7_cohort.py). Array task i explains rows [i*COUNT, (i+1)*COUNT).
#   sbatch --array=0-2 --chdir=experiments/explainability/01_grouped_timeshap/logs \
#     experiments/explainability/01_grouped_timeshap/slurm/explain_table7.sbatch [RUN_DIR] [OUT_NAME]
set -euo pipefail
umask 077
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
HERE=/home/omerdw/final_project/experiments/explainability/01_grouped_timeshap
RUN_DIR=${1:-/home/omerdw/final_project/data/v3.1/results/grid_REF_N10M/2026-12-16/20-23-46}
NAME=${2:-main}
COUNT=${COUNT:-1245}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "task $SLURM_ARRAY_TASK_ID   gpu: $GPU   node: $(hostname)   run: $RUN_DIR"
case "$GPU" in *"RTX 4090"*|*"RTX 3090"*) ;; *) echo "wrong card ($GPU), refusing to run"; exit 1;; esac
$EQ_PY $HERE/code/explain_table7.py --run-dir "$RUN_DIR" --out-name "$NAME" \
  --start $((SLURM_ARRAY_TASK_ID * COUNT)) --count $COUNT
