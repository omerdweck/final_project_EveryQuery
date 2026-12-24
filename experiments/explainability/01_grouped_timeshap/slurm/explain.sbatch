#!/bin/bash
#SBATCH --job-name=tshap
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12],cs-4090-09
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-gpu=12G   # measured peak 8.4G (memwatch, 2026-12-20)
#SBATCH --time=1-00:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Grouped TimeSHAP, full cohort: array task i explains contexts [i*COUNT, (i+1)*COUNT).
# The setting (coalitions, eta, feature level) is the one chosen in the pilot.
#   sbatch --array=0-3 --chdir=experiments/explainability/01_grouped_timeshap/logs \
#     experiments/explainability/01_grouped_timeshap/slurm/explain.sbatch NC ETA FEATURE_LEVEL [RUN_DIR] [OUT_NAME]
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
HERE=/home/omerdw/final_project/experiments/explainability/01_grouped_timeshap
NC=${1:?n_coalitions}; ETA=${2:?eta}; FL=${3:?feature level}
RUN_DIR=${4:-/home/omerdw/final_project/data/v3.1/results/grid_REF_N10M/2026-12-16/20-23-46}
NAME=${5:-main}
COUNT=${COUNT:-1000}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "task $SLURM_ARRAY_TASK_ID   gpu: $GPU   node: $(hostname)   run: $RUN_DIR"
case "$GPU" in *"RTX 4090"*|*"RTX 3090"*) ;; *) echo "wrong card ($GPU), refusing to run"; exit 1;; esac
$EQ_PY $HERE/code/explain.py --run-dir "$RUN_DIR" --cohort $HERE/results/cohort.parquet \
  --out-dir $HERE/results/attr/$NAME --n-coalitions $NC --eta $ETA --feature-level $FL \
  --start $((SLURM_ARRAY_TASK_ID * COUNT)) --count $COUNT
