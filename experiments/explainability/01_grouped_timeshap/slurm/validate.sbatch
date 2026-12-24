#!/bin/bash
#SBATCH --job-name=tshap_val
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12],cs-4090-09
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-gpu=12G   # same loader as explain.sbatch (measured peak 8.4G, memwatch, 2026-12-20)
#SBATCH --time=12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# H2 checks on a finished full run: deletion curves (attribution order vs 10 random orders)
# and cascading weight randomization, both on the event level of each context's primary code.
#   sbatch --chdir=experiments/explainability/01_grouped_timeshap/logs \
#     experiments/explainability/01_grouped_timeshap/slurm/validate.sbatch [ATTR_NAME]
set -euo pipefail
umask 077
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
HERE=/home/omerdw/final_project/experiments/explainability/01_grouped_timeshap
NAME=${1:-main}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "gpu: $GPU   node: $(hostname)   attr: $NAME"
case "$GPU" in *"RTX 4090"*|*"RTX 3090"*) ;; *) echo "wrong card ($GPU), refusing to run"; exit 1;; esac
memwatch_phase deletion
$EQ_PY $HERE/code/validate.py deletion --attr $HERE/results/attr/$NAME --out $HERE/results/validation/${NAME}_deletion.parquet --max-contexts 500
memwatch_phase randomize
$EQ_PY $HERE/code/validate.py randomize --attr $HERE/results/attr/$NAME --out $HERE/results/validation/${NAME}_randomize.csv --max-contexts 100
