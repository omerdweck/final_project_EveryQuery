#!/bin/bash
#SBATCH --job-name=ctxcmp
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=0-02:00:00
#SBATCH --output=/home/omerdw/final_project/experiments/analysis/07_context_window/logs/compare_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL
# Context window 1024 vs 256, after both sampling/context/ctx_gpu.sbatch jobs (CPU only).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start
umask 077
export POLARS_SKIP_CPU_CHECK=1 POLARS_MAX_THREADS=8 OMP_NUM_THREADS=1
C=/home/omerdw/final_project/experiments/sampling/context
A=/home/omerdw/final_project/experiments/analysis/07_context_window
S=""; [ -s "$C/CTX1024_N1M_ep1/results/panel_metrics.parquet" ] && S=_ep1
/home/omerdw/final_project/EveryQuery/.venv/bin/python "$A/code/compare_context.py" \
  --ctx "$C/CTX1024_N1M$S" --ref "$C/CTX256_N1M$S" --out "$A/results" --n-boot 500
echo "COMPARISON DONE"
