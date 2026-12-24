#!/bin/bash
#SBATCH --job-name=eq_setup
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/setup_%j.out

# Installs the two Python environments the pipeline needs:
#   1. EveryQuery/.venv           - the repo's uv.lock (torch, lightning, meds-torchdata, ...)
#   2. envs/meds_etl              - MIMIC-IV -> MEDS ETL (MIMIC-IV-MEDS), kept separate so its
#                                   MEDS-transforms pins cannot clash with EveryQuery's.
# Safe to re-run: uv skips what is already installed.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600

echo "== $(date) EveryQuery venv"
cd /home/omerdw/final_project/EveryQuery
uv sync --group dev
.venv/bin/python -c 'import every_query, torch, lightning; print("every_query OK, torch", torch.__version__)'

echo "== $(date) MEDS ETL venv"
cd /home/omerdw/final_project
mkdir -p envs
[ -x envs/meds_etl/bin/python ] || uv venv --python 3.11 envs/meds_etl
uv pip install --python envs/meds_etl/bin/python "MIMIC-IV-MEDS==0.2.0"
envs/meds_etl/bin/meds-extract-run --help | head -5

echo "== $(date) DONE"
