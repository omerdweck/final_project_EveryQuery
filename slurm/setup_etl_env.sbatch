#!/bin/bash
#SBATCH --job-name=etl_setup
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/etl_setup_%j.out

# Only the MIMIC-IV -> MEDS ETL environment (no torch), so step 1 can start while the
# EveryQuery venv is still downloading. Shares the uv cache with setup_envs.sbatch (uv locks it).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
export PATH="$HOME/.local/bin:$PATH"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600

cd /home/omerdw/final_project
mkdir -p envs
[ -x envs/meds_etl/bin/python ] || uv venv --python 3.11 envs/meds_etl
uv pip install --python envs/meds_etl/bin/python "MIMIC-IV-MEDS==0.2.0"
envs/meds_etl/bin/meds-extract-run --help | head -5
echo "== $(date) DONE"
