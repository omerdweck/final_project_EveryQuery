#!/bin/bash
#SBATCH --job-name=tshap_pilot
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint=rtx_4090|rtx_3090
#SBATCH --exclude=cs-pheno-[01-11],ise-pheno-[01-12],cs-4090-09
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-gpu=12G   # measured peak 8.4G (explain) (memwatch, 2026-12-20)
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Grouped TimeSHAP pilot on REF_N10M (research plan 7.5): every setting of the grid below on the same
# PILOT_N contexts, with coalition seed = SLURM_ARRAY_TASK_ID.  Three seeds -> stability per setting
# (slurm/pilot_report.sh afterwards).
#   sbatch --array=0-2 --chdir=experiments/explainability/01_grouped_timeshap/logs \
#          experiments/explainability/01_grouped_timeshap/slurm/pilot.sbatch
# Sub-grid: NCS="8192 16384" ETAS=0.01 FLS=fine sbatch ... (exported to the job)
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
HERE=/home/omerdw/final_project/experiments/explainability/01_grouped_timeshap
SEED=${SLURM_ARRAY_TASK_ID:-0}
PILOT_N=${PILOT_N:-20}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "seed $SEED   gpu: $GPU   node: $(hostname)"
case "$GPU" in *"RTX 4090"*|*"RTX 3090"*) ;; *) echo "wrong card ($GPU), refusing to run"; exit 1;; esac
for NC in ${NCS:-512 1024 2048 4096}; do
  for ETA in ${ETAS:-0.01 0.05 0.1 0.25}; do
    for FL in ${FLS:-fine coarse}; do
      OUT=$HERE/results/attr/pilot/c${NC}_e${ETA}_${FL}_s${SEED}
      [ -s "$OUT/config.json" ] && continue
      echo "==== $(date '+%F %T') coalitions $NC  eta $ETA  features $FL  seed $SEED"
      $EQ_PY $HERE/code/explain.py --cohort $HERE/results/pilot_cohort.parquet --out-dir "$OUT" \
        --n-coalitions $NC --eta $ETA --feature-level $FL --coalition-seed $SEED --count $PILOT_N
    done
  done
done
echo "DONE"
