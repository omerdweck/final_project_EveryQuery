#!/bin/bash
# Submit steps 1-3 (ETL -> preprocess+ontology -> labels) as a SLURM chain: each job starts only
# if the previous one succeeded; if one fails, the rest are cancelled automatically (+ email).
#   bash submit_data_chain.sh               # MIMIC v2.2, from step 1
#   bash submit_data_chain.sh 3.1           # MIMIC v3.1 (own tree under data/v3.1/)
#   bash submit_data_chain.sh 3.1 2         # v3.1, resume from step 2
set -euo pipefail
D=/home/omerdw/final_project/slurm/pipeline
VER=${1:-2.2}
FROM=${2:-1}
LOGS=/home/omerdw/final_project/slurm/logs
dep=()
submit() {  # submit <step> <script> <short name>
  [ "$1" -lt "$FROM" ] && return 0
  id=$(sbatch --parsable --kill-on-invalid-dep=yes "${dep[@]}" \
         --export=ALL,MIMIC_VERSION="$VER" \
         --job-name="eq0$1_${3}_v$VER" \
         --output="$LOGS/0$1_${3}_v${VER}_%j.out" \
         "$D/$2" 2>/dev/null | tail -1)
  echo "v$VER step $1  $2  -> job $id"
  dep=(--dependency=afterok:$id)
}
submit 1 01_etl.sbatch etl
submit 2 02_process.sbatch process
submit 3 03_labels.sbatch labels
squeue -u "$USER" -o "%.10i %.20j %.3t %.10M %R"
