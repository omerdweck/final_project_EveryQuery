# shellcheck shell=bash
# Shared setup for the pipeline jobs: EveryQuery paths/venv (env.sh), the ETL venv, helpers.
#
# MIMIC_VERSION selects the dataset (default 2.2). v2.2 keeps env.sh's original paths
# (data/MEDS_cohort, data/tensorized_cohort, ...); any other version gets its own tree under
# data/v<version>/ so the two can never overwrite each other. Set it with
#   sbatch --export=ALL,MIMIC_VERSION=3.1 <script>      (submit_data_chain.sh does this)
source /home/omerdw/final_project/EveryQuery/env.sh
export ETL_BIN=/home/omerdw/final_project/envs/meds_etl/bin
export EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
export POLARS_SKIP_CPU_CHECK=1   # polars[rtcompat] is installed, so old (no-AVX2) nodes are fine

export MIMIC_VERSION=${MIMIC_VERSION:-2.2}
export RAW_MIMIC_DIR="$EQ_ROOT/mimiciv/$MIMIC_VERSION"
if [[ "$MIMIC_VERSION" != "2.2" ]]; then
  V="$EQ_ROOT/v$MIMIC_VERSION"
  export DATA_DIR="$V/MEDS_cohort"
  export TOKENIZED_EVENTS_DIR="$V/tokenized_events"
  export TENSORIZED_COHORT_DIR="$V/tensorized_cohort"
  export ONTOLOGY_DIR="$V/ontology"
  export MULTITASK_TASKS_DIR="$V/multitask_tasks"
  export EVAL_SEQ_TASKS_DIR="$V/eval_sequences"
  export TRAINING_OUTPUT_DIR="$V/results"
fi

source /home/omerdw/final_project/slurm/memwatch.sh
stage() { echo; echo "==== $(date '+%F %T') [$(hostname)] MIMIC v$MIMIC_VERSION: $*"; memwatch_phase "$*"; }
die()   { echo "CHECK FAILED: $*" >&2; exit 1; }
