#!/bin/bash
#SBATCH --job-name=eq_labels
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL

# Step 1 (CPU) for ANY sampling experiment:  sbatch labels.sbatch <exp_dir>   (submit.sh does this)
# training labels from <exp_dir>/sampler.yaml -> integrity check (+repair) -> realized distribution ->
# prior correction vs the baseline -> the shared evaluation panel (built once).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
EXP=$(realpath "${1:?usage: labels.sbatch <exp_dir>}")
export MIMIC_VERSION=${MIMIC_VERSION:-3.1}
source /home/omerdw/final_project/slurm/pipeline/common.sh
PIPE=/home/omerdw/final_project/experiments/sampling_pipeline
COMMON=/home/omerdw/final_project/experiments/common
eval "$($EQ_PY "$COMMON/runcfg.py" "$EXP" --shell)"
BASE=$(dirname "$EXP")/${RUN_BASELINE:-00_baseline}
OUT=$RUN_LABELS_DIR_RESOLVED
PANEL_DIR=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel
CODES=$TENSORIZED_COHORT_DIR/metadata/codes.parquet
mkdir -p "$EXP/logs" "$EXP/results" "$BASE/results"
cd "$EXP/logs"

stage "training labels ($RUN_ID) -> $OUT/train"
$EQ_PY "$PIPE/generate_labels.py" config="$EXP/sampler.yaml" \
  data_dir="$TOKENIZED_EVENTS_DIR" out_dir="$OUT" query_codes="$TENSORIZED_COHORT_DIR" \
  ontology_dir="$ONTOLOGY_DIR" split=train max_workers=8 report_dir="$EXP/results"
# model selection stays on the natural tuning split. A real directory of per-file links: the dataset finds
# files with rglob, which does not descend into a symlinked directory.
rm -rf "$OUT/tuning" && cp -rs "$(realpath "$MULTITASK_TASKS_DIR/tuning")" "$OUT/tuning"

stage "integrity check (+ repair)"
$EQ_PY "$PIPE/validate_labels.py" --labels-dir "$OUT/train" --data-dir "$TOKENIZED_EVENTS_DIR" \
  --query-codes "$TENSORIZED_COHORT_DIR" --ontology-dir "$ONTOLOGY_DIR"

stage "realized training distribution"
ANCH=()
[ -s "${OUT}_artifacts/train/_anchors.parquet" ] && ANCH=(--anchors "${OUT}_artifacts/train/_anchors.parquet")
$EQ_PY "$COMMON/realized_label_stats.py" --labels-dir "$OUT/train" --codes "$CODES" \
  --out-prefix "$EXP/results/realized_train" "${ANCH[@]}" --workers 8 > "$EXP/logs/realized_train.log"
if [ ! -s "$BASE/results/realized_train.per_code.parquet" ]; then
  $EQ_PY "$COMMON/realized_label_stats.py" --labels-dir "$MULTITASK_TASKS_DIR/train" --codes "$CODES" \
    --out-prefix "$BASE/results/realized_train" --workers 8 > "$EXP/logs/realized_train_baseline.log"
fi
$EQ_PY "$COMMON/prior_correction.py" --train "$EXP/results/realized_train.per_code.parquet" \
  --reference "$BASE/results/realized_train.per_code.parquet" --out "$EXP/results/prior_delta.parquet"

if [ ! -s "${PANEL_DIR}_artifacts/panel.json" ]; then
  stage "shared evaluation panel: held_out, 2M natural contexts, horizons 1/7/30/90/365 d"
  $EQ_PY "$COMMON/vocab_panel_labels.py" data_dir="$TOKENIZED_EVENTS_DIR" out_dir="$PANEL_DIR" \
    query_codes="$TENSORIZED_COHORT_DIR" split=held_out n_contexts=2000000 max_workers=8
fi
$EQ_PY "$COMMON/summarize_run.py" "$EXP"
stage "DONE"
