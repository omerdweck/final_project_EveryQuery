#!/bin/bash
#SBATCH --job-name=eq_eval
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=18G   # measured peak 14.8G (5M/10M runs) (memwatch, 2026-12-20)
#SBATCH --time=0-12:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=END,FAIL

# Step 3 (GPU) for ANY sampling experiment:  sbatch eval.sbatch <exp_dir>   (after training)
# Table 7, all-vocabulary panel (this run; the baseline once), panel along training, summaries.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
EXP=$(realpath "${1:?usage: eval.sbatch <exp_dir>}")
export MIMIC_VERSION=${MIMIC_VERSION:-3.1}
source /home/omerdw/final_project/slurm/pipeline/common.sh
COMMON=/home/omerdw/final_project/experiments/common
eval "$($EQ_PY "$COMMON/runcfg.py" "$EXP" --shell)"
RUN=$RUN_RUN_DIR_RESOLVED
BASE=$(dirname "$EXP")/${RUN_BASELINE:-00_baseline}
[ -n "$RUN" ] && [ -d "$RUN" ] || die "no trained run for $RUN_EXP_NAME"
eval "$($EQ_PY "$COMMON/runcfg.py" "$BASE" --shell)"
BASE_RUN=$RUN_RUN_DIR_RESOLVED
PANEL_DIR=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel
cd "$EXP/logs"

stage "Table 7 (shared pipeline 05_eval, in_icu cohort as for the baseline)"
# The task file must match the dataset's ontology (the v3.1 baseline grid was built from eval/v3.1/; the
# default eval/mimic_table7_tasks.yaml is the v2.2 mapping and differs on 3 lab thresholds).
TASKS=/home/omerdw/final_project/eval/v$MIMIC_VERSION/mimic_table7_tasks.yaml
[ -s "$TASKS" ] || TASKS=/home/omerdw/final_project/eval/mimic_table7_tasks.yaml
bash /home/omerdw/final_project/slurm/pipeline/05_eval.sbatch "$RUN" in_icu "$TASKS"

stage "panel: this run"
DELTA=()
[ -s "$EXP/results/prior_delta.parquet" ] && DELTA=(--delta "$EXP/results/prior_delta.parquet")
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN" --panel-dir "$PANEL_DIR" --out "$EXP/results/panel_metrics.parquet" "${DELTA[@]}"
# SKIP_BASELINE_SCORE (grid stages): the baseline is a Reference trained in the same stage and scores itself in
# its own eval; scoring it here could race with that job on the same output file.
if [ ! -s "$BASE/results/panel_metrics.parquet" ] && [ -z "${SKIP_BASELINE_SCORE:-}" ]; then
  stage "panel: baseline (once)"
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$BASE_RUN" --panel-dir "$PANEL_DIR" --out "$BASE/results/panel_metrics.parquet"
fi

stage "tuning panel (selection; natural tuning split)"
TPANEL=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel_tuning
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN" --panel-dir "$TPANEL" --split tuning \
  --out "$EXP/results/tuning_panel_metrics.parquet" "${DELTA[@]}"
if [ ! -s "$BASE/results/tuning_panel_metrics.parquet" ] && [ -z "${SKIP_BASELINE_SCORE:-}" ]; then
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$BASE_RUN" --panel-dir "$TPANEL" --split tuning \
    --out "$BASE/results/tuning_panel_metrics.parquet"
fi

stage "panel along training (step checkpoints, 204,800-context subset)"
mkdir -p "$EXP/results/panel_steps"
for ck in "$RUN"/step_checkpoints/*.ckpt "$RUN/checkpoints/last.ckpt"; do
  [ -s "$ck" ] || continue
  step=$($EQ_PY -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['global_step'])" "$ck")
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN" --ckpt "$ck" --panel-dir "$PANEL_DIR" \
    --max-batches 800 --out "$EXP/results/panel_steps/step=$step.parquet"
done

stage "summaries + comparison"
[ -n "${SKIP_BASELINE_SCORE:-}" ] || $EQ_PY "$COMMON/summarize_run.py" "$BASE"
$EQ_PY "$COMMON/summarize_run.py" "$EXP"
$EQ_PY "$COMMON/compare_runs.py"
stage "DONE"
