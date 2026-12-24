#!/bin/bash
#SBATCH --job-name=rarity_strata
#SBATCH --partition=main
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=20G   # measured peak 16.7G (memwatch, 2026-12-20)
#SBATCH --time=0-04:00:00
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL
# Stage 5 of the rarity analysis: re-score the Arm 0 baseline on both panels with the positives split by
# whether the code already occurs in the input context, and keep the histograms for calibration fits.
#   sbatch --chdir=experiments/analysis/01_rarity_errors/logs experiments/analysis/01_rarity_errors/slurm/rescore_strata.sbatch
# First a 20-batch check: the strata run must give exactly the plain run's metrics (same batches).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
export MIMIC_VERSION=3.1
source /home/omerdw/final_project/slurm/pipeline/common.sh
COMMON=/home/omerdw/final_project/experiments/common
EXP=/home/omerdw/final_project/experiments/sampling/00_baseline
OUT=/home/omerdw/final_project/experiments/analysis/01_rarity_errors/results
HIST=$(dirname "$MULTITASK_TASKS_DIR")/analysis_rarity_hist   # large: kept next to the data, not in git
mkdir -p "$HIST/check"
eval "$($EQ_PY "$COMMON/runcfg.py" "$EXP" --shell)"
PANEL=$(dirname "$MULTITASK_TASKS_DIR")/eval_vocab_panel

stage "check: 20 batches, plain vs in_context strata"
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$PANEL" --split held_out \
  --out "$HIST/check/plain.parquet" --max-batches 20
$EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$PANEL" --split held_out \
  --out "$HIST/check/strata.parquet" --max-batches 20 --strata in_context --save-hist "$HIST/check/hist.npz"
$EQ_PY - "$HIST/check" <<'EOF'
import sys, numpy as np, polars as pl
d = sys.argv[1]
a, b = pl.read_parquet(f"{d}/plain.parquet"), pl.read_parquet(f"{d}/strata.parquet")
for c in ("n", "n_pos", "auroc", "auprc", "brier"):
    x, y = a[c].to_numpy(), b[c].to_numpy()
    assert np.array_equal(np.isnan(x), np.isnan(y)) and np.allclose(x[~np.isnan(x)], y[~np.isnan(y)], atol=1e-12), c
h = np.load(f"{d}/hist.npz")
assert int(h["allc"][:, :, 1:].sum()) == int(a["n"].sum()), "histogram total != rows x codes"
s = pl.read_parquet(f"{d}/strata.parquet".replace(".parquet", ".strata.parquet"))
npos = s.filter(pl.col("stratum").is_in(["new_within", "recur_within"])).group_by("vocab_index", "horizon_days").agg(pl.col("n_pos").sum())
j = a.join(npos, on=["vocab_index", "horizon_days"], suffix="_s")
assert (j["n_pos"] == j["n_pos_s"]).all(), "strata positives do not add up"
print("check OK: strata run reproduces the plain run; strata positives add up")
EOF

for SPLIT in held_out tuning; do
  P=$PANEL; [ "$SPLIT" = tuning ] && P=${PANEL}_tuning
  stage "full $SPLIT panel with strata"
  $EQ_PY "$COMMON/vocab_panel_score.py" --run-dir "$RUN_RUN_DIR_RESOLVED" --panel-dir "$P" --split "$SPLIT" \
    --out "$OUT/panel_${SPLIT}.parquet" --strata in_context --save-hist "$HIST/baseline_${SPLIT}.npz"
done
stage "DONE"
