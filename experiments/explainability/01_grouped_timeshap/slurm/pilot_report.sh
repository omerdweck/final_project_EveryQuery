#!/bin/bash
# Stability of every pilot setting across its three coalition seeds -> results/pilot_stability.csv
set -euo pipefail
EQ_PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
HERE=/home/omerdw/final_project/experiments/explainability/01_grouped_timeshap
P=$HERE/results/attr/pilot
mkdir -p $HERE/results/pilot
for D in $P/*_s0; do
  S=$(basename "$D" _s0)
  [ -s "$P/${S}_s1/config.json" ] && [ -s "$P/${S}_s2/config.json" ] || { echo "skip $S (seeds missing)"; continue; }
  $EQ_PY $HERE/code/validate.py stability --runs "$P/${S}_s0" "$P/${S}_s1" "$P/${S}_s2" \
    --out "$HERE/results/pilot/$S.csv" > /dev/null
done
$EQ_PY - "$HERE/results/pilot" <<'PY'
import sys, polars as pl
from pathlib import Path
d = Path(sys.argv[1])
rows = [pl.read_csv(f).with_columns(pl.lit(f.stem).alias("setting")) for f in sorted(d.glob("c*.csv"))]
df = pl.concat(rows, how="diagonal").select("setting", "level", "spearman", "spearman_p10", "top5_overlap",
                                            "n_players", "evals_per_context", "seconds_per_context")
df.write_csv(d.parent / "pilot_stability.csv")
with pl.Config(tbl_rows=200, tbl_width_chars=200):
    print(df.sort("setting", "level"))
PY
