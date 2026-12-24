#!/bin/bash
#SBATCH --job-name=eq01_etl
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/01_etl_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL

# Step 1: raw MIMIC-IV v2.2 (data/mimiciv/2.2) -> MEDS cohort ($DATA_DIR).
# The raw folder is never written to: the ETL reads a sibling input dir that symlinks hosp/ and
# icu/ and holds the 9 public mimic-code concept maps the ETL joins against.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
source /home/omerdw/final_project/slurm/pipeline/common.sh
# The ETL runner spawns `MEDS_transform-stage` by name. env.sh put EveryQuery's venv first on PATH,
# and its older MEDS-transforms has no extraction stages -- so the ETL venv must come first here.
export PATH="$ETL_BIN:$PATH"
[ "$(command -v MEDS_transform-stage)" = "$ETL_BIN/MEDS_transform-stage" ] || die "wrong MEDS_transform-stage on PATH"

RAW=$RAW_MIMIC_DIR
IN=${RAW_MIMIC_DIR}_etl_input
[ -d "$RAW/hosp" ] && [ -d "$RAW/icu" ] || die "no raw MIMIC at $RAW"
mkdir -p "$IN"
ln -sfn "$RAW/hosp" "$IN/hosp"
ln -sfn "$RAW/icu" "$IN/icu"

stage "download concept maps (public mimic-code CSVs, checksum-pinned)"
$ETL_BIN/meds-extract-download spec=MIMIC-IV output_dir="$IN" key=common

stage "MEDS extraction"
$ETL_BIN/meds-extract-run spec=MIMIC-IV output_dir="$DATA_DIR" do_download=false input_dir="$IN"

stage "checks"
for s in train tuning held_out; do
  n=$(ls "$DATA_DIR/data/$s"/*.parquet 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || die "no shards in $DATA_DIR/data/$s"
  echo "split $s: $n shards"
done
[ -s "$DATA_DIR/metadata/codes.parquet" ] || die "missing metadata/codes.parquet"
$EQ_PY - "$DATA_DIR" <<'EOF'
import sys, polars as pl
root = sys.argv[1]
for s in ["train", "tuning", "held_out"]:
    n = pl.scan_parquet(f"{root}/data/{s}/*.parquet").select(pl.col("subject_id").n_unique()).collect().item()
    print(f"subjects {s}: {n:,}")
EOF
stage "DONE"
