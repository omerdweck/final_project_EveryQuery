#!/bin/bash
#SBATCH --job-name=eq02_process
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/02_process_%j.out
#SBATCH --mail-user=omerdw@post.bgu.ac.il
#SBATCH --mail-type=FAIL

# Steps 2+3: MEDS cohort -> tokenized events + tensorized cohort (decile-binned values,
# codes seen in >= 1000 subjects), then the //-prefix ontology (decay 0.5, as in the paper).
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
umask 077
source /home/omerdw/final_project/slurm/pipeline/common.sh

stage "EQ_process_data"
EQ_process_data \
  input_dir="$DATA_DIR" \
  intermediate_dir="$TOKENIZED_EVENTS_DIR" \
  output_dir="$TENSORIZED_COHORT_DIR"

stage "EQ_build_ontology"
EQ_build_ontology \
  tensorized_cohort_dir="$TENSORIZED_COHORT_DIR" \
  out_dir="$ONTOLOGY_DIR" \
  decay=0.5 \
  subtree_suffix=ANY

stage "checks (paper Table 2: MIMIC vocab 11,476)"
$EQ_PY - "$TENSORIZED_COHORT_DIR" "$ONTOLOGY_DIR" /home/omerdw/final_project/eval/mimic_table7_tasks.yaml <<'EOF'
import sys, polars as pl, yaml
cohort, onto, tasks = sys.argv[1:]
codes = pl.read_parquet(f"{cohort}/metadata/codes.parquet")
V = codes.height
print(f"vocab (leaf codes): {V:,}   paper: 11,476   ratio {V/11476:.2f}")
nodes = set(pl.read_parquet(f"{onto}/ontology_vocab.parquet")["node_name"].to_list())
print(f"ontology nodes (leaves + ancestors): {len(nodes):,}")
used = sorted({e[k] for seq in yaml.safe_load(open(tasks)).values() for e in seq
               for k in ("query", "bound_event") if e[k]})
missing = [c for c in used if c not in nodes]
print(f"Table 7 codes found in ontology: {len(used) - len(missing)}/{len(used)}")
for c in missing:
    near = sorted(n for n in nodes if n.startswith(c.split("//value_")[0]))[:8]
    print(f"  MISSING {c!r}\n     nearby: {near}")
if not 0.5 < V / 11476 < 2:
    sys.exit("vocab size is far from the paper's -- preprocessing differs, stopping before label generation")
EOF
stage "DONE"
