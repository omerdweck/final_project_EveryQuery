#!/bin/bash
#SBATCH --job-name=fix_polars
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-06:00:00
#SBATCH --output=/home/omerdw/final_project/slurm/logs/fix_polars_%j.out

# Some cluster nodes (e.g. Xeon E5-2680 v2) lack AVX2, which the default Polars runtime needs.
# polars[rtcompat] adds a runtime that works on any x86-64 CPU, so jobs survive whichever node
# SLURM picks. Installed into both venvs at each venv's own polars version.
set -euo pipefail
source /home/omerdw/final_project/slurm/memwatch.sh && memwatch_start   # real memory use, for --mem (slurm/memwatch.sh)
export PATH="$HOME/.local/bin:$PATH" UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
cd /home/omerdw/final_project
echo "node=$(hostname) avx2=$(grep -m1 -ow avx2 /proc/cpuinfo || echo no)"

for py in envs/meds_etl/bin/python EveryQuery/.venv/bin/python; do
  v=$($py -c 'import importlib.metadata as m; print(m.version("polars"))')
  echo "== $(date) $py polars $v"
  uv pip install --python "$py" --reinstall-package polars-runtime-compat "polars[rtcompat]==$v"
  $py -c 'import polars as pl; print("polars OK:", pl.DataFrame({"a":[1,2,3]}).select(pl.col("a").sum()).item())'
done
echo "== $(date) DONE"
