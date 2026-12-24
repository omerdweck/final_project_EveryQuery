"""Choose the diagnoses for the EQ-vs-XGBoost comparison on the vocab panel.

Selection uses the *tuning* panel only (the held-out panel is for the comparison itself): DIAGNOSIS codes
evaluable at the chosen horizon, drawn at random (fixed seed) within patient-prevalence bins of the
train split (rarity analysis 01: <1%, 1-5%, >=5%).

    python select_codes.py --out ../results/codes.parquet [--horizon 30] [--n 20 15 5] [--seed 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

TT = Path(__file__).resolve().parents[2] / "01_rarity_errors" / "results" / "task_table.tuning.parquet"
BINS = (("<1%", None, 0.01), ("1-5%", 0.01, 0.05), (">=5%", 0.05, None))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--n", type=int, nargs=3, default=[20, 15, 5], help="codes per bin: <1%%, 1-5%%, >=5%%")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = pl.read_parquet(TT).filter(pl.col("category") == "DIAGNOSIS", pl.col("horizon_days") == a.horizon,
                                   pl.col("evaluable"))
    parts = []
    for (label, lo, hi), n in zip(BINS, a.n, strict=True):
        m = pl.lit(True)
        if lo is not None:
            m = m & (pl.col("pp") >= lo)
        if hi is not None:
            m = m & (pl.col("pp") < hi)
        pool = t.filter(m).sort("vocab_index")
        parts.append(pool.sample(min(n, pool.height), seed=a.seed).with_columns(pl.lit(label).alias("rarity_bin")))
        print(f"{label}: {pool.height} candidates, {min(n, pool.height)} chosen")
    out = pl.concat(parts).select("vocab_index", "code", "code_n_subjects", "pp", "rarity_bin", "icd_chapter",
                                  pl.col("n_pos").alias("tuning_n_pos"), pl.col("auroc").alias("tuning_eq_auroc"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.sort("pp").write_parquet(a.out)
    with pl.Config(tbl_rows=60, fmt_str_lengths=40):
        print(out.sort("pp"))


if __name__ == "__main__":
    main()
