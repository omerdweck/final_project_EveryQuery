"""Choose common lab-value codes for the XGBoost ceiling check (where EQ ranks worst).

Tuning panel only: LAB codes with patient prevalence >= 10% in train, evaluable at the chosen horizon. The
EQ AUROC tercile on tuning splits them into ``weak`` (lowest third) and ``rest``; n codes are drawn at
random from each (fixed seed).

    python select_lab_codes.py --out ../results/common_lab/codes.parquet [--horizon 1] [--n 20 10]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

TT = Path(__file__).resolve().parents[2] / "01_rarity_errors" / "results" / "task_table.tuning.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=float, default=1.0)
    ap.add_argument("--n", type=int, nargs=2, default=[20, 10], help="codes from the weak tercile, from the rest")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = pl.read_parquet(TT).filter(pl.col("category") == "LAB", pl.col("horizon_days") == a.horizon,
                                   pl.col("evaluable"), pl.col("pp") >= 0.10).sort("vocab_index")
    cut = t["auroc"].quantile(1 / 3)
    parts = []
    for label, pool, n in (("weak", t.filter(pl.col("auroc") <= cut), a.n[0]),
                           ("rest", t.filter(pl.col("auroc") > cut), a.n[1])):
        parts.append(pool.sample(min(n, pool.height), seed=a.seed).with_columns(pl.lit(label).alias("rarity_bin")))
        print(f"{label}: {pool.height} candidates (tuning AUROC {'<=' if label == 'weak' else '>'} {cut:.3f}), {n} chosen")
    out = pl.concat(parts).select("vocab_index", "code", "code_n_subjects", "pp", "rarity_bin", "family",
                                  pl.col("n_pos").alias("tuning_n_pos"), pl.col("auroc").alias("tuning_eq_auroc"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.sort("tuning_eq_auroc").write_parquet(a.out)
    with pl.Config(tbl_rows=40, fmt_str_lengths=60):
        print(out.sort("tuning_eq_auroc").select("code", "rarity_bin", "pp", "tuning_n_pos", "tuning_eq_auroc"))


if __name__ == "__main__":
    main()
