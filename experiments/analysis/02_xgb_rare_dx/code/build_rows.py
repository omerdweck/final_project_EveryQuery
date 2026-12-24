"""Rows (contexts + labels) of the EQ-vs-XGBoost comparison on the vocab panel.

train / tuning: rows of a vocab panel of that split whose window 0 has the chosen horizon, labels read from
the packed ``.labels.npy`` sidecars (bit ``vocab_index`` of window 0, little bit order: what the multitask
dataset feeds EQ); held_out too when ``--panel-dir`` is given instead of ``--eq-dump``.  held_out with ``--eq-dump``: rows of the EQ dump (``vocab_panel_score.py --dump-*``), so XGBoost is scored on
exactly the rows and labels EQ was scored on.  Each split is subsampled to ``--n`` rows (fixed seed).

    python build_rows.py --split train --panel-dir $V/eval_vocab_panel_train --codes codes.parquet \
        --horizon 30 --n 150000 --out-dir WORK
    python build_rows.py --split held_out --eq-dump eq_rows.parquet --codes codes.parquet --n 150000 --out-dir WORK

Writes ``WORK/rows_{split}.parquet`` (row_id, subject_id, prediction_time, y_<vocab_index>...) and
``WORK/contexts_{split}.parquet`` (the distinct subject_id, prediction_time, for build_features.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def panel_rows(panel_split_dir: Path, horizon: float, codes: list[int]) -> pl.DataFrame:
    parts = []
    for fp in sorted(panel_split_dir.glob("*.parquet"), key=lambda p: int(p.stem)):
        m = pl.read_parquet(fp, columns=["subject_id", "prediction_time", "durations"]).with_row_index("_source_row")
        m = m.filter(pl.col("durations").list.first() == horizon)
        if not m.height:
            continue
        lab = np.load(fp.with_name(fp.stem + ".labels.npy"), mmap_mode="r")
        idx = m["_source_row"].to_numpy().astype(np.int64)
        bits = np.unpackbits(np.asarray(lab[idx, 0, :]), axis=1, bitorder="little")
        parts.append(m.select("subject_id", "prediction_time", "_source_row")
                     .with_columns(pl.lit(f"{panel_split_dir.name}/{fp.stem}").alias("_source_shard"),
                                   **{f"y_{v}": pl.Series(bits[:, v].astype(bool)) for v in codes}))
    return pl.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "tuning", "held_out"])
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, help="panel root (train / tuning)")
    ap.add_argument("--eq-dump", type=Path, help="EQ row dump (held_out)")
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    codes = sorted(pl.read_parquet(a.codes)["vocab_index"].to_list())
    if a.split == "held_out" and a.eq_dump:
        rows = pl.read_parquet(a.eq_dump).select("subject_id", "prediction_time", "_source_shard", "_source_row",
                                                  *[f"y_{v}" for v in codes])
    else:
        rows = panel_rows(a.panel_dir / a.split, a.horizon, codes)
    n_all = rows.height
    if a.n and a.n < n_all:
        rows = rows.sample(a.n, seed=a.seed)
    rows = rows.sort("_source_shard", "_source_row").with_row_index("row_id")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(a.out_dir / f"rows_{a.split}.parquet")
    rows.select("subject_id", "prediction_time").unique().write_parquet(a.out_dir / f"contexts_{a.split}.parquet")
    pos = rows.select(pl.col(f"y_{v}").sum() for v in codes).row(0)
    print(f"{a.split}: {rows.height:,} of {n_all:,} rows at {a.horizon:g} d, {rows['subject_id'].n_unique():,} subjects; "
          f"positives per code: min {min(pos)}, median {int(np.median(pos))}, max {max(pos)}")


if __name__ == "__main__":
    main()
