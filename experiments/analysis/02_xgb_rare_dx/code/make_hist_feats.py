"""Features for the history ablation: the last 256 events plus the whole-history counts of ONE event type.

    python make_hist_feats.py --work WORK --group lab

Writes ``WORK/feats_h{group}_{split}.parquet`` (and ``_contexts``) for train / tuning / held_out: every feature
of ``feats_last256`` plus the ``@all`` counts of the chosen event type from the whole-history ``feats``, renamed
``code@hist`` so they sit beside the last-256 counts of the same code. Context ids are shared by the two
inputs (both built from the same contexts file; checked). An information measure, not an input EQ could
take: the added counts are not limited to 256 events.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

GROUPS = {
    "dx": r"^DIAGNOSIS//",
    "lab": r"^LAB//",
    "med": r"^MEDICATION//",
    "proc": r"^(PROCEDURE|HCPCS)//",
    "infusion": r"^(INFUSION_START|INFUSION_END|SUBJECT_WEIGHT_AT_INFUSION|SUBJECT_FLUID_OUTPUT)//",
    # admissions, transfers, ED / ICU stays, DRG, vitals (blood pressure, weight, height, BMI), demographics
    "other": r"^(?:DIAGNOSIS|LAB|MEDICATION|PROCEDURE|HCPCS|INFUSION_START|INFUSION_END|SUBJECT_WEIGHT_AT_INFUSION|SUBJECT_FLUID_OUTPUT)//",
    "every": r".",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--group", choices=sorted(GROUPS), required=True)
    a = ap.parse_args()
    W, g = a.work, a.group
    pat = GROUPS[g]
    for split in ("train", "tuning", "held_out"):
        ctx = pl.read_parquet(W / f"feats_{split}_contexts.parquet")
        assert ctx.equals(pl.read_parquet(W / f"feats_last256_{split}_contexts.parquet")), split
        code = pl.col("feature").str.strip_suffix("@all")
        sel = pl.col("feature").str.ends_with("@all") & ~pl.col("feature").str.starts_with("__")
        hit = code.str.contains(pat)
        sel = sel & (~hit if g == "other" else hit)
        hist = (pl.scan_parquet(W / f"feats_{split}.parquet").filter(sel)
                .select("ctx", (code + "@hist").alias("feature"), "value"))
        out = pl.concat([pl.scan_parquet(W / f"feats_last256_{split}.parquet"), hist], how="vertical").collect()
        out.write_parquet(W / f"feats_h{g}_{split}.parquet")
        ctx.write_parquet(W / f"feats_h{g}_{split}_contexts.parquet")
        n_hist = out.filter(pl.col("feature").str.ends_with("@hist")).height
        print(f"{g} {split}: {out.height:,} entries, {n_hist:,} added @hist")


if __name__ == "__main__":
    main()
