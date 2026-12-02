"""Evaluation cohort of the EveryQuery paper's MIMIC-IV ICU tasks: one prediction time per ICU stay,
24 hours after ICU admission.

    python build_icu24h_contexts.py <tokenized_events_dir> <split> <out.parquet> [all|in_icu]

  all     every ICU stay in the split (matches the paper's reported n=7,385 held-out contexts)
  in_icu  only stays still ongoing at the anchor: no ICU discharge of that stay and no death within
          the first 24h. Without this, a stay that already ended makes "ICU_DISCHARGE within Nd"
          ask about a *later* ICU stay -- rare and easy -- which inflates those tasks' AUROC.
"""

import sys
from datetime import timedelta

import polars as pl


def main(events_dir: str, split: str, out_fp: str, mode: str = "all") -> None:
    if mode not in ("all", "in_icu"):
        sys.exit(f"mode must be 'all' or 'in_icu', got {mode!r}")
    ev = pl.scan_parquet(f"{events_dir}/data/{split}/*.parquet").select("subject_id", "time", "code")
    adm = (
        ev.filter(pl.col("code").str.starts_with("ICU_ADMISSION"))
        .select("subject_id", pl.col("time").alias("icu_admit"))
        .unique()
        .with_columns(prediction_time=pl.col("icu_admit") + timedelta(hours=24))
        .collect()
    )
    disch = ev.filter(pl.col("code").str.starts_with("ICU_DISCHARGE")).select("subject_id", "time").collect()
    death = ev.filter(pl.col("code") == "MEDS_DEATH").select("subject_id", "time").collect()

    # Each stay ends at the first ICU discharge after its admission.
    stay_end = (
        adm.join(disch, on="subject_id")
        .filter(pl.col("time") > pl.col("icu_admit"))
        .group_by("subject_id", "icu_admit")
        .agg(pl.col("time").min().alias("icu_end"))
    )
    first_death = death.group_by("subject_id").agg(pl.col("time").min().alias("death_time"))
    adm = adm.join(stay_end, on=["subject_id", "icu_admit"], how="left").join(first_death, on="subject_id", how="left")
    ended = pl.col("icu_end").is_not_null() & (pl.col("icu_end") <= pl.col("prediction_time"))
    died = pl.col("death_time").is_not_null() & (pl.col("death_time") <= pl.col("prediction_time"))
    adm = adm.with_columns(ended_by_24h=ended, died_by_24h=died)

    print(f"ICU stays in {split}: {adm.height:,}   (paper n=7,385)")
    print(f"  ICU stay ended within the first 24h: {adm['ended_by_24h'].sum():,}")
    print(f"  died within the first 24h:           {adm['died_by_24h'].sum():,}")
    if mode == "in_icu":
        adm = adm.filter(~pl.col("ended_by_24h") & ~pl.col("died_by_24h"))

    ctx = adm.select("subject_id", "prediction_time").unique().sort("subject_id", "prediction_time")
    ctx.write_parquet(out_fp)
    print(f"mode={mode}: {ctx.height:,} contexts, {ctx['subject_id'].n_unique():,} subjects -> {out_fp}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
