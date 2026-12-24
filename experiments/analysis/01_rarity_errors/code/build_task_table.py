"""Stage 1: one row per (code, horizon) task of the Arm 0 baseline, with every rarity axis and the
prevalence-normalised metrics.

    python build_task_table.py            # writes results/task_table.{tuning,held_out}.parquet

Columns, besides the panel metrics (auroc, auprc, prec_top1/5, brier, mean_pred, n, n_pos, prevalence):
  rarity     pp (train patient prevalence = code_n_subjects / 228,945), pbin (<1% / 1-5% / 5-10% / >=10%),
             train_pos (positive training windows, all window types) and train_pos_{le7d,7_90d,gt90d,end},
             prevalence (task prevalence at that horizon on the panel)
  taxonomy   category, family (lab / infusion with its value bins, ICD-3 group...), value_binned, icd_chapter
  noise      se_hm (Hanley-McNeil SE of the AUROC, independent rows), auroc_other_split (same task on the
             other panel, for the design effect), auroc_seed2 / auroc_seed3 / seed_sd (training noise)
  derived    auprc_norm, auprc_lift, recall_top1/5, bss, cal_log_ratio, logit_auroc (rarity_common.derived_metrics);
             auprc_binormal (the AUPRC the AUROC implies at this prevalence) and auprc_vs_binormal = log(AUPRC / it)
  evaluable  >= 10 positives and >= 10 negatives (non-evaluable rows are kept for the coverage table)
"""

from __future__ import annotations

import numpy as np
import polars as pl

from rarity_common import (BASE, KEYS, N_TRAIN_SUBJECTS, PANEL_FILE, RES, SAMP, binormal_auprc, category, derived_metrics,
                           evaluable, family, hanley_mcneil_se, icd_chapter, pbin_expr)

SEEDS = {"seed2": SAMP / "00_baseline_seed2", "seed3": SAMP / "00_baseline_seed3"}


def build(split: str) -> pl.DataFrame:
    other = "tuning" if split == "held_out" else "held_out"
    df = pl.read_parquet(BASE / "results" / PANEL_FILE[split]).filter(pl.col("code").is_not_null())
    real = pl.read_parquet(BASE / "results" / "realized_train.per_code.parquet").select(
        "vocab_index", pl.col("pos_windows").alias("train_pos"),
        pl.col("pos_finite_le7d").alias("train_pos_le7d"), pl.col("pos_finite_7_90d").alias("train_pos_7_90d"),
        pl.col("pos_finite_gt90d").alias("train_pos_gt90d"), pl.col("pos_event_end").alias("train_pos_end"))
    oth = pl.read_parquet(BASE / "results" / PANEL_FILE[other]).select(*KEYS, pl.col("auroc").alias("auroc_other_split"),
                                                                       pl.col("n_pos").alias("n_pos_other_split"))
    df = df.join(real, on="vocab_index", how="left").join(oth, on=KEYS, how="left")
    for name, run in SEEDS.items():
        s = pl.read_parquet(run / "results" / PANEL_FILE[split]).select(*KEYS, pl.col("auroc").alias(f"auroc_{name}"))
        df = df.join(s, on=KEYS, how="left")
    codes = df["code"].unique().to_list()
    tax = pl.DataFrame({"code": codes, "category": [category(c) for c in codes], "family": [family(c) for c in codes],
                        "icd_chapter": [icd_chapter(c) for c in codes]})
    df = df.join(tax, on="code", how="left")
    df = df.with_columns(
        (pl.col("code_n_subjects") / N_TRAIN_SUBJECTS).alias("pp"),
        pl.col("code").str.contains("//value_", literal=True).alias("value_binned"),
        evaluable().alias("evaluable"),
    ).with_columns(pbin_expr("pp").alias("pbin"), pl.col("pp").log10().alias("log10_pp"),
                   pl.col("train_pos").cast(pl.Float64).log10().alias("log10_train_pos"),
                   pl.col("prevalence").log10().alias("log10_prev"))
    df = df.with_columns(derived_metrics())
    se = hanley_mcneil_se(df["auroc"].to_numpy(), df["n_pos"].to_numpy(), (df["n"] - df["n_pos"]).to_numpy())
    seeds = np.column_stack([df[c].to_numpy() for c in ("auroc", "auroc_seed2", "auroc_seed3")])
    bn = binormal_auprc(df["auroc"].fill_nan(0.5).to_numpy(), df["prevalence"].to_numpy())
    df = df.with_columns(pl.Series("se_hm", se), pl.Series("seed_sd", np.std(seeds, axis=1, ddof=1)),
                         pl.Series("auprc_binormal", bn)).with_columns(
        (pl.col("auprc") / pl.col("auprc_binormal")).log().alias("auprc_vs_binormal"))
    # family size among evaluable codes, so within-family analyses can require >= 2 members
    fam = df.filter(pl.col("evaluable")).group_by("family").agg(pl.col("vocab_index").n_unique().alias("family_size"))
    return df.join(fam, on="family", how="left").with_columns(pl.col("family_size").fill_null(0))


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    for split in ("tuning", "held_out"):
        df = build(split)
        fp = RES / f"task_table.{split}.parquet"
        df.write_parquet(fp)
        e = df.filter(pl.col("evaluable"))
        print(f"{split}: {df.height:,} tasks, {e.height:,} evaluable, {e['vocab_index'].n_unique():,} codes -> {fp}")
        print(e.group_by("pbin").agg(pl.len(), pl.col("vocab_index").n_unique().alias("codes")).sort("pbin"))


if __name__ == "__main__":
    main()
