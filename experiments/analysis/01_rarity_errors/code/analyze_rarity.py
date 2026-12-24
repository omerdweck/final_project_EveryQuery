"""Stages 2-3: is the Arm 0 baseline worse on rarer codes, once the metrics' own dependence on prevalence
and the mix of code categories / horizons are accounted for?  And where (category x prevalence x horizon)?

    python analyze_rarity.py [--split tuning|held_out]     # default tuning (exploration)

Writes results/rarity_{split}.md and results/rarity_{split}_{cells,slopes}.csv.  Selection of regions is
done on the tuning panel; the held-out run of this script is the one-time confirmation.

Metrics (see rarity_common.derived_metrics): AUROC (and its logit for regressions), recall in the top 5%
of scores (share of the cases found; random = 0.05), normalised AUPRC (0 = random), Brier skill score,
calibration in the large.  Regressions are OLS on tasks with a code-clustered sandwich SE; rarity enters
as log10 of the train patient prevalence, so a slope b means "10x rarer code -> metric changes by -b".
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import polars as pl

from rarity_common import (BASE, EXP, PBIN_LABELS, RES, boot_ci, cluster_wls, design, fmt, hanley_mcneil_se,
                           pbin_order)

sys.path.insert(0, str(EXP / "common"))
from summarize_run import _band  # noqa: E402

METRICS = {"auroc": "AUROC", "recall_top5": "recall@5%", "auprc_norm": "AUPRC (norm.)", "auprc_vs_binormal": "log AUPRC/binormal",
           "bss": "Brier skill", "cal_log_ratio": "log(pred/prev)"}
REG_METRICS = {"logit_auroc": "logit AUROC", "recall_top5": "recall@5%", "auprc_norm": "AUPRC (norm.)",
               "auprc_vs_binormal": "log(AUPRC / AUPRC implied by the AUROC)", "bss": "Brier skill",
               "cal_log_ratio": "log(mean prediction / prevalence)"}
MIN_CELL_TASKS = 30


def load(split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    full = pl.read_parquet(RES / f"task_table.{split}.parquet")
    e = full.filter(pl.col("evaluable") & pl.col("auroc").is_not_nan()).with_columns(
        pl.col("horizon_days").cast(pl.Int64).cast(pl.Utf8).str.zfill(3).alias("hz"))
    return full, e


def coverage(full: pl.DataFrame) -> list[str]:
    """Share of the vocabulary that can be evaluated at all, per prevalence bin (survivorship)."""
    by_code = full.group_by("vocab_index").agg(pl.col("pbin").first(), pl.col("evaluable").any().alias("any_ev"),
                                               pl.col("evaluable").sum().alias("n_ev"))
    t = by_code.group_by("pbin").agg(pl.len().alias("codes"), pl.col("any_ev").sum().alias("ev"),
                                     (pl.col("n_ev") == 5).sum().alias("all5")).sort(pbin_order())
    md = ["| prevalence bin | codes | evaluable at ≥1 horizon | at all 5 horizons |", "|---|---|---|---|"]
    for r in t.iter_rows(named=True):
        md.append(f"| {r['pbin']} | {r['codes']:,} | {r['ev']:,} ({r['ev'] / r['codes']:.1%}) | {r['all5']:,} ({r['all5'] / r['codes']:.1%}) |")
    return md


def summarise(e: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    rows = []
    for key, g in e.group_by(by, maintain_order=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key, strict=True)) | {"tasks": g.height, "codes": g["vocab_index"].n_unique()}
        for m in METRICS:
            v = g[m].to_numpy()
            v = v[np.isfinite(v)]
            r[m] = float(v.mean()) if m in ("auroc", "recall_top5") else float(np.median(v)) if v.size else np.nan
        lo, hi = boot_ci(g["auroc"].to_numpy(), g["vocab_index"].to_numpy(), n=300)
        r["auroc_lo"], r["auroc_hi"] = lo, hi
        r["med_npos"] = float(g["n_pos"].median())
        r["med_train_pos"] = float(g["train_pos"].median())
        r["seed_sd"] = float(g["seed_sd"].median())
        rows.append(r)
    df = pl.DataFrame(rows)
    return df.sort([pbin_order() if c == "pbin" else pl.col(c) for c in by])


def table(df: pl.DataFrame, by: list[str]) -> list[str]:
    hdr = by + ["tasks", "codes", "AUROC [95% CI]", "recall@5%", "AUPRC norm (med)", "log AUPRC/binormal (med)", "Brier skill (med)",
                "log(pred/prev) (med)", "panel n_pos (med)", "train pos. windows (med)", "seed SD (med)"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in df.iter_rows(named=True):
        md.append("| " + " | ".join([str(r[b]) for b in by] + [
            f"{r['tasks']:,}", f"{r['codes']:,}", f"{r['auroc']:.4f} [{r['auroc_lo']:.4f}, {r['auroc_hi']:.4f}]",
            fmt(r["recall_top5"], 3), fmt(r["auprc_norm"], 3), fmt(r["auprc_vs_binormal"], 3, True), fmt(r["bss"], 3), fmt(r["cal_log_ratio"], 3, True),
            f"{r['med_npos']:,.0f}", f"{r['med_train_pos']:,.0f}", fmt(r["seed_sd"], 4)]) + " |")
    return md


def design_effect(e: pl.DataFrame) -> pl.DataFrame:
    """How much larger the real tuning-vs-held-out AUROC differences are than Hanley-McNeil predicts:
    the panel has ~110 contexts per subject, so rows are not independent."""
    x = e.filter(pl.col("auroc_other_split").is_not_nan() & (pl.col("n_pos_other_split") >= 10))
    se_o = hanley_mcneil_se(x["auroc_other_split"].to_numpy(), x["n_pos_other_split"].to_numpy(),
                            (x["n"] - x["n_pos_other_split"]).to_numpy())
    x = x.with_columns(pl.Series("v_pred", x["se_hm"].to_numpy() ** 2 + se_o**2),
                       ((pl.col("auroc") - pl.col("auroc_other_split")) ** 2).alias("v_obs"))
    return x.group_by("pbin").agg(pl.len().alias("tasks"), (pl.col("v_obs").mean() / pl.col("v_pred").mean()).alias("deff"),
                                  pl.col("se_hm").median().alias("se_hm_med"),
                                  (pl.col("auroc") - pl.col("auroc_other_split")).abs().median().alias("abs_split_diff_med"),
                                  pl.col("seed_sd").median().alias("seed_sd_med")).sort(pbin_order())


def slope_models(e: pl.DataFrame) -> tuple[list[dict], dict]:
    """(1) global: metric ~ log10 pp + category + horizon; (2) per category: metric ~ log10 pp + horizon;
    (3) bins instead of the slope (adjusted bin effects vs >=10%); (4) within family x horizon."""
    rows, binfx = [], {}
    for m in REG_METRICS:
        X, names = design(e, ["log10_pp"], ["category", "hz"])
        r = cluster_wls(e[m].to_numpy(), X, np.ones(e.height), e["vocab_index"].to_numpy(), names)
        rows.append({"metric": m, "scope": "all (category + horizon FE)", "slope": r["log10_pp"][0], "se": r["log10_pp"][1],
                     "tasks": r["_n"][0], "codes": r["_n"][1]})
        for cat, g in sorted(e.group_by("category"), key=lambda z: z[0][0]):
            if g["vocab_index"].n_unique() < 50:
                continue
            X, names = design(g, ["log10_pp"], ["hz"])
            r = cluster_wls(g[m].to_numpy(), X, np.ones(g.height), g["vocab_index"].to_numpy(), names)
            rows.append({"metric": m, "scope": f"category = {cat[0]}", "slope": r["log10_pp"][0], "se": r["log10_pp"][1],
                         "tasks": r["_n"][0], "codes": r["_n"][1]})
        # within family x horizon (same lab / ICD-3 group / infusion, different value bin or sub-code)
        w = e.filter(pl.col("family_size") >= 2).with_columns(pl.concat_str("family", "hz").alias("fh"))
        w = w.with_columns((pl.col(m) - pl.col(m).mean().over("fh")).alias("y_w"),
                           (pl.col("log10_pp") - pl.col("log10_pp").mean().over("fh")).alias("x_w"))
        w = w.filter(pl.col("x_w").abs() > 0)
        for scope, g in [("within family (all)", w)] + [(f"within family, {c[0]}", g) for c, g in sorted(w.group_by("category"), key=lambda z: z[0][0])
                                                         if g["family"].n_unique() >= 20]:
            r = cluster_wls(g["y_w"].to_numpy(), g["x_w"].to_numpy()[:, None], np.ones(g.height), g["family"].to_numpy(),
                            ["log10_pp"])
            rows.append({"metric": m, "scope": scope, "slope": r["log10_pp"][0], "se": r["log10_pp"][1],
                         "tasks": r["_n"][0], "codes": int(g["vocab_index"].n_unique()), "families": r["_n"][1]})
        # adjusted bin effects
        eb = e.with_columns(pl.col("pbin").replace({">=10%": "0_>=10%"}).alias("pbin_ref"))
        X, names = design(eb, [], ["pbin_ref", "category", "hz"])
        r = cluster_wls(eb[m].to_numpy(), X, np.ones(eb.height), eb["vocab_index"].to_numpy(), names)
        binfx[m] = {b: r.get(f"pbin_ref={b}", (0.0, 0.0)) for b in PBIN_LABELS[:-1]}
    return rows, binfx


def weak_cells(e: pl.DataFrame, metric: str = "logit_auroc") -> pl.DataFrame:
    """Cells of category x prevalence bin x horizon whose mean residual from 'metric ~ category + horizon'
    (rarity left out on purpose, so a rarity penalty shows up in the cells) is below zero."""
    X, names = design(e, [], ["category", "hz"])
    y = e[metric].to_numpy()
    ok = np.isfinite(y)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    e = e.with_columns(pl.Series("resid", y - X @ beta))
    rows = []
    for (cat, pb, hz), g in e.group_by("category", "pbin", "hz"):
        if g.height < MIN_CELL_TASKS:
            continue
        d = g["resid"].to_numpy()
        lo, hi = boot_ci(d, g["vocab_index"].to_numpy(), n=300)
        worst = g.sort("auroc").head(5)
        rows.append({"category": cat, "pbin": pb, "horizon": int(hz), "tasks": g.height, "resid": float(d.mean()),
                     "lo": lo, "hi": hi, "auroc": float(g["auroc"].mean()), "recall_top5": float(g["recall_top5"].mean()),
                     "auroc_gap": float(g["auroc"].mean() - e.filter(pl.col("category") == cat, pl.col("hz") == hz)["auroc"].mean()),
                     "worst": "; ".join(f"{c} ({a:.2f}, n+={n:.0f})" for c, a, n in
                                        zip(worst["code"], worst["auroc"], worst["n_pos"], strict=True))})
    return pl.DataFrame(rows).sort("resid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tuning", choices=["tuning", "held_out"])
    a = ap.parse_args()
    full, e = load(a.split)
    md = [f"# Rarity analysis of the Arm 0 baseline: {a.split} panel", "",
          f"Evaluable tasks (≥10 positives and negatives): {e.height:,}, codes: {e['vocab_index'].n_unique():,}. "
          "Prevalence bin = train patient prevalence (code_n_subjects / 228,945).", "",
          "## 1. Coverage: how much of each bin can be evaluated at all", ""] + coverage(full)

    if a.split == "held_out":  # sanity: reproduce the band table of 00_baseline/results/summary.md
        s = json.loads((BASE / "results" / "summary.json").read_text())["panel"]["by_band"]
        mine = e.with_columns(pl.col("code_n_subjects").map_elements(_band, return_dtype=pl.Utf8).alias("band")) \
            .group_by("band").agg(pl.len().alias("tasks"), pl.col("auroc").mean())
        mine = {r["band"]: r for r in mine.iter_rows(named=True)}
        diffs = [abs(mine[r["band"]]["auroc"] - r["auroc"]) for r in s]
        ok = all(d < 1e-4 for d in diffs) and all(mine[r["band"]]["tasks"] == r["tasks"] for r in s)
        md += ["", f"Sanity check vs `00_baseline/results/summary.md` band table: {'reproduced' if ok else 'MISMATCH'} "
               f"(max |ΔAUROC| {max(diffs):.1e})."]
        if not ok:
            raise SystemExit("band table not reproduced")

    md += ["", "## 2. Raw picture by prevalence bin", ""] + table(summarise(e, ["pbin"]), ["pbin"])
    md += ["", "### By bin and horizon", ""] + table(summarise(e, ["pbin", "hz"]), ["pbin", "hz"])
    md += ["", "### By category and bin", ""] + table(summarise(e, ["category", "pbin"]), ["category", "pbin"])
    dx = e.filter(pl.col("icd_chapter").is_not_null())
    md += ["", "### Diagnoses by ICD chapter and bin", ""] + table(summarise(dx, ["icd_chapter", "pbin"]), ["icd_chapter", "pbin"])

    de = design_effect(e)
    md += ["", "## 3. Noise per task", "",
           "Design effect = observed variance of (tuning − held-out) AUROC / variance predicted by Hanley–McNeil. "
           "Seed SD = SD of AUROC over 3 training seeds (same labels).", "",
           "| bin | tasks | design effect | Hanley–McNeil SE (med) | |tuning − held-out| (med) | seed SD (med) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['pbin']} | {r['tasks']:,} | {r['deff']:.2f} | {r['se_hm_med']:.4f} | {r['abs_split_diff_med']:.4f} | {r['seed_sd_med']:.4f} |"
           for r in de.iter_rows(named=True)]

    slopes, binfx = slope_models(e)
    pl.DataFrame(slopes).write_csv(RES / f"rarity_{a.split}_slopes.csv")
    md += ["", "## 4. Does rarity itself hurt? (controlled)", "",
           "Slope of the metric per +1 in log10(train patient prevalence), code-clustered 95% CI. "
           "**Positive slope = rarer codes are worse.** 'within family' compares codes of the same lab / infusion "
           "(different value bins) or the same ICD-3 group, at the same horizon.", ""]
    for m, lab in REG_METRICS.items():
        md += [f"### {lab}", "", "| scope | slope [95% CI] | tasks | codes |", "|---|---|---|---|"]
        for r in (x for x in slopes if x["metric"] == m):
            md.append(f"| {r['scope']} | {r['slope']:+.4f} [{r['slope'] - 1.96 * r['se']:+.4f}, {r['slope'] + 1.96 * r['se']:+.4f}] | "
                      f"{r['tasks']:,} | {r['codes']:,}{' (' + format(r['families'], ',') + ' families)' if r.get('families') else ''} |")
        md.append("")
    md += ["### Adjusted bin effects (vs ≥10%, category + horizon FE)", "",
           "| metric | " + " | ".join(PBIN_LABELS[:-1]) + " |", "|---|" + "---|" * (len(PBIN_LABELS) - 1)]
    for m, lab in REG_METRICS.items():
        md.append(f"| {lab} | " + " | ".join(f"{binfx[m][b][0]:+.4f} ± {1.96 * binfx[m][b][1]:.4f}" for b in PBIN_LABELS[:-1]) + " |")

    wc = weak_cells(e)
    wc.write_csv(RES / f"rarity_{a.split}_cells.csv")
    sig = wc.filter(pl.col("hi") < 0)
    md += ["", "## 5. Weak regions: category × bin × horizon", "",
           f"Mean residual of logit AUROC from 'category + horizon' (rarity left out). Cells with ≥{MIN_CELL_TASKS} tasks; "
           f"{sig.height} of {wc.height} cells have a 95% CI entirely below 0. The 25 lowest:", "",
           "| category | bin | horizon | tasks | residual [95% CI] | AUROC | AUROC − category×horizon mean | recall@5% | lowest-AUROC codes |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in wc.head(25).iter_rows(named=True):
        md.append(f"| {r['category']} | {r['pbin']} | {r['horizon']} | {r['tasks']:,} | {r['resid']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                  f"{r['auroc']:.4f} | {r['auroc_gap']:+.4f} | {r['recall_top5']:.3f} | {r['worst']} |")
    (RES / f"rarity_{a.split}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
