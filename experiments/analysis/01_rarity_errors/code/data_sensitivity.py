"""Stage 4: which regions still learn from more data, and from what kind of data.

    python data_sensitivity.py [--split tuning|held_out]       # default tuning

Two interventions that already exist, each on a different axis:
  * patient diversity: 07_frac10 / 08_frac25 / 09_frac50 / 00_baseline train on 10/25/50/100% of the
    training patients with the same 5M contexts, so a code's positive *windows* stay ~constant (x0.98-1.0)
    while its distinct positive *patients* shrink.  Per task: OLS slope of the metric on log10(patient
    fraction) over the 4 runs = gain per 10x more patients.
  * repetition (Method A): 02_a_r0.3 / 03_a_r0.2 / 04_a_r0.1 anchor 1,000 'target' codes (100-1,419
    train subjects) and leave 4,403 'control' codes of the same band un-anchored.  The target-minus-control
    difference of ΔAUROC vs Arm 0 removes the run-wide cost (population shift, fewer generic windows) and
    leaves the effect of extra positive windows of the same patients.  06_a_subject_matched is the
    population-only control; 00_baseline_seed2/3 and 00_baseline_lseed2 give the noise.

Writes results/sensitivity_{split}.md and results/sensitivity_{split}_regions.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from rarity_common import (BASE, KEYS, PANEL_FILE, PBIN_LABELS, RES, SAMP, binormal_auprc, boot_ci, evaluable,
                           pbin_order)

FRAC = {"07_frac10": 0.10, "08_frac25": 0.25, "09_frac50": 0.50, "00_baseline": 1.0}
A_RUNS = ["02_a_r0.3", "03_a_r0.2", "04_a_r0.1", "06_a_subject_matched"]
NOISE = ["00_baseline_seed2", "00_baseline_seed3", "00_baseline_lseed2"]


def logit(a: pl.Expr) -> pl.Expr:
    a = a.clip(1e-4, 1 - 1e-4)
    return (a / (1 - a)).log()


def run_metrics(run: str, split: str) -> pl.DataFrame:
    df = pl.read_parquet(SAMP / run / "results" / PANEL_FILE[split]).filter(evaluable() & pl.col("auroc").is_not_nan())
    bn = binormal_auprc(df["auroc"].to_numpy(), df["prevalence"].to_numpy())
    return df.select(*KEYS, "auroc", logit(pl.col("auroc")).alias("logit_auroc"),
                     (pl.col("auprc") / pl.Series(bn)).log().alias("auprc_vs_binormal"),
                     ((pl.col("auprc") - pl.col("prevalence")) / (1 - pl.col("prevalence"))).alias("auprc_norm"))


def frac_slopes(split: str, tasks: pl.DataFrame) -> pl.DataFrame:
    """Per task OLS slope of each metric on log10(patient fraction), tasks evaluable in all 4 runs."""
    j = tasks.select(*KEYS)
    for run in FRAC:
        m = run_metrics(run, split)
        j = j.join(m.rename({c: f"{c}@{run}" for c in m.columns if c not in KEYS}), on=KEYS, how="inner")
    x = np.log10(np.array(list(FRAC.values())))
    xc = x - x.mean()
    out = {}
    for met in ("auroc", "logit_auroc", "auprc_vs_binormal", "auprc_norm"):
        Y = np.column_stack([j[f"{met}@{r}"].to_numpy() for r in FRAC])
        out[f"slope_{met}"] = (Y - Y.mean(1, keepdims=True)) @ xc / (xc @ xc)
        out[f"drop10_{met}"] = Y[:, -1] - Y[:, 0]       # 100% minus 10% of patients
    return j.select(*KEYS).with_columns(**{k: pl.Series(v) for k, v in out.items()})


def a_deltas(split: str, tasks: pl.DataFrame) -> pl.DataFrame:
    base = run_metrics("00_baseline", split).rename({"auroc": "b_auroc", "logit_auroc": "b_logit",
                                                     "auprc_vs_binormal": "b_avb", "auprc_norm": "b_an"})
    groups = pl.read_parquet(SAMP / "02_a_r0.3" / "results" / "anchor_code_groups.parquet").select("code", "group")
    rb = pl.read_parquet(BASE / "results" / "realized_train.per_code.parquet").select("vocab_index", pl.col("pos_windows").alias("pb"))
    rows = []
    tasks = tasks.drop("auroc", "auprc_vs_binormal")  # the run's own values come from run_metrics
    for run in A_RUNS + NOISE:
        m = run_metrics(run, split)
        j = tasks.join(base, on=KEYS).join(m, on=KEYS).join(groups, on="code", how="left").join(rb, on="vocab_index", how="left")
        rp = SAMP / run / "results" / "realized_train.per_code.parquet"
        if rp.exists():
            j = j.join(pl.read_parquet(rp).select("vocab_index", pl.col("pos_windows").alias("pr")), on="vocab_index", how="left")
        else:
            j = j.with_columns(pl.col("pb").alias("pr"))
        rows.append(j.with_columns(pl.lit(run).alias("run"), (pl.col("auroc") - pl.col("b_auroc")).alias("d_auroc"),
                                   (pl.col("logit_auroc") - pl.col("b_logit")).alias("d_logit"),
                                   (pl.col("auprc_vs_binormal") - pl.col("b_avb")).alias("d_avb"),
                                   (pl.col("auprc_norm") - pl.col("b_an")).alias("d_auprc_norm"),
                                   (pl.col("pr") / pl.col("pb")).alias("pos_ratio"),
                                   pl.col("group").fill_null("outside band")))
    return pl.concat(rows, how="diagonal_relaxed")


def region_table(df: pl.DataFrame, by: list[str], cols: list[str]) -> pl.DataFrame:
    rows = []
    for key, g in df.group_by(by):
        key = key if isinstance(key, tuple) else (key,)
        if g.height < 30:
            continue
        r = dict(zip(by, key, strict=True)) | {"tasks": g.height, "codes": g["vocab_index"].n_unique()}
        for c in cols:
            v = g[c].to_numpy()
            r[c] = float(np.nanmean(v))
            r[f"{c}_lo"], r[f"{c}_hi"] = boot_ci(np.nan_to_num(v), g["vocab_index"].to_numpy(), n=300)
        rows.append(r)
    return pl.DataFrame(rows)


def ci(r: dict, c: str, nd: int = 4) -> str:
    return f"{r[c]:+.{nd}f} [{r[c + '_lo']:+.{nd}f}, {r[c + '_hi']:+.{nd}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tuning", choices=["tuning", "held_out"])
    a = ap.parse_args()
    tasks = pl.read_parquet(RES / f"task_table.{a.split}.parquet").filter(pl.col("evaluable")).select(
        *KEYS, "code", "category", "pbin", "code_n_subjects", "family", pl.col("horizon_days").cast(pl.Int64).alias("hz"),
        "auroc", "auprc_vs_binormal")
    tasks = tasks.with_columns(pl.col("code_n_subjects").cut(
        [250, 1000, 2289, 11447, 22894, 50000],
        labels=["1: ≤250", "2: 251-1k", "3: 1k-2.3k (<1%)", "4: 2.3k-11k (1-5%)", "5: 11k-23k (5-10%)",
                "6: 23k-50k", "7: >50k"]).cast(pl.Utf8).alias("nsub_bin"))
    md = [f"# Data sensitivity by region: {a.split} panel", ""]

    # ---- patient diversity
    fs = frac_slopes(a.split, tasks).join(tasks, on=KEYS)
    cols = ["slope_auroc", "slope_auprc_vs_binormal", "drop10_auroc"]
    md += ["## 1. More distinct patients (07–09 vs Arm 0, same 5M contexts)", "",
           "slope = change per 10× more training patients (OLS over 10/25/50/100%); 'Δ 10%→100%' = AUROC at 100% minus at 10%. "
           "Positive windows per code are ~constant across these runs, so this is the value of patient diversity.", ""]
    for by, title in ((["pbin"], "By prevalence bin"), (["nsub_bin"], "By train subjects (finer)"),
                      (["category", "pbin"], "By category and bin"), (["pbin", "hz"], "By bin and horizon")):
        t = region_table(fs, by, cols)
        t = t.sort(pbin_order(), *[c for c in by if c != "pbin"]) if "pbin" in by else t.sort(by)
        md += [f"### {title}", "", "| " + " | ".join(by) + " | tasks | AUROC slope / 10× patients | log(AUPRC/binormal) slope | AUROC Δ 10%→100% |",
               "|" + "---|" * (len(by) + 4)]
        md += ["| " + " | ".join(str(r[b]) for b in by) + f" | {r['tasks']:,} | {ci(r, 'slope_auroc')} | {ci(r, 'slope_auprc_vs_binormal', 3)} | "
               f"{ci(r, 'drop10_auroc')} |" for r in t.iter_rows(named=True)]
        md.append("")
        if by == ["category", "pbin"]:
            t.write_csv(RES / f"sensitivity_{a.split}_regions.csv")

    # ---- repetition (Method A)
    ad = a_deltas(a.split, tasks)
    md += ["## 2. More positive windows of the same patients (Method A: anchored vs un-anchored codes)", "",
           "ΔAUROC vs Arm 0. 'target' = the 1,000 anchored codes, 'control' = the 4,403 codes of the same band "
           "(100–1,421 train subjects) that were not anchored. Target − control isolates the effect of the extra windows.", "",
           "| run | group | tasks | median positive multiplier | ΔAUROC [95% CI] | Δ log(AUPRC/binormal) [95% CI] |", "|---|---|---|---|---|---|"]
    t = region_table(ad, ["run", "group"], ["d_auroc", "d_avb"])
    pr = ad.group_by("run", "group").agg(pl.col("pos_ratio").median())
    t = t.join(pr, on=["run", "group"]).sort("run", "group")
    for r in t.iter_rows(named=True):
        md.append(f"| {r['run']} | {r['group']} | {r['tasks']:,} | {r['pos_ratio']:.2f} | {ci(r, 'd_auroc')} | {ci(r, 'd_avb', 3)} |")
    md += ["", "### Target − control, by horizon and category (band codes only)", "",
           "| run | slice | target ΔAUROC | control ΔAUROC | target − control |", "|---|---|---|---|---|"]
    band = ad.filter(pl.col("group").is_in(["target", "control"]))
    tc_rows = []
    for run in A_RUNS:
        x = band.filter(pl.col("run") == run)
        slices = [("all", x)] + [(f"h={h}", g) for (h,), g in sorted(x.group_by("hz"), key=lambda z: z[0][0])] + \
                 [(f"{c}", g) for (c,), g in sorted(x.group_by("category"), key=lambda z: z[0][0])
                  if g.filter(pl.col("group") == "target")["vocab_index"].n_unique() >= 30]
        for name, g in slices:
            tg, cg = g.filter(pl.col("group") == "target"), g.filter(pl.col("group") == "control")
            if tg.height < 30 or cg.height < 30:
                continue
            # bootstrap over codes within each group for the difference
            rng = np.random.default_rng(0)
            def code_means(df):
                s = df.group_by("vocab_index").agg(pl.col("d_auroc").sum().alias("s"), pl.len().alias("n"))
                return s["s"].to_numpy(), s["n"].to_numpy().astype(float)
            (ts, tn), (cs, cn) = code_means(tg), code_means(cg)
            diffs = []
            for _ in range(500):
                i, k = rng.integers(0, ts.size, ts.size), rng.integers(0, cs.size, cs.size)
                diffs.append(ts[i].sum() / tn[i].sum() - cs[k].sum() / cn[k].sum())
            dt, dc = ts.sum() / tn.sum(), cs.sum() / cn.sum()
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            tc_rows.append({"run": run, "slice": name, "target": dt, "control": dc, "diff": dt - dc, "lo": lo, "hi": hi})
            md.append(f"| {run} | {name} | {dt:+.4f} | {dc:+.4f} | {dt - dc:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    pl.DataFrame(tc_rows).write_csv(RES / f"sensitivity_{a.split}_target_control.csv")

    md += ["", "### ΔAUROC of every run by prevalence bin (incl. noise runs)", "",
           "| run | " + " | ".join(PBIN_LABELS) + " |", "|---|" + "---|" * len(PBIN_LABELS)]
    t = region_table(ad, ["run", "pbin"], ["d_auroc"])
    for run in A_RUNS + NOISE:
        cells = {r["pbin"]: r for r in t.filter(pl.col("run") == run).iter_rows(named=True)}
        md.append(f"| {run} | " + " | ".join(ci(cells[b], "d_auroc") if b in cells else "–" for b in PBIN_LABELS) + " |")
    (RES / f"sensitivity_{a.split}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
