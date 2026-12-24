"""Compare Method A runs (and the Arm 0 / data-amount runs) against Arm 0: the numbers for choosing A*.

    python analyze_method_a.py [--out ../comparison/method_a_analysis]   # writes .md and .csv

For every run under experiments/sampling that has results:
  * tuning panel (selection, natural tuning split) and held-out panel: mean ΔAUROC vs 00_baseline on the
    weak tasks (prevalence < 1% at that horizon) and the strong tasks (>= 1%), with a code-clustered
    bootstrap 95% CI; Δprec@5%; ΔBrier.  Tasks: (code, horizon) with >= 10 positives and negatives in
    both runs.  Selection score = weak ΔAUROC on tuning if strong ΔAUROC on tuning >= -0.005, else None.
  * Table 7 (held-out, 38 ICU tasks): mean AUROC, Δ vs Arm 0 on the 29 XGBoost-weak / 9 strong tasks,
    and the mean gap to XGBoost (full history and last 256 events).
  * dose-response on the rare band (100 <= train subjects, prevalence < 1%): OLS of held-out ΔAUROC on
    log(realised positive windows / Arm 0's); intercept = cost at equal positives, slope = gain per e-fold.
The Arm 0 seed runs give the noise reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

EXP = Path(__file__).resolve().parents[1]
SAMP = EXP / "sampling"
BASE = SAMP / "00_baseline"
XGB = EXP / "baselines" / "xgboost" / "results"
REF7 = EXP.parent / "eval" / "v3.1" / "mimic_table7_paper_reference.csv"
KEYS = ["vocab_index", "horizon_days"]


def boot_ci(d: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean of d, resampling codes (clusters)."""
    if d.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=u.size)
    c = np.bincount(inv, minlength=u.size).astype(float)
    idx = rng.integers(0, u.size, (n, u.size))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def panel_delta(run: Path, base: Path, fname: str) -> dict | None:
    a, b = run / "results" / fname, base / "results" / fname
    if not (a.exists() and b.exists()) or run == base:
        return None
    ev = (pl.col("n_pos") >= 10) & ((pl.col("n") - pl.col("n_pos")) >= 10)
    x = pl.read_parquet(a).filter(ev)
    y = pl.read_parquet(b).filter(ev).select(*KEYS, pl.col("auroc").alias("b_auroc"), pl.col("prec_top5").alias("b_p5"),
                                             pl.col("brier").alias("b_brier"))
    j = x.join(y, on=KEYS, how="inner").filter(pl.col("auroc").is_not_nan() & pl.col("b_auroc").is_not_nan())
    j = j.with_columns((pl.col("auroc") - pl.col("b_auroc")).alias("d"), (pl.col("prevalence") < 0.01).alias("weak"))
    out = {"n_tasks": j.height}
    for name, sub in (("weak", j.filter(pl.col("weak"))), ("strong", j.filter(~pl.col("weak"))), ("all", j)):
        d = sub["d"].to_numpy()
        lo, hi = boot_ci(d, sub["vocab_index"].to_numpy())
        out[name] = {"n": sub.height, "d_auroc": float(d.mean()) if d.size else float("nan"), "ci": [lo, hi],
                     "d_prec5": float((sub["prec_top5"] - sub["b_p5"]).mean()) if sub.height else float("nan"),
                     "d_brier": float((sub["brier"] - sub["b_brier"]).mean()) if sub.height else float("nan")}
    return out


def table7(run: Path) -> dict | None:
    fp = run / "results" / "table7_tasks.csv"
    if not fp.exists():
        return None
    t = pl.read_csv(fp)
    ref = pl.read_csv(REF7).select("task", "target_code", pl.col("horizon_days").cast(pl.Float64))
    x = pl.read_csv(XGB / "eq_vs_xgb.csv").select(
        "target_code", pl.col("horizon_days").fill_null(-1.0).cast(pl.Float64), "weak_event", "xgb_auroc", "eq_auroc")
    x256 = pl.read_csv(XGB / "eq_vs_xgb_last256.csv").select(
        "target_code", pl.col("horizon_days").fill_null(-1.0).cast(pl.Float64), pl.col("xgb_auroc").alias("xgb256"))
    j = (t.join(ref, on="task", how="left").with_columns(pl.col("horizon_days").fill_null(-1.0))
         .join(x, on=["target_code", "horizon_days"], how="left").join(x256, on=["target_code", "horizon_days"], how="left"))
    if j["weak_event"].null_count():
        # fall back on matching Arm 0's AUROC (identical numbers) when the code mapping differs
        j = t.with_columns(pl.col("base_auroc").round(6).alias("k")).join(
            pl.read_csv(XGB / "eq_vs_xgb.csv").with_columns(pl.col("eq_auroc").round(6).alias("k"))
            .select("k", "weak_event", "xgb_auroc", "target_code", pl.col("horizon_days").fill_null(-1.0)), on="k", how="left"
        ).join(x256, on=["target_code", "horizon_days"], how="left")
    d = j["our_auroc"] - j["base_auroc"] if "base_auroc" in j.columns and j["base_auroc"].null_count() == 0 else None
    out = {"mean_auroc": float(j["our_auroc"].mean()),
           "gap_xgb": float((j["our_auroc"] - j["xgb_auroc"]).mean()),
           "gap_xgb256": float((j["our_auroc"] - j["xgb256"]).mean()),
           "n_above_xgb256": int((j["our_auroc"] > j["xgb256"]).sum())}
    if d is not None:
        w = j["weak_event"].to_numpy().astype(bool)
        dd = d.to_numpy()
        out |= {"d_all": float(dd.mean()), "d_weak": float(dd[w].mean()), "d_strong": float(dd[~w].mean()),
                "n_better": int((dd > 0).sum())}
    return out


def dose_response(run: Path) -> dict | None:
    fp, rb = run / "results" / "realized_train.per_code.parquet", BASE / "results" / "realized_train.per_code.parquet"
    pa, pb = run / "results" / "panel_metrics.parquet", BASE / "results" / "panel_metrics.parquet"
    if not all(p.exists() for p in (fp, rb, pa, pb)) or run == BASE:
        return None
    ev = (pl.col("n_pos") >= 10) & ((pl.col("n") - pl.col("n_pos")) >= 10)
    x = pl.read_parquet(pa).filter(ev)
    y = pl.read_parquet(pb).filter(ev).select(*KEYS, pl.col("auroc").alias("b_auroc"))
    r = pl.read_parquet(fp).select("vocab_index", pl.col("pos_windows").alias("p"))
    rb_ = pl.read_parquet(rb).select("vocab_index", pl.col("pos_windows").alias("pb"))
    n_elig = 142171  # eligible train subjects (Stage 0); the band below mirrors the anchoring band
    j = (x.join(y, on=KEYS).join(r, on="vocab_index").join(rb_, on="vocab_index")
         .filter((pl.col("code_n_subjects") >= 100) & (pl.col("code_n_subjects") < 0.01 * n_elig)
                 & (pl.col("p") > 0) & (pl.col("pb") > 0)))
    if j.height < 50:
        return None
    lr = np.log(j["p"].to_numpy() / j["pb"].to_numpy())
    d = (j["auroc"] - j["b_auroc"]).to_numpy()
    X = np.c_[np.ones_like(lr), lr]
    coef, *_ = np.linalg.lstsq(X, d, rcond=None)
    return {"n": int(j.height), "median_pos_ratio": float(np.exp(np.median(lr))), "intercept": float(coef[0]),
            "slope": float(coef[1])}


def realized(run: Path) -> dict:
    out = {}
    sj = run / "results" / "summary.json"
    if sj.exists():
        s = json.loads(sj.read_text())
        an = s.get("anchoring") or (s.get("sampling_report") or {}).get("anchoring") or {}
        out = {"rate": an.get("realized_anchor_rate"), "pos_per_window": (s.get("realized") or {}).get("mean_positives_per_window"),
               "position_mean": an.get("realized_position_mean"),
               "best_tuning_loss": (s.get("training") or {}).get("best_tuning_loss")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=EXP / "comparison" / "method_a_analysis")
    a = ap.parse_args()
    rows = []
    for run in sorted(p for p in SAMP.iterdir() if (p / "run.yaml").exists()):
        tun = panel_delta(run, BASE, "tuning_panel_metrics.parquet")
        ho = panel_delta(run, BASE, "panel_metrics.parquet")
        t7 = table7(run)
        if not (tun or ho or t7):
            continue
        dr = dose_response(run)
        sel = None
        if tun and tun["strong"]["d_auroc"] >= -0.005:
            sel = tun["weak"]["d_auroc"]
        rows.append({"run": run.name, **{f"real_{k}": v for k, v in realized(run).items()},
                     "sel_score": sel,
                     **({f"tun_{g}_{m}": (tun[g][m] if m != "ci" else None) for g in ("weak", "strong") for m in ("d_auroc", "d_prec5")} if tun else {}),
                     **({f"tun_{g}_ci": tun[g]["ci"] for g in ("weak", "strong")} if tun else {}),
                     **({f"ho_{g}_{m}": ho[g][m] for g in ("weak", "strong", "all") for m in ("d_auroc", "d_prec5", "d_brier")} if ho else {}),
                     **({f"ho_{g}_ci": ho[g]["ci"] for g in ("weak", "strong")} if ho else {}),
                     **({f"t7_{k}": v for k, v in t7.items()} if t7 else {}),
                     **({f"dr_{k}": v for k, v in dr.items()} if dr else {})})
    df = pl.DataFrame(rows, infer_schema_length=None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.select([c for c in df.columns if not c.endswith("_ci")]).write_csv(f"{a.out}.csv")

    def f(v, nd=4):
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:+.{nd}f}" if isinstance(v, float) else str(v))

    def ci(v):
        return "–" if not v else f"[{v[0]:+.4f}, {v[1]:+.4f}]"

    md = ["# Method A: all runs vs Arm 0 (00_baseline)", "",
          "> **הערה:** ריצות 01–09 הן ריצות בדיקה מלפני התוכנית המקורית (2–8.12.2026), ואינן חלק מהגריד של 27 הקונפיגורציות.", "",
          "Selection uses the **tuning** panel only (score = weak ΔAUROC if strong ΔAUROC ≥ −0.005). Held-out numbers "
          "are reported for completeness; the final held-out decision is made once, on the 3-seed confirmation runs.",
          "Weak / strong on the panels: prevalence < 1% / ≥ 1% at that horizon. Table 7 weak / strong: XGBoost-based (29 / 9).",
          "The Arm 0 seed runs (00_baseline_seed2/3, 00_baseline_lseed2) are the noise reference.", "",
          "## Selection (tuning panel)", "",
          "| run | realised ρ | selection score | weak ΔAUROC [95% CI] | strong ΔAUROC [95% CI] | weak Δprec@5% | strong Δprec@5% |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {f(r.get('real_rate'), 3)} | {f(r.get('sel_score'))} | {f(r.get('tun_weak_d_auroc'))} {ci(r.get('tun_weak_ci'))} | "
                  f"{f(r.get('tun_strong_d_auroc'))} {ci(r.get('tun_strong_ci'))} | {f(r.get('tun_weak_d_prec5'))} | {f(r.get('tun_strong_d_prec5'))} |")
    md += ["", "## Held-out panel, Table 7 and XGBoost", "",
           "| run | panel weak ΔAUROC [CI] | panel strong ΔAUROC [CI] | ΔBrier (all) | Table 7 AUROC | T7 Δ weak | T7 Δ strong | gap to XGB | gap to XGB-256 | tasks above XGB-256 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {f(r.get('ho_weak_d_auroc'))} {ci(r.get('ho_weak_ci'))} | {f(r.get('ho_strong_d_auroc'))} {ci(r.get('ho_strong_ci'))} | "
                  f"{f(r.get('ho_all_d_brier'), 5)} | {f(r.get('t7_mean_auroc')).lstrip('+')} | {f(r.get('t7_d_weak'))} | {f(r.get('t7_d_strong'))} | "
                  f"{f(r.get('t7_gap_xgb'))} | {f(r.get('t7_gap_xgb256'))} | {r.get('t7_n_above_xgb256', '–')}/38 |")
    md += ["", "## Mechanism: dose-response on the rare band (held-out)", "",
           "ΔAUROC = intercept + slope · log(positives / Arm 0's). Intercept: cost at equal positives; slope: gain per e-fold of positives.", "",
           "| run | codes×horizons | median positive multiplier | intercept | slope | positives per window | event position (mean) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['run']} | {r.get('dr_n', '–')} | {f(r.get('dr_median_pos_ratio'), 2).lstrip('+')} | {f(r.get('dr_intercept'))} | "
                  f"{f(r.get('dr_slope'))} | {f(r.get('real_pos_per_window'), 1).lstrip('+')} | {f(r.get('real_position_mean'), 3).lstrip('+')} |")
    Path(f"{a.out}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
