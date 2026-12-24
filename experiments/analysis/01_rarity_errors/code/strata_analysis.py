"""Stage 5 analysis: recurrence vs first-in-context occurrence, and calibration slope / intercept.

    python strata_analysis.py [--split tuning|held_out]

Needs the output of slurm/rescore_strata.sbatch: results/panel_{split}.strata.parquet and the histograms
in data/v3.1/analysis_rarity_hist/baseline_{split}.npz.  Strata of a (code, horizon) task:
  recur  the code already occurs in the input context (the last 256 events)
  new    it does not
'_vs_all' scores the stratum's positives against all negatives; '_within' against the negatives of the same
stratum (e.g. new_within: among contexts without the code, who will get it?).

Calibration: per task a logistic recalibration logit P(y) = a + b * logit(p) fitted on the logit histograms
(b = slope, 1 is ideal, < 1 = over-confident; a = intercept at b fixed to 1 is calibration-in-the-large).
Writes results/strata_{split}.md and results/calibration_{split}.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from rarity_common import EXP, KEYS, PBIN_LABELS, RES, boot_ci, pbin_order

HIST = EXP.parent / "data" / "v3.1" / "analysis_rarity_hist"


def recal_fit(pos: np.ndarray, allc: np.ndarray, z: np.ndarray, iters: int = 25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised weighted logistic fit of y ~ a + b z per task over histogram bins.  Returns (a, b, a1),
    a1 = intercept with the slope fixed at 1 (offset model)."""
    neg = allc - pos
    T = pos.shape[0]
    a, b = np.zeros(T), np.ones(T)
    for _ in range(iters):
        eta = a[:, None] + b[:, None] * z[None, :]
        p = 1 / (1 + np.exp(-np.clip(eta, -35, 35)))
        w = allc * p * (1 - p)
        r = pos - allc * p                       # score residual per bin
        g0, g1 = r.sum(1), (r * z).sum(1)
        h00, h01, h11 = w.sum(1), (w * z).sum(1), (w * z * z).sum(1)
        det = h00 * h11 - h01**2
        ok = det > 1e-12
        da = np.where(ok, (h11 * g0 - h01 * g1) / np.where(ok, det, 1), 0)
        db = np.where(ok, (h00 * g1 - h01 * g0) / np.where(ok, det, 1), 0)
        a, b = a + np.clip(da, -5, 5), b + np.clip(db, -5, 5)
    a1 = np.zeros(T)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(a1[:, None] + z[None, :], -35, 35)))
        g, h = (pos - allc * p).sum(1), (allc * p * (1 - p)).sum(1)
        a1 = a1 + np.where(h > 1e-12, np.clip(g / np.where(h > 1e-12, h, 1), -5, 5), 0)
    return a, b, a1


def calibration(split: str) -> pl.DataFrame | None:
    fp = HIST / f"baseline_{split}.npz"
    if not fp.exists():
        return None
    h = np.load(fp)
    pos, allc = h["pos"].sum(0).astype(np.float64), h["allc"].sum(0).astype(np.float64)   # (H, V, B), strata summed
    nh, V, nb = pos.shape
    pos, allc, z = pos.reshape(nh * V, nb), allc.reshape(nh * V, nb), h["centers"]
    keep = np.flatnonzero((pos.sum(1) >= 10) & ((allc - pos).sum(1) >= 10))
    out = []
    for lo in range(0, keep.size, 4000):
        k = keep[lo:lo + 4000]
        a, b, a1 = recal_fit(pos[k], allc[k], z)
        out.append(pl.DataFrame({"horizon_days": h["horizons"][k // V], "vocab_index": k % V, "cal_intercept": a,
                                 "cal_slope": b, "cal_intercept_fixed": a1}))
    return pl.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tuning", choices=["tuning", "held_out"])
    a = ap.parse_args()
    tasks = pl.read_parquet(RES / f"task_table.{a.split}.parquet").filter(pl.col("evaluable")).select(
        *KEYS, "code", "category", "pbin", "code_n_subjects", "n_pos", pl.col("auroc").alias("auroc_all"))
    st = pl.read_parquet(RES / f"panel_{a.split}.strata.parquet")
    wide = tasks
    for s in ("new_vs_all", "recur_vs_all", "new_within", "recur_within"):
        x = st.filter(pl.col("stratum") == s).select(*KEYS, pl.col("auroc").alias(f"auroc_{s}"), pl.col("n_pos").alias(f"npos_{s}"),
                                                     pl.col("n").alias(f"n_{s}"))
        wide = wide.join(x, on=KEYS, how="left")
    wide = wide.with_columns((pl.col("npos_recur_vs_all") / pl.col("n_pos")).alias("recur_share"),
                             (pl.col("n_recur_within") / (pl.col("n_recur_within") + pl.col("n_new_within"))).alias("ctx_share"))
    ok = lambda c: (pl.col(f"npos_{c}") >= 10)  # noqa: E731

    md = [f"# Recurrence vs new occurrence, and calibration: {a.split} panel", "",
          "recur = the code is already in the input context; new = it is not. 'vs all' = against all negatives; "
          "'within' = against negatives of the same stratum. AUROC means over tasks with ≥10 positives in that stratum.", ""]

    def block(by: list[str]) -> list[str]:
        rows = ["| " + " | ".join(by) + " | tasks | share of positives that recur | share of contexts with the code | AUROC all | "
                "AUROC new vs all | AUROC recur vs all | AUROC new within | AUROC recur within |", "|" + "---|" * (len(by) + 8)]
        for key, g in sorted(wide.group_by(by), key=lambda z: tuple(PBIN_LABELS.index(v) if v in PBIN_LABELS else v for v in z[0])):
            def m(c, s):
                v = g.filter(ok(s))[c].drop_nans().drop_nulls()
                return f"{v.mean():.4f}" if v.len() >= 10 else "–"
            rows.append("| " + " | ".join(str(k) for k in key) + f" | {g.height:,} | {g['recur_share'].mean():.3f} | {g['ctx_share'].mean():.4f} | "
                        f"{g['auroc_all'].mean():.4f} | {m('auroc_new_vs_all', 'new_vs_all')} | {m('auroc_recur_vs_all', 'recur_vs_all')} | "
                        f"{m('auroc_new_within', 'new_within')} | {m('auroc_recur_within', 'recur_within')} |")
        return rows

    md += ["## 1. By prevalence bin", ""] + block(["pbin"])
    md += ["", "## 2. By bin and horizon", ""] + block(["pbin", "horizon_days"])
    md += ["", "## 3. By category and bin", ""] + block(["category", "pbin"])

    # the gap the sampler could target: new-occurrence AUROC by bin, with CI
    md += ["", "## 4. New-occurrence gap (AUROC new vs all − AUROC all), code-clustered 95% CI", "",
           "| bin | tasks | gap |", "|---|---|---|"]
    gap = wide.filter(ok("new_vs_all")).with_columns((pl.col("auroc_new_vs_all") - pl.col("auroc_all")).alias("gap")).drop_nans("gap")
    for (b,), g in sorted(gap.group_by("pbin"), key=lambda z: PBIN_LABELS.index(z[0][0])):
        lo, hi = boot_ci(g["gap"].to_numpy(), g["vocab_index"].to_numpy(), n=300)
        md.append(f"| {b} | {g.height:,} | {g['gap'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    wide.write_parquet(RES / f"strata_{a.split}.parquet")

    cal = calibration(a.split)
    if cal is not None:
        cal.write_parquet(RES / f"calibration_{a.split}.parquet")
        c = cal.join(tasks, on=KEYS, how="inner")
        md += ["", "## 5. Calibration (logistic recalibration per task)", "",
               "slope 1 = ideal; < 1 = predictions too extreme. intercept (slope fixed at 1) > 0 = under-prediction, < 0 = over-prediction.", "",
               "| bin | horizon | tasks | slope (median) | slope IQR | intercept, slope fixed (median) |", "|---|---|---|---|---|---|"]
        for (b, hz), g in sorted(c.group_by("pbin", "horizon_days"), key=lambda z: (PBIN_LABELS.index(z[0][0]), z[0][1])):
            q = g["cal_slope"].quantile
            md.append(f"| {b} | {int(hz)} | {g.height:,} | {g['cal_slope'].median():.3f} | {q(0.25):.2f}–{q(0.75):.2f} | "
                      f"{g['cal_intercept_fixed'].median():+.3f} |")
    else:
        md += ["", f"(no histograms at {HIST}: calibration slope / intercept skipped)"]
    (RES / f"strata_{a.split}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
