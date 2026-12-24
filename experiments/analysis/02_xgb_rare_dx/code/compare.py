"""EQ vs XGBoost on the same held-out panel rows, per diagnosis and per rarity bin.

Per code: AUROC, AUPRC, recall@5% (share of the positives among the 5% highest-scored rows), and the
top-of-list gap log(AUPRC / binormal AUPRC implied by the AUROC) of rarity analysis 01.  Uncertainty: a
paired bootstrap over held-out *patients* (rows of a patient move together), the same replicates for every
code and both models, so per-bin means of the differences get a CI too.

    python compare.py --work WORK --codes codes.parquet --out-prefix ../results/eq_vs_xgb [--suffix _last256]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_rarity_errors" / "code"))
from rarity_common import binormal_auprc  # noqa: E402

BIN_ORDER = ["<1%", "1-5%", ">=5%"]
METRICS = ["auroc", "auprc", "recall5", "gap"]


class Ranked:
    """A score vector sorted once; weighted metrics for any row weights (ties handled as groups)."""

    def __init__(self, score: np.ndarray, y: np.ndarray):
        o = np.argsort(-score, kind="stable")
        self.o, self.y = o, y[o].astype(bool)
        s = score[o]
        self.grp = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])  # tie groups, best first
        self.ng = int(self.grp[-1]) + 1

    def metrics(self, w: np.ndarray, frac: float = 0.05) -> tuple[float, float, float]:
        w = w[self.o]
        wp = np.bincount(self.grp, weights=w * self.y, minlength=self.ng)
        wa = np.bincount(self.grp, weights=w, minlength=self.ng)
        wn = wa - wp
        P, N = wp.sum(), wn.sum()
        if P == 0 or N == 0:
            return np.nan, np.nan, np.nan
        neg_above = np.cumsum(wn) - wn
        auroc = 1.0 - (wp * (neg_above + 0.5 * wn)).sum() / (P * N)
        ctp, call = np.cumsum(wp), np.cumsum(wa)
        prec = np.divide(ctp, call, out=np.zeros_like(ctp), where=call > 0)  # leading zero-weight groups
        auprc = (wp * prec).sum() / P
        cut = frac * wa.sum()
        k = int(np.searchsorted(call, cut, side="left"))
        k = min(k, self.ng - 1)
        prev = call[k - 1] if k > 0 else 0.0
        tp = (ctp[k - 1] if k > 0 else 0.0) + wp[k] * (cut - prev) / max(wa[k], 1e-12)  # partial tie group
        return auroc, auprc, tp / P


def code_metrics(r: Ranked, w: np.ndarray, p: float) -> np.ndarray:
    auroc, auprc, rec = r.metrics(w)
    gap = np.log(auprc / binormal_auprc(np.array([auroc]), np.array([p]))[0]) if np.isfinite(auroc) else np.nan
    return np.array([auroc, auprc, rec, gap])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W = a.work
    codes = pl.read_parquet(a.codes).sort("pp")
    rows = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    eq = pl.read_parquet(W / "eq_rows.parquet")
    rows = rows.join(eq.drop([c for c in eq.columns if c.startswith("y_")] + ["subject_id", "prediction_time"]),
                     on=["_source_shard", "_source_row"], how="left").sort("row_id")
    assert rows.height == pl.read_parquet(W / "rows_held_out.parquet").height
    xg = pl.read_parquet(W / f"xgb_pred{a.suffix}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
    rows = rows.join(xg.rename({c: f"xgb_{c}" for c in xg.columns if c != "row_id"}), on="row_id", how="left")

    subj = rows["subject_id"].to_numpy()
    _, g = np.unique(subj, return_inverse=True)
    n_g = g.max() + 1
    rng = np.random.default_rng(a.seed)
    boots = [np.ones(rows.height)] + [np.bincount(rng.integers(0, n_g, n_g), minlength=n_g)[g].astype(float)
                                      for _ in range(a.n_boot)]
    out, reps = [], {}
    for vi, code, pbin, nsub in codes.select("vocab_index", "code", "rarity_bin", "code_n_subjects").iter_rows():
        if f"xgb_{vi}" not in rows.columns:
            continue
        y = rows[f"y_{vi}"].to_numpy()
        p = float(y.mean())
        rk = {"eq": Ranked(rows[f"logit_{vi}"].to_numpy(), y), "xgb": Ranked(rows[f"xgb_{vi}"].to_numpy(), y)}
        m = {k: np.stack([code_metrics(r, w, p) for w in boots]) for k, r in rk.items()}  # (1+B, 4)
        reps[vi] = (pbin, m)
        d = m["xgb"] - m["eq"]
        row = {"vocab_index": vi, "code": code, "rarity_bin": pbin, "code_n_subjects": nsub, "prevalence": p,
               "n_pos": int(y.sum())}
        for j, k in enumerate(METRICS):
            row[f"eq_{k}"], row[f"xgb_{k}"] = m["eq"][0, j], m["xgb"][0, j]
            lo, hi = np.nanpercentile(d[1:, j], [2.5, 97.5])
            row[f"d_{k}"], row[f"d_{k}_lo"], row[f"d_{k}_hi"] = d[0, j], lo, hi
        out.append(row)
    per = pl.DataFrame(out)
    summ = []
    for b in BIN_ORDER + ["all"]:
        sel = [m for pb, m in reps.values() if b in (pb, "all")]
        if not sel:
            continue
        r = {"rarity_bin": b, "codes": len(sel)}
        for j, k in enumerate(METRICS):
            e = np.nanmean(np.stack([m["eq"][:, j] for m in sel]), 0)
            x = np.nanmean(np.stack([m["xgb"][:, j] for m in sel]), 0)
            dd = x - e
            r[f"eq_{k}"], r[f"xgb_{k}"], r[f"d_{k}"] = e[0], x[0], dd[0]
            r[f"d_{k}_lo"], r[f"d_{k}_hi"] = np.nanpercentile(dd[1:], [2.5, 97.5])
        r["xgb_better_auprc"] = int(sum(1 for m in sel if np.nanpercentile((m["xgb"] - m["eq"])[1:, 1], 2.5) > 0))
        r["eq_better_auprc"] = int(sum(1 for m in sel if np.nanpercentile((m["xgb"] - m["eq"])[1:, 1], 97.5) < 0))
        summ.append(r)
    summ = pl.DataFrame(summ)
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    per.write_csv(f"{a.out_prefix}{a.suffix}.per_code.csv")
    summ.write_csv(f"{a.out_prefix}{a.suffix}.by_bin.csv")
    f = lambda v: f"{v:.3f}"  # noqa: E731
    lines = [f"# EQ vs XGBoost{a.suffix or ''} on held-out panel rows ({rows.height:,} rows, "
             f"{n_g:,} patients, horizon from rows), {per.height} diagnoses", "",
             "Δ = XGB − EQ, 95% CI from a paired patient bootstrap "
             f"({a.n_boot} resamples). gap = log(AUPRC / binormal AUPRC from AUROC).", "",
             "| bin | codes | AUROC EQ / XGB | Δ | AUPRC EQ / XGB | Δ | recall@5% EQ / XGB | Δ | gap EQ / XGB | Δ | AUPRC: XGB better / EQ better |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.iter_rows(named=True):
        cells = [r["rarity_bin"], str(r["codes"])]
        for k in METRICS:
            cells += [f"{f(r[f'eq_{k}'])} / {f(r[f'xgb_{k}'])}",
                      f"{r[f'd_{k}']:+.3f} [{r[f'd_{k}_lo']:+.3f}, {r[f'd_{k}_hi']:+.3f}]"]
        cells.append(f"{r['xgb_better_auprc']} / {r['eq_better_auprc']}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "| code | bin | patients | n+ | AUROC EQ / XGB | AUPRC EQ / XGB | ΔAUPRC [CI] | recall@5% EQ / XGB | gap EQ / XGB |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in per.iter_rows(named=True):
        lines.append(f"| {r['code'].replace('DIAGNOSIS//ICD//', '')} | {r['rarity_bin']} | {r['code_n_subjects']:,} | {r['n_pos']:,} | "
                     f"{f(r['eq_auroc'])} / {f(r['xgb_auroc'])} | {f(r['eq_auprc'])} / {f(r['xgb_auprc'])} | "
                     f"{r['d_auprc']:+.3f} [{r['d_auprc_lo']:+.3f}, {r['d_auprc_hi']:+.3f}] | "
                     f"{f(r['eq_recall5'])} / {f(r['xgb_recall5'])} | {r['eq_gap']:+.2f} / {r['xgb_gap']:+.2f} |")
    Path(f"{a.out_prefix}{a.suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8 + summ.height]))


if __name__ == "__main__":
    main()
