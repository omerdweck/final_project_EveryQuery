"""Method A grid vs its References vs XGBoost, on six metrics: AUROC, AUPRC, precision / recall / lift / NPV
when the top 5% of scores are flagged (precision@5% IS the PPV of that rule), plus PPV / NPV / flagged share
at the threshold that reaches 80% sensitivity.

  table7  38 ICU tasks, per-row predictions of every model on the same rows; paired patient bootstrap
  panel   whole-vocabulary held-out panel, grid vs Reference of the same N, by patient prevalence of the code
  dx40    40 diagnoses at 30 d: grid (all 400K panel rows) next to XGBoost (150K of these rows)

    python compare_all.py --out ../results [--n-boot 500]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

EXP = Path(__file__).resolve().parents[3]
PROJ = EXP.parent
sys.path[:0] = [str(EXP / "common"), str(EXP / "baselines/xgboost"), str(EXP / "analysis/01_rarity_errors/code")]
from compare_eq_xgb import JOIN, with_key  # noqa: E402
from rarity_common import N_TRAIN_SUBJECTS, PBIN_LABELS, evaluable, pbin_expr  # noqa: E402
from runcfg import load_run  # noqa: E402

S, G = EXP / "sampling", EXP / "sampling/grid"
CFG = ["m2_r1", "m5_r1", "m2_r5", "m2_r10", "m10_r1", "m5_r5", "m10_r2", "m10_r3", "m5_r10"]
REF = {"1M": G / "REF_N1M", "5M": S / "00_baseline", "10M": G / "REF_N10M"}
SEED = {"1M": G / "REF_N1M_s2", "5M": S / "00_baseline_seed2", "10M": G / "REF_N10M_s2"}
RUNS = {}
for n in REF:
    RUNS[f"REF_{n}"], RUNS[f"REF_{n}_s2"] = REF[n], SEED[n]
    RUNS.update({f"A_{n}_{c}": G / f"A_N{n}_{c}" for c in CFG})
XGB = {"XGB": "xgb_baseline", "XGB_last256": "xgb_baseline_last256"}
M = ["auroc", "auprc", "ppv5", "recall5", "lift5", "npv5", "ppv_s80", "npv_s80", "flag_s80"]


def ref_of(run: str) -> str:
    return "REF_" + run.split("_")[1]


class Ranked:
    """Scores sorted once, tie groups kept, so every bootstrap weight vector is one pass."""

    def __init__(self, s, y):
        o = np.argsort(-s, kind="stable")
        self.o, self.y, s = o, y[o].astype(float), s[o]
        self.g = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
        self.n = int(self.g[-1]) + 1

    def __call__(self, w):
        w = w[self.o]
        wp = np.bincount(self.g, w * self.y, self.n)
        wa = np.bincount(self.g, w, self.n)
        P, T = wp.sum(), wa.sum()
        if P == 0 or P == T:
            return np.full(len(M), np.nan)
        wn = wa - wp
        ctp, call = np.cumsum(wp), np.cumsum(wa)
        auroc = 1 - (wp * (np.cumsum(wn) - 0.5 * wn)).sum() / (P * (T - P))
        auprc = (wp * np.divide(ctp, call, out=np.zeros_like(ctp), where=call > 0)).sum() / P
        cut = 0.05 * T                                   # partial credit inside a tie group
        tp = np.interp(cut, np.r_[0, call], np.r_[0, ctp])
        ppv = tp / cut
        npv = 1 - (P - tp) / (T - cut)
        k = min(int(np.searchsorted(ctp, 0.8 * P - 1e-9)), self.n - 1)  # first threshold with sens >= 80%
        f, t = call[k], ctp[k]
        npv80 = 1 - (P - t) / (T - f) if T > f else np.nan
        return np.array([auroc, auprc, ppv, tp / P, ppv / (P / T), npv, t / f, npv80, f / T])


def score_task(args):
    y, inv, ng, probs, B, seed = args
    rng = np.random.default_rng(seed)
    W = [np.ones(len(y))] + [np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv].astype(float) for _ in range(B)]
    return np.stack([[Ranked(p, y)(w) for w in W] for p in probs])  # models x (1+B) x metrics


def table7(out: Path, B: int):
    files = {r: Path(load_run(d)["run_dir_resolved"]) / "eval_table7_in_icu/predictions.parquet" for r, d in RUNS.items()}
    files |= {k: PROJ / "data/v3.1" / v / "predictions.parquet" for k, v in XGB.items()}
    base = None
    for name, f in files.items():
        d = with_key(pl.read_parquet(f))
        p = d.select(*JOIN, pl.col("prob").alias(name), pl.col("label").alias("_l"))
        assert p.select(pl.struct(JOIN).n_unique()).item() == p.height, f"{name}: duplicate keys"
        if base is None:
            base = d.select(*JOIN, "label", "target_code", pl.col("durations").list.last().alias("horizon"),
                            pl.col("bound_events").list.last().alias("bound"))
            n0 = base.height
        base = base.join(p, on=JOIN, how="inner")
        assert base.height == n0 and (base["label"] == base["_l"]).all(), f"{name}: rows or labels differ"
        base = base.drop("_l")
    print("table7 rows, all models paired:", n0)
    names = list(files)
    jobs, info = [], []
    for i, ((_,), g) in enumerate(base.group_by("_key", maintain_order=True)):
        y = g["label"].to_numpy().astype(int)
        _, inv = np.unique(g["subject_id"].to_numpy(), return_inverse=True)
        jobs.append((y, inv, inv.max() + 1, [g[n].to_numpy() for n in names], B, i))
        info.append({"task": f"{g['target_code'][0]} | {g['horizon'][0]:g}d | {g['bound'][0]}", "n": len(y), "n_pos": int(y.sum()),
                     "prevalence": y.mean()})
    with ProcessPoolExecutor(8) as ex:
        R = np.stack(list(ex.map(score_task, jobs)))  # tasks x models x reps x metrics
    pl.DataFrame([{**info[t], "model": n, **dict(zip(M, R[t, j, 0]))} for t in range(len(info)) for j, n in enumerate(names)]
                 ).write_csv(out / "table7_per_task.csv")
    prev = np.array([i["prevalence"] for i in info])
    groups = {"all": prev >= 0, "<5%": prev < .05, "5-20%": (prev >= .05) & (prev < .2), ">=20%": prev >= .2}
    rows = []
    for gname, mask in groups.items():
        mean = np.nanmean(R[mask], 0)  # models x reps x metrics
        for j, n in enumerate(names):
            comps = {"XGB": "XGB", "XGB_last256": "XGB_last256"} | ({} if n in XGB else {"REF": ref_of(n)})
            for k, m in enumerate(M):
                r = {"group": gname, "tasks": int(mask.sum()), "model": n, "metric": m, "value": mean[j, 0, k],
                     **dict(zip(["lo", "hi"], np.nanpercentile(mean[j, 1:, k], [2.5, 97.5])))}
                for c, other in comps.items():
                    d = R[mask][:, j, :, k] - R[mask][:, names.index(other), :, k]
                    dm = np.nanmean(d, 0)
                    lo, hi = np.nanpercentile(dm[1:], [2.5, 97.5])
                    tl, th = np.nanpercentile(d[:, 1:], [2.5, 97.5], axis=1)
                    r |= {f"d_{c}": dm[0], f"d_{c}_lo": lo, f"d_{c}_hi": hi, f"n_better_{c}": int((tl > 0).sum()), f"n_worse_{c}": int((th < 0).sum())}
                rows.append(r)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out / "table7_summary.csv")


def at5(df):
    p, q = pl.col("prevalence"), pl.col("prec_top5")
    return df.with_columns(ppv5=q, recall5=q * .05 / p, lift5=q / p, npv5=1 - (p - .05 * q) / .95)


PM = M[:6]


def panel(out: Path):
    codes = pl.read_parquet(EXP / "analysis/02_xgb_rare_dx/results/codes.parquet")
    d = {r: at5(pl.read_parquet(p / "results/panel_metrics.parquet").filter(evaluable()))
         .with_columns(pp=pl.col("code_n_subjects") / N_TRAIN_SUBJECTS).with_columns(pbin=pbin_expr()).sort("horizon_days", "vocab_index")
         for r, p in RUNS.items()}
    k0 = d["REF_1M"].select("horizon_days", "vocab_index", "n_pos")
    rows, dx = [], []
    for r, t in d.items():
        assert t.select("horizon_days", "vocab_index", "n_pos").equals(k0), r
        ref = d[ref_of(r)]
        for b in (*PBIN_LABELS, "all"):
            m = pl.Series([True] * t.height) if b == "all" else t["pbin"] == b
            a, c = t.filter(m), ref.filter(m)
            _, inv = np.unique(a["vocab_index"].to_numpy(), return_inverse=True)
            cnt = np.bincount(inv)
            rng = np.random.default_rng(0)
            W = np.stack([np.bincount(rng.integers(0, len(cnt), len(cnt)), minlength=len(cnt)) for _ in range(500)])
            for k in PM:
                dd = np.bincount(inv, (a[k] - c[k]).to_numpy())
                bs = (W @ dd) / (W @ cnt)
                rows.append({"bin": b, "tasks": a.height, "model": r, "metric": k, "value": a[k].mean(), "ref": c[k].mean(),
                             "d_REF": (a[k] - c[k]).mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
        x = t.filter(pl.col("horizon_days") == 30).join(codes.select("vocab_index", "rarity_bin"), on="vocab_index")
        dx.append(x.select("vocab_index", "rarity_bin", "prevalence", *PM).with_columns(model=pl.lit(r), rows=pl.lit("400K")))
    pl.DataFrame(rows).write_csv(out / "panel_summary.csv")

    W = PROJ / "data/v3.1/xgb_rare_dx"
    h = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    e = pl.read_parquet(W / "eq_rows.parquet")
    h = h.select("row_id", "_source_shard", "_source_row").join(e, on=["_source_shard", "_source_row"], how="left").sort("row_id")
    sc = {"REF_5M (150K)": None, "XGB": "xgb_pred.parquet", "XGB_last256": "xgb_pred_last256.parquet"}
    one = np.ones(h.height)
    for n, f in sc.items():
        x = None if f is None else pl.read_parquet(W / f).pivot(on="vocab_index", index="row_id", values="prob").sort("row_id")
        assert x is None or x["row_id"].equals(h["row_id"])
        for vi, rb in codes.select("vocab_index", "rarity_bin").iter_rows():
            y = h[f"y_{vi}"].to_numpy()
            v = Ranked((h[f"logit_{vi}"] if x is None else x[str(vi)]).to_numpy(), y)(one)
            dx.append(pl.DataFrame([{"vocab_index": vi, "rarity_bin": rb, "prevalence": float(y.mean()), **dict(zip(PM, map(float, v[:6]))),
                                     "model": n, "rows": "150K"}]))
    dx = pl.concat(dx, how="vertical_relaxed")
    dx.write_csv(out / "dx40_per_code.csv")
    pl.concat([dx.group_by("model", "rarity_bin", maintain_order=True).agg(pl.len().alias("codes"), pl.col("prevalence", *PM).mean()),
               dx.group_by("model", maintain_order=True).agg(pl.lit("all").alias("rarity_bin"), pl.len().alias("codes"), pl.col("prevalence", *PM).mean())]
              ).write_csv(out / "dx40_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    panel(a.out)
    table7(a.out, a.n_boot)
