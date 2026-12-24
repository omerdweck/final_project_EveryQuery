"""Context window 1024 vs 256 (same training examples, same test rows).

  table7   38 ICU tasks: paired bootstrap over patients, one patient draw shared by all tasks; XGBoost beside it
  panel    whole-vocabulary held-out panel by code prevalence and by horizon (bootstrap over codes)
  history  40 diagnoses at 30 days, by number of events before the prediction (paired patient bootstrap);
           in <=256 both windows hold the same input: the control

    python compare_context.py --ctx CTX_EXP --ref REF_EXP --seed2 REF_S2_EXP --out ../results
        [--ctx-rows F --ref-rows F] [--n-boot 500] [--coverage-only]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

EXP = Path(__file__).resolve().parents[3]
V31 = EXP.parent / "data/v3.1"
sys.path[:0] = [str(EXP / "common"), str(EXP / "baselines/xgboost"), str(EXP / "analysis/01_rarity_errors/code"),
                str(EXP / "analysis/04_method_a_vs_xgb/code"), str(EXP / "analysis/02_xgb_rare_dx/code")]
from compare_all import Ranked  # noqa: E402
from compare_eq_xgb import JOIN, with_key  # noqa: E402
from history_loss import LEN_GROUPS, coverage  # noqa: E402
from rarity_common import N_TRAIN_SUBJECTS, PBIN_LABELS, evaluable, pbin_expr  # noqa: E402
from runcfg import load_run  # noqa: E402

W = V31 / "xgb_rare_dx"
COV = V31 / "context_window/coverage_held_out.parquet"


def pool(n=8):
    return ProcessPoolExecutor(n, mp_context=get_context("spawn"))


def ci(x):
    lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
    return {"d": float(x[0]), "lo": float(lo), "hi": float(hi)}


def _score(args):
    """models x (1+B) x (auroc, auprc); patient weights are drawn from one seed, so tasks share the draws."""
    y, subj, n_subj, scores, masks, B = args
    rng = np.random.default_rng(0)
    R = [Ranked(s, y) for s in scores]
    out = np.full((len(masks), len(scores), B + 1, 2), np.nan)
    for b in range(B + 1):
        w = np.ones(len(y)) if b == 0 else np.bincount(rng.integers(0, n_subj, n_subj), minlength=n_subj)[subj].astype(float)
        for g, m in enumerate(masks):
            for j, r in enumerate(R):
                out[g, j, b] = r(w if m is None else w * m)[:2]
    return out


def table7(exps: dict, B: int):
    files = {k: Path(load_run(e)["run_dir_resolved"]) / "eval_table7_in_icu/predictions.parquet" for k, e in exps.items()}
    files |= {"xgb_all": V31 / "xgb_baseline/predictions.parquet", "xgb_256": V31 / "xgb_baseline_last256/predictions.parquet"}
    base = None
    for name, f in files.items():
        d = with_key(pl.read_parquet(f))
        assert d.select(pl.struct(JOIN).n_unique()).item() == d.height, f"{name}: duplicate keys"
        if base is None:
            base = d.select(*JOIN, "label", "target_code", pl.col("durations").list.last().alias("horizon"),
                            pl.col("bound_events").list.last().alias("bound"))
        n0 = base.height
        assert d.height == n0, f"{name}: {d.height} rows, expected {n0}"
        base = base.join(d.select(*JOIN, pl.col("prob").alias(name), pl.col("label").alias("_l")), on=JOIN, how="inner")
        assert base.height == n0 and (base["label"] == base["_l"]).all(), f"{name}: rows or labels differ"
        base = base.drop("_l")
    names = list(files)
    subj = {s: i for i, s in enumerate(sorted(base["subject_id"].unique()))}
    jobs, info = [], []
    for _, g in base.group_by("_key", maintain_order=True):
        y = g["label"].to_numpy().astype(int)
        s = np.array([subj[x] for x in g["subject_id"]])
        jobs.append((y, s, len(subj), [g[n].to_numpy() for n in names], [None], B))
        info.append({"task": f"{g['target_code'][0]} | {g['horizon'][0]:g}d | {g['bound'][0]}", "n": len(y), "n_pos": int(y.sum())})
    with pool() as ex:
        R = np.stack([r[0] for r in ex.map(_score, jobs)])  # tasks x models x reps x 2
    res = {"rows": base.height, "patients": len(subj), "tasks": len(info)}
    for k, m in enumerate(("auroc", "auprc")):
        mean = np.nanmean(R[..., k], 0)
        i = {n: j for j, n in enumerate(names)}
        res[m] = {n: float(mean[j, 0]) for n, j in i.items()}
        res[m] |= {"ctx-ref": ci(mean[i["ctx"]] - mean[i["ref"]]), "seed2-ref": ci(mean[i["seed2"]] - mean[i["ref"]])}
        d = R[:, i["ctx"], :, k] - R[:, i["ref"], :, k]
        lo, hi = np.nanpercentile(d[:, 1:], [2.5, 97.5], axis=1)
        res[m] |= {"tasks_up": int((d[:, 0] > 0).sum()), "tasks_sig_up": int((lo > 0).sum()), "tasks_sig_down": int((hi < 0).sum())}
        for t, r in enumerate(info):
            r |= {f"{m}_{n}": R[t, j, 0, k] for n, j in i.items()} | {f"{m}_d": d[t, 0], f"{m}_lo": lo[t], f"{m}_hi": hi[t]}
    return res, pl.DataFrame(info)


def panel(exps: dict):
    d = {}
    for k, e in exps.items():
        t = pl.read_parquet(Path(e) / "results/panel_metrics.parquet")
        n = t.group_by("horizon_days").agg(pl.col("n").max())["n"].to_list()
        assert len(set(n)) == 1, f"{k}: rows differ between horizons: {n}"   # the fault that spoiled REF100
        d[k] = (t.filter(evaluable()).with_columns(pp=pl.col("code_n_subjects") / N_TRAIN_SUBJECTS)
                .with_columns(pbin=pbin_expr()).sort("horizon_days", "vocab_index"))
    k0 = ["horizon_days", "vocab_index", "n", "n_pos"]
    for k in d:
        assert d[k].select(k0).equals(d["ref"].select(k0)), f"{k}: panel rows differ"
    ref, rows = d["ref"], []
    groups = [("all", "all", np.ones(ref.height, bool))]
    groups += [("prevalence", b, (ref["pbin"] == b).to_numpy()) for b in PBIN_LABELS]
    groups += [("horizon", f"{h:g}d", (ref["horizon_days"] == h).to_numpy()) for h in ref["horizon_days"].unique().sort()]
    for kind, g, m in groups:
        _, inv = np.unique(ref["vocab_index"].to_numpy()[m], return_inverse=True)
        cnt = np.bincount(inv)
        rng = np.random.default_rng(0)
        w = np.stack([np.ones(len(cnt))] + [np.bincount(rng.integers(0, len(cnt), len(cnt)), minlength=len(cnt)) for _ in range(500)])
        for met in ("auroc", "auprc"):
            v = {k: t[met].to_numpy()[m] for k, t in d.items()}
            df = lambda a: ci((w @ np.bincount(inv, v[a] - v["ref"])) / (w @ cnt))  # noqa: E731
            c, s = df("ctx"), df("seed2")
            rows.append({"kind": kind, "group": g, "metric": met, "tasks": int(m.sum()), "ref": v["ref"].mean(), "ctx": v["ctx"].mean(),
                         "d": c["d"], "lo": c["lo"], "hi": c["hi"], "seed_noise": s["d"]})
    return pl.DataFrame(rows)


def make_coverage(workers: int):
    ctx = pl.read_parquet(W / "feats_held_out_contexts.parquet")
    COV.parent.mkdir(parents=True, exist_ok=True)
    ctx.join(coverage(V31 / "tokenized_events/data/held_out", ctx, workers), on="ctx", how="left") \
       .with_columns(pl.col("n_events").fill_null(0)).write_parquet(COV)


def history(ctx_rows: Path, ref_rows: Path, B: int):
    codes = pl.read_parquet(EXP / "analysis/02_xgb_rare_dx/results/codes.parquet").sort("pp")
    rows = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    n0, vis = rows.height, codes["vocab_index"].to_list()
    K = ["_source_shard", "_source_row"]
    for name, f in (("ctx", ctx_rows), ("ref", ref_rows)):
        e = pl.read_parquet(f)
        rows = rows.join(e.select(*K, *[pl.col(f"logit_{v}").alias(f"{name}_{v}") for v in vis],
                                  *[pl.col(f"y_{v}").alias(f"{name}y_{v}") for v in vis]), on=K, how="left")
        assert rows.height == n0 and all((rows[f"{name}y_{v}"].cast(int) == rows[f"y_{v}"].cast(int)).all() for v in vis), \
            f"{name}: rows or labels differ"
        assert all(rows[f"{name}y_{v}"].null_count() == 0 for v in vis), f"{name}: missing rows"
    for sfx, name in (("", "xgb_all"), ("_last256", "xgb_256")):
        x = pl.read_parquet(W / f"xgb_pred{sfx}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
        rows = rows.join(x.rename({c: f"{name}_{c}" for c in x.columns if c != "row_id"}), on="row_id", how="left")
    rows = rows.join(pl.read_parquet(COV).select("subject_id", "prediction_time", "n_events"),
                     on=["subject_id", "prediction_time"], how="left").sort("row_id")
    assert rows.height == n0 and rows["n_events"].null_count() == 0
    ne = rows["n_events"].to_numpy()
    masks = [None] + [((ne >= lo) & (ne <= hi)).astype(float) for _, lo, hi in LEN_GROUPS]
    _, s = np.unique(rows["subject_id"].to_numpy(), return_inverse=True)
    models = ["ctx", "ref", "xgb_256", "xgb_all"]
    ys = {v: rows[f"y_{v}"].to_numpy().astype(int) for v in vis}
    with pool() as ex:
        R = np.stack(list(ex.map(_score, [(ys[v], s, s.max() + 1, [rows[f"{m}_{v}"].to_numpy() for m in models], masks, B) for v in vis])))
    out = []
    for g, lab in enumerate(["all"] + [x[0] for x in LEN_GROUPS]):
        m = np.ones(n0) if masks[g] is None else masks[g]
        npos = np.array([(ys[v] * m).sum() for v in vis])
        ok = npos >= 10
        for k, met in enumerate(("auroc", "auprc")):
            mean = np.nanmean(R[ok][:, g, :, :, k], 0)  # models x reps
            out.append({"events": lab, "metric": met, "row_share": m.mean(), "codes": int(ok.sum()), "positives": int(npos[ok].sum()),
                        **{x: mean[j, 0] for j, x in enumerate(models)}, **ci(mean[0] - mean[1])})
    return pl.DataFrame(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ctx", type=Path)
    a.add_argument("--ref", type=Path, default=EXP / "sampling/context/CTX256_N1M")
    a.add_argument("--seed2", type=Path, default=EXP / "sampling/grid/REF_N1M_s2")
    a.add_argument("--ctx-rows", type=Path)
    a.add_argument("--ref-rows", type=Path)
    a.add_argument("--out", type=Path)
    a.add_argument("--n-boot", type=int, default=500)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--parts", nargs="+", default=["table7", "panel", "history"])
    a.add_argument("--coverage-only", action="store_true")
    a = a.parse_args()
    if a.coverage_only:
        return make_coverage(a.workers)
    a.out.mkdir(parents=True, exist_ok=True)
    exps = {"ctx": a.ctx, "ref": a.ref, "seed2": a.seed2}
    pl.Config.set_tbl_rows(50), pl.Config.set_tbl_cols(20), pl.Config.set_tbl_width_chars(220)
    if "table7" in a.parts:
        res, per = table7(exps, a.n_boot)
        (a.out / "table7.json").write_text(json.dumps(res, indent=1))
        per.write_csv(a.out / "table7_per_task.csv")
        print(json.dumps(res, indent=1))
    if "panel" in a.parts:
        p = panel(exps)
        p.write_csv(a.out / "panel.csv")
        print(p)
    if "history" in a.parts:
        rid = lambda e: load_run(e)["id"]  # noqa: E731
        h = history(a.ctx_rows or COV.parent / f"rows_{rid(a.ctx)}.parquet", a.ref_rows or COV.parent / f"rows_{rid(a.ref)}.parquet", a.n_boot)
        h.write_csv(a.out / "history.csv")
        print(h)


if __name__ == "__main__":
    main()
