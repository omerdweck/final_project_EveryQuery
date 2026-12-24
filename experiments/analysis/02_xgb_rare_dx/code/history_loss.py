"""How much does EveryQuery lose by seeing only the last 256 events?

Three measurements on the held-out rows of this experiment, no new training:

A. Coverage: per context, how many timed events precede the prediction time (whole history) and how far back
   in time the last 256 of them reach.
B. Value of the cut-off history: XGBoost on the whole history vs XGBoost on the last 256 events (and EQ), per
   history-length group. In rows whose history fits in 256 events both XGBoost models see the same input,
   so their difference there is model noise only: the control.
C. Hidden diagnoses: for every positive, is a diagnosis of the same ICD family (first 3 characters, same ICD
   version) in its record, inside the last 256 events or only before them? Negatives give the base rate.

    python history_loss.py --work WORK --codes codes.parquet --events-dir EVENTS/data/held_out \
        --out-prefix ../results/history_loss [--n-boot 200] [--workers 16]

Event counting is the one of ``build_features.py --max-events``: timed events strictly before the prediction
time, ``TIMELINE//DELTA`` tokens excluded, static codes not counted.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import Ranked  # noqa: E402

MAX_EVENTS = 256
LEN_GROUPS = [("<=256", 0, 256), ("257-512", 257, 512), ("513-1024", 513, 1024),
              ("1025-2048", 1025, 2048), (">2048", 2049, 10**12)]
MODELS = ["eq", "xgb_all", "xgb_256"]


def icd_family(code: str) -> str:
    """DIAGNOSIS//ICD//10//E875 -> 10//E87 ; DIAGNOSIS//ICD//9//53081 -> 9//530."""
    ver, c = code.removeprefix("DIAGNOSIS//ICD//").split("//", 1)
    return f"{ver}//{c[:3]}"


def shard_span(args) -> pl.DataFrame:
    fp, ctx = args
    ev = (pl.read_parquet(fp, columns=["subject_id", "time", "code"])
          .filter(pl.col("subject_id").is_in(ctx["subject_id"].unique().implode()))
          .filter(pl.col("time").is_not_null() & ~pl.col("code").str.starts_with("TIMELINE//DELTA")))
    j = ev.join(ctx, on="subject_id", how="inner").filter(pl.col("time") < pl.col("prediction_time"))
    j = j.sort(["ctx", "time"], descending=[False, True]).with_columns(k=pl.int_range(pl.len()).over("ctx"))
    return j.group_by("ctx").agg(
        n_events=pl.len(),
        # time spans ignore MEDS_BIRTH and TIMELINE//START (both sit at birth: "days of history" would be age)
        first_time=pl.col("time").filter(~pl.col("code").is_in(["MEDS_BIRTH", "TIMELINE//START"])).min(),
        cut_time=pl.col("time").filter((pl.col("k") < MAX_EVENTS) & (~pl.col("code").is_in(["MEDS_BIRTH", "TIMELINE//START"]))).min(),
        prediction_time=pl.col("prediction_time").first(),
    )


def coverage(events_dir: Path, ctx: pl.DataFrame, workers: int) -> pl.DataFrame:
    shards = sorted(events_dir.glob("*.parquet"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        out = pl.concat(list(ex.map(shard_span, [(fp, ctx) for fp in shards])), how="vertical")
    days = lambda c: (pl.col("prediction_time") - pl.col(c)).dt.total_seconds() / 86400.0  # noqa: E731
    return out.select("ctx", "n_events", seen_days=days("cut_time"), history_days=days("first_time"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--events-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    W = a.work
    codes = pl.read_parquet(a.codes).sort("pp")
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # rows + the three models' scores
    rows = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    n_rows = rows.height
    eq = pl.read_parquet(W / "eq_rows.parquet")
    rows = rows.join(eq.drop([c for c in eq.columns if c.startswith("y_")] + ["subject_id", "prediction_time"]),
                     on=["_source_shard", "_source_row"], how="left")
    for sfx, name in (("", "xgb_all"), ("_last256", "xgb_256")):
        xg = pl.read_parquet(W / f"xgb_pred{sfx}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
        rows = rows.join(xg.rename({c: f"{name}_{c}" for c in xg.columns if c != "row_id"}), on="row_id", how="left")
    ctx = pl.read_parquet(W / "feats_held_out_contexts.parquet")
    rows = rows.join(ctx, on=["subject_id", "prediction_time"], how="left").sort("row_id")
    assert rows.height == n_rows and rows["ctx"].null_count() == 0

    # A. coverage
    cov = coverage(a.events_dir, ctx, a.workers)
    rows = rows.join(cov, on="ctx", how="left").with_columns(pl.col("n_events").fill_null(0))
    grp = np.full(n_rows, -1)
    ne = rows["n_events"].to_numpy()
    for i, (_, lo, hi) in enumerate(LEN_GROUPS):
        grp[(ne >= lo) & (ne <= hi)] = i
    assert (grp >= 0).all()
    cov_lines = ["## A. How much of the history do the last 256 events cover?", "",
                 f"{n_rows:,} held-out rows (30-day horizon), {rows['subject_id'].n_unique():,} patients.", "",
                 "| events before the prediction time | share of rows | median days seen in 256 events | median days of history |",
                 "|---|---|---|---|"]
    for i, (lab, _, _) in enumerate(LEN_GROUPS):
        r = rows.filter(pl.Series(grp == i))
        cov_lines.append(f"| {lab} | {r.height / n_rows:.1%} | {r['seen_days'].median():.1f} | {r['history_days'].median():.0f} |")
    q = np.quantile(ne, [0.25, 0.5, 0.75])
    cov_lines += ["", f"Events before the prediction time: quartiles {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f}. "
                  f"A window of 512 would hold the whole history for {(ne <= 512).mean():.1%} of the rows, "
                  f"1024 for {(ne <= 1024).mean():.1%}, 2048 for {(ne <= 2048).mean():.1%}.", ""]

    # B. per length group, per code, the three models (paired patient bootstrap)
    _, g = np.unique(rows["subject_id"].to_numpy(), return_inverse=True)
    n_g = g.max() + 1
    rng = np.random.default_rng(a.seed)
    boots = [np.ones(n_rows)] + [np.bincount(rng.integers(0, n_g, n_g), minlength=n_g)[g].astype(float)
                                 for _ in range(a.n_boot)]
    masks = [(grp == i).astype(float) for i in range(len(LEN_GROUPS))]
    res = {}  # (vi, group) -> {model: (1+B, 2) auroc, auprc}
    per = []
    for vi, code in codes.select("vocab_index", "code").iter_rows():
        y = rows[f"y_{vi}"].to_numpy()
        rk = {"eq": Ranked(rows[f"logit_{vi}"].to_numpy(), y),
              "xgb_all": Ranked(rows[f"xgb_all_{vi}"].to_numpy(), y),
              "xgb_256": Ranked(rows[f"xgb_256_{vi}"].to_numpy(), y)}
        for gi, m in enumerate(masks):
            npos = int((y * m).sum())
            if npos < 10:
                continue
            res[(vi, gi)] = {k: np.array([r.metrics(w * m)[:2] for w in boots]) for k, r in rk.items()}
            d = res[(vi, gi)]
            per.append({"code": code, "group": LEN_GROUPS[gi][0], "n_pos": npos,
                        **{f"{k}_auprc": d[k][0, 1] for k in MODELS}, **{f"{k}_auroc": d[k][0, 0] for k in MODELS}})
        print(f"{code} done", flush=True)
    per = pl.DataFrame(per)
    per.write_csv(f"{a.out_prefix}.per_code_group.csv")

    def ci(x):
        lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
        return f"{x[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    b_lines = ["## B. What the cut-off history is worth, by history length", "",
               "Mean over the diagnoses with ≥10 positives in the group. Δ with a 95% CI from a paired patient "
               f"bootstrap ({a.n_boot} resamples). In `<=256` both XGBoost models see the same events: control.", "",
               "| events before prediction | codes | positives | AUPRC EQ / XGB-256 / XGB-all | XGB-all − XGB-256 | XGB-256 − EQ | AUROC EQ / XGB-256 / XGB-all |",
               "|---|---|---|---|---|---|---|"]
    for gi, (lab, _, _) in enumerate(LEN_GROUPS):
        sel = [v for (vi, gg), v in res.items() if gg == gi]
        if not sel:
            continue
        mean = {k: np.nanmean(np.stack([s[k] for s in sel]), 0) for k in MODELS}  # (1+B, 2)
        npos = int(per.filter(pl.col("group") == lab)["n_pos"].sum())
        b_lines.append(
            f"| {lab} | {len(sel)} | {npos:,} | {mean['eq'][0, 1]:.3f} / {mean['xgb_256'][0, 1]:.3f} / {mean['xgb_all'][0, 1]:.3f} | "
            f"{ci(mean['xgb_all'][:, 1] - mean['xgb_256'][:, 1])} | {ci(mean['xgb_256'][:, 1] - mean['eq'][:, 1])} | "
            f"{mean['eq'][0, 0]:.3f} / {mean['xgb_256'][0, 0]:.3f} / {mean['xgb_all'][0, 0]:.3f} |")
    b_lines.append("")

    # C. hidden diagnoses of the same ICD family
    fams = {vi: icd_family(c) for vi, c in codes.select("vocab_index", "code").iter_rows()}
    fam_set = sorted(set(fams.values()))

    def fam_presence(path: Path) -> pl.DataFrame:
        f = (pl.scan_parquet(path).filter(pl.col("feature").str.starts_with("DIAGNOSIS//ICD//")
                                          & pl.col("feature").str.ends_with("@all"))
             .select("ctx", code=pl.col("feature").str.strip_suffix("@all")).collect())
        f = f.with_columns(fam=pl.col("code").str.strip_prefix("DIAGNOSIS//ICD//").str.extract(r"^(\d+//.{3})", 1))
        return f.filter(pl.col("fam").is_in(fam_set)).select("ctx", "fam", "code").unique()

    full = fam_presence(W / "feats_held_out.parquet")
    c256 = pl.read_parquet(W / "feats_last256_held_out_contexts.parquet").rename({"ctx": "ctx256"})
    last = fam_presence(W / "feats_last256_held_out.parquet").rename({"ctx": "ctx256"}).join(
        c256, on="ctx256").join(ctx, on=["subject_id", "prediction_time"]).select("ctx", "fam", "code")
    c_rows = []
    rctx = rows["ctx"]
    for vi, code in codes.select("vocab_index", "code").iter_rows():
        fam = fams[vi]
        y = rows[f"y_{vi}"].to_numpy().astype(bool)
        vis = rctx.is_in(last.filter(pl.col("fam") == fam)["ctx"].unique().implode()).to_numpy()
        anyf = rctx.is_in(full.filter(pl.col("fam") == fam)["ctx"].unique().implode()).to_numpy()
        same_any = rctx.is_in(full.filter(pl.col("code") == code)["ctx"].unique().implode()).to_numpy()
        same_vis = rctx.is_in(last.filter(pl.col("code") == code)["ctx"].unique().implode()).to_numpy()
        old = anyf & ~vis
        c_rows.append({
            "code": code, "family": fam, "n_pos": int(y.sum()),
            "pos_visible": vis[y].mean(), "pos_only_old": old[y].mean(), "pos_none": (~anyf)[y].mean(),
            "neg_visible": vis[~y].mean(), "neg_only_old": old[~y].mean(),
            "pos_same_only_old": (same_any & ~same_vis)[y].mean(),
        })
    cdf = pl.DataFrame(c_rows).join(codes.select("code", "rarity_bin"), on="code").sort("pos_only_old", descending=True)
    cdf.write_csv(f"{a.out_prefix}.hidden_dx.csv")
    wmean = lambda col: float((cdf[col] * cdf["n_pos"]).sum() / cdf["n_pos"].sum())  # noqa: E731
    c_lines = ["## C. Is a diagnosis of the same ICD family in the record, and where?", "",
               "Per positive (diagnosis given within 30 days): a code of the same ICD family (first 3 characters, "
               "same ICD version) inside the last 256 events (EQ sees it), only before them (EQ does not), or nowhere. "
               "Negatives: the same for the rows without the diagnosis.", "",
               f"Over all positives: visible {wmean('pos_visible'):.1%}, only in the cut-off history "
               f"{wmean('pos_only_old'):.1%}, the exact same code only in the cut-off history {wmean('pos_same_only_old'):.1%}.", "",
               "| code | bin | positives | pos: in 256 | pos: only before | pos: none | neg: in 256 | neg: only before | same code only before (pos) |",
               "|---|---|---|---|---|---|---|---|---|"]
    for r in cdf.iter_rows(named=True):
        c_lines.append(f"| {r['code'].replace('DIAGNOSIS//ICD//', '')} | {r['rarity_bin']} | {r['n_pos']:,} | "
                       f"{r['pos_visible']:.1%} | {r['pos_only_old']:.1%} | {r['pos_none']:.1%} | "
                       f"{r['neg_visible']:.1%} | {r['neg_only_old']:.1%} | {r['pos_same_only_old']:.1%} |")

    text = ["# History lost beyond the last 256 events", ""] + cov_lines + b_lines + c_lines
    Path(f"{a.out_prefix}.md").write_text("\n".join(text) + "\n")
    print("\n".join(cov_lines + b_lines + c_lines[:7]))


if __name__ == "__main__":
    main()
