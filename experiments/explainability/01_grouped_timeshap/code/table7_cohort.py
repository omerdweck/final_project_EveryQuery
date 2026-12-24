"""Table 7 comparison, step 1 (XGBoost env): pick held-out rows per task and TreeSHAP them.

For each of the 38 Table 7 tasks, ``--per-class`` positive and as many negative held-out rows (one
row per patient per task, fixed seed) from the frozen ICU-24h grid that both EveryQuery and the
task-specific XGBoost models were scored on.  For those rows, per-row TreeSHAP of the
**last-256-events** XGBoost model (the one that sees EveryQuery's input), with every feature
(``CODE@24h|7d|all``) folded into the same clinical groups the TimeSHAP feature level uses
(``players.feature_key``): a group's attribution is the sum of its features' SHAP values.  Age goes
to DEMOGRAPHICS; the three event-count features have no EveryQuery counterpart and are kept apart
as ``__n_events``.

    envs/xgb/bin/python code/table7_cohort.py [--per-class 50]

Writes results/table7/cohort.parquet (one row per explained grid row, with ``sig``, the row's
identity used to find it in each model's predictions) and results/table7/xgb_shap.parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import xgboost as xgb

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / "experiments/baselines/xgboost"))
import players as pls  # noqa: E402
from train_eval import load_matrix, read_grid, rows_for  # noqa: E402

WORK = PROJECT / "data/v3.1/xgb_baseline_last256"
OUT = HERE.parent / "results" / "table7"
SIG_COLS = ["subject_id", "prediction_time", "queries", "durations", "bound_events", "forced_answers", "answers"]


def sig(df: pl.DataFrame) -> pl.Series:
    return df.select(pl.struct(SIG_COLS).map_elements(lambda r: json.dumps(r, default=str), return_dtype=pl.Utf8)
                     .alias("sig"))["sig"]


def group_of(feature: str) -> str:
    if feature == "__age_years":
        return "DEMOGRAPHICS"
    if feature.startswith("__n_events"):
        return "__n_events"
    code = feature.rsplit("@", 1)[0]
    return pls.feature_key(code, "fine")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-feature-contexts", type=int, default=20, help="as in train_eval.py")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tasks = pl.read_parquet(WORK / "tasks.parquet").filter(pl.col("status") == "ok").select("task_id", "_key")
    f_train, _ = load_matrix(WORK, "train", None)
    df = f_train.group_by("feature").len().filter(pl.col("len") >= a.min_feature_contexts).sort("feature")
    vocab = {f: i for i, f in enumerate(df["feature"].to_list())}
    names = df["feature"].to_list()
    del f_train
    X, C = load_matrix(WORK, "held_out", vocab)
    rows = rows_for(read_grid(WORK / "grid_held_out" / "eval" / "held_out"), C).join(tasks, on="_key")
    print(f"vocabulary {len(vocab):,}; held-out rows {rows.height:,}; tasks {rows['task_id'].n_unique()}")

    rng = np.random.default_rng(a.seed)
    picked = []
    for (tid,), g in rows.group_by("task_id", maintain_order=True):
        g = g.with_columns(pl.Series("_r", rng.random(g.height))).sort("_r").unique("subject_id", keep="first",
                                                                                 maintain_order=True)
        for lab in (True, False):
            picked.append(g.filter(pl.col("label") == lab).head(a.per_class))
    coh = pl.concat(picked).drop("_r").sort("task_id", "label", descending=[False, True])
    coh = coh.with_columns(sig(coh), pl.int_range(pl.len()).alias("row_id"))
    print(f"picked {coh.height} rows; positives per task: "
          f"min {coh.group_by('task_id').agg(pl.col('label').sum())['label'].min()}")

    gmap = np.array([group_of(f) for f in names], dtype=object)
    groups, ginv = np.unique(gmap, return_inverse=True)
    G = sp.csr_matrix((np.ones(len(names), dtype=np.float32), (np.arange(len(names)), ginv)),
                      shape=(len(names), len(groups)))
    out, probs = [], []
    for (tid,), g in coh.group_by("task_id", maintain_order=True):
        bst = xgb.Booster(model_file=str(WORK / "models" / f"{tid}.json"))
        best = int(bst.attr("best_iteration")) if bst.attr("best_iteration") is not None else None
        rng_it = (0, best + 1) if best is not None else (0, 0)
        Xs = X[g["ctx"].to_numpy()]
        d = xgb.DMatrix(Xs)
        contrib = bst.predict(d, pred_contribs=True, iteration_range=rng_it)  # (n, F + 1), log-odds
        prob = bst.predict(d, iteration_range=rng_it)
        per_group = np.asarray(sp.csr_matrix(contrib[:, :-1]) @ G.toarray())  # (n, groups)
        # only groups present in the row's features (a group absent from the history has SHAP ~0 but
        # can still carry "absence" credit in a tree model: keep every nonzero)
        for i, rid in enumerate(g["row_id"].to_list()):
            nz = np.flatnonzero(per_group[i] != 0)
            present = np.unique(ginv[Xs[i].indices]) if Xs[i].nnz else np.array([], dtype=int)
            keep = np.union1d(nz, present)
            out.append(pl.DataFrame({"row_id": rid, "task_id": tid, "group": groups[keep].tolist(),
                                     "shap": per_group[i, keep].astype(np.float64),
                                     "present": np.isin(keep, present)}))
        probs.append(pl.DataFrame({"row_id": g["row_id"], "xgb_prob": prob.astype(np.float64),
                                   "xgb_base": contrib[:, -1].astype(np.float64)}))
        print(f"{tid}: {g.height} rows, best_iteration {best}")
    coh = coh.join(pl.concat(probs), on="row_id")
    # the recomputed probabilities must be the ones the XGBoost evaluation scored
    ref = pl.read_parquet(WORK / "predictions.parquet")
    ref = ref.with_columns(sig(ref)).select("sig", pl.col("prob").alias("ref_prob")).unique("sig")
    chk = coh.join(ref, on="sig", how="left")
    assert chk["ref_prob"].null_count() == 0, "picked rows missing from the XGBoost predictions"
    err = float((chk["xgb_prob"] - chk["ref_prob"]).abs().max())
    print(f"max |recomputed - evaluated| XGBoost probability: {err:.2e}")
    assert err < 1e-4, err
    coh.drop("ctx").write_parquet(OUT / "cohort.parquet")
    pl.concat(out).write_parquet(OUT / "xgb_shap.parquet")
    print(f"wrote {OUT / 'cohort.parquet'} ({coh.height} rows) and xgb_shap.parquet")


if __name__ == "__main__":
    main()
