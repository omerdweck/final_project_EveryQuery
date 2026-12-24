"""One XGBoost per diagnosis on the vocab-panel rows: train on train, early-stop on tuning, score held-out.

Same features (``experiments/baselines/xgboost/build_features.py``), feature vocabulary rule and
hyper-parameters as the Table 7 XGBoost baselines (``experiments/baselines/xgboost/train_eval.py``); only the
tasks differ: "does diagnosis c occur within h days", on patient-uniform panel contexts.

    python xgb_panel.py --work WORK --codes codes.parquet [--n-jobs 32] [--suffix _last256]

Reads ``WORK/rows_{split}.parquet`` and ``WORK/feats{suffix}_{split}.parquet``; writes
``WORK/xgb_pred{suffix}.parquet`` (row_id, vocab_index, prob) and ``WORK/xgb_tasks{suffix}.parquet``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "baselines" / "xgboost"))
from train_eval import load_matrix  # noqa: E402  (the Table 7 baseline's sparse-matrix loader)

PARAMS = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "eta": 0.05,
          "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.5, "lambda": 1.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--suffix", default="", help="feature-file suffix, e.g. _last256")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--min-feature-contexts", type=int, default=20)
    ap.add_argument("--n-estimators", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W, sfx, t0 = a.work, a.suffix, time.time()
    codes = pl.read_parquet(a.codes).sort("pp")

    # load_matrix reads WORK/feats_{split}.parquet: point it at the suffixed files through a view dir
    view = W / f"_view{sfx or '_all'}"
    view.mkdir(exist_ok=True)
    for s in ("train", "tuning", "held_out"):
        for kind in ("", "_contexts"):
            dst = view / f"feats_{s}{kind}.parquet"
            dst.unlink(missing_ok=True)
            dst.symlink_to(W / f"feats{sfx}_{s}{kind}.parquet")

    f_train, _ = load_matrix(view, "train", None)
    df = f_train.group_by("feature").len().filter(pl.col("len") >= a.min_feature_contexts).sort("feature")
    vocab = {f: i for i, f in enumerate(df["feature"].to_list())}
    del f_train
    X, R = {}, {}
    for s in ("train", "tuning", "held_out"):
        Xs, ctx = load_matrix(view, s, vocab)
        rows = pl.read_parquet(W / f"rows_{s}.parquet").join(ctx, on=["subject_id", "prediction_time"], how="inner")
        assert rows.height == pl.read_parquet(W / f"rows_{s}.parquet").height, f"{s}: rows without features"
        R[s] = rows.sort("row_id")
        X[s] = Xs[R[s]["ctx"].to_numpy()]
    print(f"[{time.time() - t0:.0f}s] features {len(vocab):,}; rows " +
          ", ".join(f"{s} {R[s].height:,}" for s in R), flush=True)
    dtr_X = X["train"]
    dte = xgb.DMatrix(X["held_out"], nthread=a.n_jobs)
    preds, info = [], []
    for vi, code in codes.select("vocab_index", "code").iter_rows():
        ytr = R["train"][f"y_{vi}"].cast(pl.Int8).to_numpy()
        ytu = R["tuning"][f"y_{vi}"].cast(pl.Int8).to_numpy()
        row = {"vocab_index": vi, "code": code, "pos_train": int(ytr.sum()), "pos_tuning": int(ytu.sum()),
               "pos_test": int(R["held_out"][f"y_{vi}"].sum()), "best_iteration": None, "tuning_auroc": None}
        if row["pos_train"] < 10 or row["pos_tuning"] < 1:
            print(f"skip {code}: {row['pos_train']} train / {row['pos_tuning']} tuning positives")
            info.append(row)
            continue
        dtr = xgb.QuantileDMatrix(dtr_X, label=ytr, nthread=a.n_jobs)
        dtu = xgb.DMatrix(X["tuning"], label=ytu, nthread=a.n_jobs)
        bst = xgb.train({**PARAMS, "nthread": a.n_jobs, "seed": a.seed}, dtr, num_boost_round=a.n_estimators,
                        evals=[(dtu, "tuning")], early_stopping_rounds=100, verbose_eval=False)
        it = (0, int(bst.best_iteration) + 1)
        row["best_iteration"] = int(bst.best_iteration)
        row["tuning_auroc"] = float(roc_auc_score(ytu, bst.predict(dtu, iteration_range=it)))
        p = bst.predict(dte, iteration_range=it).astype(np.float32)
        preds.append(pl.DataFrame({"row_id": R["held_out"]["row_id"], "vocab_index": vi, "prob": p}))
        info.append(row)
        print(f"[{time.time() - t0:.0f}s] {code:32s} +{row['pos_train']:5d} train  best_it {row['best_iteration']:4d}  "
              f"tuning AUROC {row['tuning_auroc']:.3f}", flush=True)
    pl.concat(preds).write_parquet(W / f"xgb_pred{sfx}.parquet")
    pl.DataFrame(info).write_parquet(W / f"xgb_tasks{sfx}.parquet")
    print(f"{len(preds)}/{codes.height} codes modelled -> {W / f'xgb_pred{sfx}.parquet'}")


if __name__ == "__main__":
    main()
