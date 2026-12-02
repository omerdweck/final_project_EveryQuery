"""Task-specific XGBoost baselines for the 38 Table 7 tasks: train on train, early-stop on tuning, score
held-out. Writes a predictions parquet in EveryQuery's format, so ``EQ_evaluate_multitask`` computes the
metrics exactly as for the foundation model, on the very same held-out rows.

    python train_eval.py --work DIR --heldout-grid GRID_DIR/eval/held_out [--n-jobs 32]

``DIR`` holds (from xgb.sbatch): ``grid_{train,tuning}/eval/{split}/*.parquet`` (the same 38 designed
tasks labeled on the train / tuning ICU-24h cohorts) and ``feats_{train,tuning,held_out}.parquet``.

A task is EveryQuery's TASK_KEY: the window spec, ``forced_answers`` and ``prior_answers``
(``answers[:-1]``). One model per task, no class re-weighting (probabilities stay on the natural scale;
see Andersen et al., 2026). The feature vocabulary is fitted on train only: features present in at least
``--min-feature-contexts`` train contexts.

Outputs in DIR: ``predictions.parquet``, ``models/<task>.json``, ``tasks.parquet`` (per task: train /
tuning sizes, best iteration, tuning AUROC) and ``shap_top.parquet`` (top features by mean |TreeSHAP| on
1,000 held-out rows per task, for the interpretability comparison).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import roc_auc_score

SPEC = ["queries", "durations", "start_durations", "start_events", "bound_events"]
KEY = [*SPEC, "forced_answers", "prior_answers"]


def read_grid(d: Path) -> pl.DataFrame:
    g = pl.concat([pl.read_parquet(p) for p in sorted(d.glob("*.parquet"))], how="diagonal_relaxed")
    n = pl.col("queries").list.len()
    if "start_durations" not in g.columns:  # designed grids without start windows: start at prediction time
        g = g.with_columns(pl.col("queries").list.eval(pl.lit(0.0, pl.Float32)).alias("start_durations"))
    if "start_events" not in g.columns:
        g = g.with_columns(pl.col("queries").list.eval(pl.lit(None, pl.Utf8)).alias("start_events"))
    g = g.with_columns(
        pl.col("answers").list.head(n - 1).alias("prior_answers"),
        pl.col("answers").list.last().alias("label"),
        pl.col("queries").list.last().alias("target_code"),
    )
    keyj = pl.struct(KEY).map_elements(lambda r: json.dumps(r, sort_keys=True, default=str), return_dtype=pl.Utf8)
    return g.with_columns(keyj.alias("_key"))


def load_matrix(work: Path, split: str, vocab: dict[str, int] | None):
    f = pl.read_parquet(work / f"feats_{split}.parquet")
    ctx = pl.read_parquet(work / f"feats_{split}_contexts.parquet")
    if vocab is None:
        return f, ctx
    f = f.with_columns(pl.col("feature").replace_strict(vocab, default=-1, return_dtype=pl.Int64).alias("_j")).filter(
        pl.col("_j") >= 0)
    X = sp.csr_matrix((f["value"].to_numpy(), (f["ctx"].to_numpy(), f["_j"].to_numpy())),
                      shape=(ctx.height, len(vocab)), dtype=np.float32)
    return X, ctx


def rows_for(grid: pl.DataFrame, ctx: pl.DataFrame) -> pl.DataFrame:
    return grid.join(ctx, on=["subject_id", "prediction_time"], how="inner")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--heldout-grid", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--min-feature-contexts", type=int, default=20)
    ap.add_argument("--min-train-positives", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shap-rows", type=int, default=1000, help="held-out rows per task for TreeSHAP")
    ap.add_argument("--n-estimators", type=int, default=2000, help="upper bound; early stopping on tuning AUROC")
    a = ap.parse_args()
    W = a.work
    t0 = time.time()
    (W / "models").mkdir(parents=True, exist_ok=True)

    f_train, _ = load_matrix(W, "train", None)
    df = f_train.group_by("feature").len().filter(pl.col("len") >= a.min_feature_contexts).sort("feature")
    vocab = {f: i for i, f in enumerate(df["feature"].to_list())}
    names = np.array(df["feature"].to_list())
    del f_train
    print(f"feature vocabulary (train, >= {a.min_feature_contexts} contexts): {len(vocab):,}")
    X = {}
    C = {}
    for s in ("train", "tuning", "held_out"):
        X[s], C[s] = load_matrix(W, s, vocab)
    G = {"train": read_grid(W / "grid_train" / "eval" / "train"),
         "tuning": read_grid(W / "grid_tuning" / "eval" / "tuning"),
         "held_out": read_grid(a.heldout_grid)}
    R = {s: rows_for(G[s], C[s]) for s in G}
    print(f"[{time.time() - t0:.0f}s] loaded: " + ", ".join(f"{s} {R[s].height:,} rows / {X[s].shape[0]:,} contexts" for s in R),
          flush=True)
    assert R["held_out"].height == G["held_out"].height, "held-out rows without features"

    tasks = R["held_out"].group_by("_key").agg(pl.len().alias("n_test"), pl.col("label").sum().alias("pos_test"),
                                               pl.col("target_code").first()).sort("_key")
    preds, info, shap_rows = [], [], []
    for key, n_test, pos_test, target in tasks.iter_rows():
        tid = hashlib.sha1(key.encode()).hexdigest()[:10]
        tr = R["train"].filter(pl.col("_key") == key)
        tu = R["tuning"].filter(pl.col("_key") == key)
        te = R["held_out"].filter(pl.col("_key") == key)
        row = {"task_id": tid, "_key": key, "target_code": target, "n_train": tr.height,
               "pos_train": int(tr["label"].sum()), "n_tuning": tu.height, "pos_tuning": int(tu["label"].sum()),
               "n_test": n_test, "pos_test": pos_test, "best_iteration": None, "tuning_auroc": None, "status": "ok"}
        ytr = tr["label"].cast(pl.Int8).to_numpy()
        if row["pos_train"] < a.min_train_positives or row["pos_train"] == tr.height:
            row["status"] = "too_few_train_positives"
            info.append(row)
            print(f"skip {tid} {target}: {row['pos_train']} train positives")
            continue
        ytu = tu["label"].cast(pl.Int8).to_numpy()
        has_tu = tu.height > 0 and 0 < ytu.sum() < tu.height
        Xtr = X["train"][tr["ctx"].to_numpy()]
        # Native API: quantile matrix for training; the tuning set as a plain DMatrix (as a ref-quantised
        # QuantileDMatrix, per-iteration evaluation over ~28k sparse columns is ~50x slower).
        dtr = xgb.QuantileDMatrix(Xtr, label=ytr, nthread=a.n_jobs)
        dtu = (xgb.DMatrix(X["tuning"][tu["ctx"].to_numpy()], label=ytu, nthread=a.n_jobs) if has_tu
               else xgb.DMatrix(Xtr, label=ytr, nthread=a.n_jobs))
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "eta": 0.05,
                  "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.5,
                  "lambda": 1.0, "nthread": a.n_jobs, "seed": a.seed}
        bst = xgb.train(params, dtr, num_boost_round=a.n_estimators, evals=[(dtu, "tuning")],
                        early_stopping_rounds=100, verbose_eval=False)
        best = int(bst.best_iteration)
        rng_it = (0, best + 1)
        Xte = X["held_out"][te["ctx"].to_numpy()]
        p = bst.predict(xgb.DMatrix(Xte, nthread=a.n_jobs), iteration_range=rng_it).astype(np.float32)
        row["best_iteration"] = best
        if has_tu:
            row["tuning_auroc"] = float(roc_auc_score(ytu, bst.predict(dtu, iteration_range=rng_it)))
        bst.save_model(str(W / "models" / f"{tid}.json"))
        preds.append(te.drop("ctx", "_key", "prior_answers").with_columns(pl.Series("prob", p)))
        # TreeSHAP on a fixed sample of held-out rows (the output is dense: rows x all features)
        sub = np.sort(np.random.default_rng(a.seed).choice(Xte.shape[0], size=min(a.shap_rows, Xte.shape[0]),
                                                           replace=False))
        contrib = bst.predict(xgb.DMatrix(Xte[sub]), pred_contribs=True, iteration_range=rng_it)[:, :-1]
        imp = np.abs(contrib).mean(0)
        top = np.argsort(-imp)[:30]
        shap_rows.append(pl.DataFrame({"task_id": tid, "target_code": target, "rank": np.arange(1, len(top) + 1),
                                       "feature": names[top], "mean_abs_shap": imp[top].astype(np.float64)}))
        info.append(row)
        print(f"[{time.time() - t0:.0f}s] {tid} {target:45s} train {tr.height:6d} (+{row['pos_train']:5d})  best_it {row['best_iteration']:4d}  "
              f"tuning AUROC {row['tuning_auroc'] or float('nan'):.3f}", flush=True)

    pl.concat(preds, how="vertical").write_parquet(W / "predictions.parquet")
    pl.DataFrame(info).write_parquet(W / "tasks.parquet")
    if shap_rows:
        pl.concat(shap_rows).write_parquet(W / "shap_top.parquet")
    print(f"{sum(r['status'] == 'ok' for r in info)}/{len(info)} tasks modelled -> {W / 'predictions.parquet'}")


if __name__ == "__main__":
    main()
