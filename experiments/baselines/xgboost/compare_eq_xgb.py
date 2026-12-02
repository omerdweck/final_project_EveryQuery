"""EveryQuery vs. XGBoost on the same held-out rows of each Table 7 task (paired comparison).

    python compare_eq_xgb.py --eq EQ_RUN/eval_table7_in_icu/predictions.parquet \
        --xgb WORK/predictions.parquet --out-prefix results/eq_vs_xgb [--n-boot 1000]

Per task (EveryQuery's TASK_KEY): AUROC, AUPRC, precision in the top 1% / 5%, Brier score and calibration
slope / intercept for both models, and ΔAUROC = EQ − XGB with a 95% interval from a *patient-clustered*
paired bootstrap (subjects resampled with replacement, both models scored on the same draw), as in the
review's evaluation protocol (Section 7.3). A task is flagged ``eq_below_xgb`` when the whole interval is
below 0, which is the review's definition of a weak event (Section 5, H1), together with prevalence < 1%.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

KEY = ["queries", "durations", "start_durations", "start_events", "bound_events", "forced_answers", "prior_answers"]
JOIN = ["subject_id", "prediction_time", "_key"]


def with_key(df: pl.DataFrame) -> pl.DataFrame:
    n = pl.col("queries").list.len()
    df = df.with_columns(pl.col("answers").list.head(n - 1).alias("prior_answers"))
    return df.with_columns(pl.struct(KEY).map_elements(lambda r: json.dumps(r, sort_keys=True, default=str),
                                                       return_dtype=pl.Utf8).alias("_key"))


def precision_at(y: np.ndarray, p: np.ndarray, frac: float) -> float:
    k = max(1, int(round(frac * len(y))))
    return float(y[np.argsort(-p, kind="stable")[:k]].mean())


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(slope, intercept-in-the-large) of the logistic recalibration of y on logit(p) (Newton)."""
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    beta = np.array([0.0, 1.0])  # slope fit: y ~ a + b z
    Z = np.column_stack([np.ones_like(z), z])
    for _ in range(50):
        m = 1 / (1 + np.exp(-(Z @ beta)))
        g = Z.T @ (y - m)
        H = Z.T @ (Z * (m * (1 - m))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    a = 0.0  # intercept with z as an offset
    for _ in range(50):
        m = 1 / (1 + np.exp(-(a + z)))
        step = (y - m).sum() / max((m * (1 - m)).sum(), 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(beta[1]), float(a)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    slope, inter = calibration(y, p)
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "p_at_1pct": precision_at(y, p, 0.01), "p_at_5pct": precision_at(y, p, 0.05),
            "brier": float(np.mean((p - y) ** 2)), "cal_slope": slope, "cal_intercept": inter}


def clustered_delta(sid: np.ndarray, y: np.ndarray, pe: np.ndarray, px: np.ndarray, n_boot: int,
                    rng: np.random.Generator) -> tuple[float, float]:
    subj, inv = np.unique(sid, return_inverse=True)
    rows_of = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(subj), len(subj))])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, pe[idx]) - roc_auc_score(yy, px[idx]))
    return (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if d else (float("nan"), float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq", type=Path, required=True)
    ap.add_argument("--xgb", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eq = with_key(pl.read_parquet(a.eq)).select(*JOIN, "target_code", "label", pl.col("durations").list.last().alias("horizon_days"),
        pl.col("bound_events").list.last().alias("bound_event"), pl.col("prob").alias("p_eq"))
    xg = with_key(pl.read_parquet(a.xgb)).select(*JOIN, pl.col("prob").alias("p_xgb"))
    j = eq.join(xg, on=JOIN, how="inner")
    print(f"EQ rows {eq.height:,}, XGB rows {xg.height:,}, paired {j.height:,}")
    rng = np.random.default_rng(a.seed)
    out = []
    for (key,), g in j.group_by("_key", maintain_order=True):
        y = g["label"].cast(pl.Int8).to_numpy()
        if y.min() == y.max():
            continue
        pe, px = g["p_eq"].to_numpy(), g["p_xgb"].to_numpy()
        me, mx = metrics(y, pe), metrics(y, px)
        lo, hi = clustered_delta(g["subject_id"].to_numpy(), y, pe, px, a.n_boot, rng)
        out.append({"target_code": g["target_code"][0], "horizon_days": g["horizon_days"][0],
                    "bound_event": g["bound_event"][0], "task_key": key, "n_rows": len(y),
                    "n_subjects": g["subject_id"].n_unique(), "prevalence": float(y.mean()),
                    **{f"eq_{k}": v for k, v in me.items()}, **{f"xgb_{k}": v for k, v in mx.items()},
                    "delta_auroc": me["auroc"] - mx["auroc"], "delta_ci_lo": lo, "delta_ci_hi": hi,
                    "eq_below_xgb": bool(hi < 0), "eq_above_xgb": bool(lo > 0), "prevalence_below_1pct": bool(y.mean() < 0.01)})
    res = pl.DataFrame(out).sort("delta_auroc")
    res = res.with_columns((pl.col("eq_below_xgb") | pl.col("prevalence_below_1pct")).alias("weak_event"))
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    res.write_parquet(a.out_prefix.with_suffix(".parquet"))
    res.drop("task_key").write_csv(a.out_prefix.with_suffix(".csv"))
    lines = [f"# EveryQuery (Arm 0) vs. XGBoost, Table 7 in_icu, {res.height} tasks", "",
             f"- mean AUROC: EQ {res['eq_auroc'].mean():.4f}, XGB {res['xgb_auroc'].mean():.4f}",
             f"- EQ significantly below XGB on {int(res['eq_below_xgb'].sum())} tasks, above on "
             f"{int(res['eq_above_xgb'].sum())} (95% patient-clustered paired bootstrap, {a.n_boot} resamples)",
             f"- weak events (below XGB or prevalence < 1%): {int(res['weak_event'].sum())}", "",
             "| task | prev | EQ AUROC | XGB AUROC | Δ [95% CI] | EQ Brier | XGB Brier | EQ slope | XGB slope |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res.iter_rows(named=True):
        hz = r["bound_event"] if r["horizon_days"] is None or r["horizon_days"] < 0 else f"{r['horizon_days']:g}d"
        lines.append(f"| {r['target_code']} ({hz}) | {r['prevalence']:.3f} | {r['eq_auroc']:.3f} | {r['xgb_auroc']:.3f} | "
                     f"{r['delta_auroc']:+.3f} [{r['delta_ci_lo']:+.3f}, {r['delta_ci_hi']:+.3f}] | "
                     f"{r['eq_brier']:.4f} | {r['xgb_brier']:.4f} | {r['eq_cal_slope']:.2f} | {r['xgb_cal_slope']:.2f} |")
    a.out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:5]))


if __name__ == "__main__":
    main()
