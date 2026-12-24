"""Common lab codes: XGBoost (last 256 events, EQ's input) vs EQ, at the 1-day horizon.

XGBoost is scored on a random subsample of the held-out panel rows at that horizon; EQ's numbers are its
held-out panel metrics on all of those rows (rarity analysis 01's task table). Same panel, same labels, but
not the same row subset, so no paired CI: a ceiling check, not a paired test. AUROC SE: Hanley-McNeil.

    python lab_compare.py --work WORK --codes codes.parquet --suffix _last256 --horizon 1 --out-prefix OUT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import Ranked  # noqa: E402

TT = Path(__file__).resolve().parents[2] / "01_rarity_errors" / "results" / "task_table.held_out.parquet"


def hanley_se(a: float, npos: int, nneg: int) -> float:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a)) / (npos * nneg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--suffix", default="_last256")
    ap.add_argument("--horizon", type=float, default=1.0)
    ap.add_argument("--out-prefix", type=Path, required=True)
    a = ap.parse_args()
    codes = pl.read_parquet(a.codes)
    rows = pl.read_parquet(a.work / "rows_held_out.parquet").sort("row_id")
    xg = pl.read_parquet(a.work / f"xgb_pred{a.suffix}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
    rows = rows.join(xg.rename({c: f"x_{c}" for c in xg.columns if c != "row_id"}), on="row_id", how="left")
    eq = pl.read_parquet(TT).filter(pl.col("horizon_days") == a.horizon).select(
        "vocab_index", pl.col("auroc").alias("eq_auroc"), pl.col("auprc").alias("eq_auprc"),
        pl.col("prevalence").alias("eq_prev"), pl.col("n_pos").alias("eq_n_pos"))
    out = []
    w = np.ones(rows.height)
    for vi, code, b, tun in codes.select("vocab_index", "code", "rarity_bin", "tuning_eq_auroc").iter_rows():
        if f"x_{vi}" not in rows.columns:
            continue
        y = rows[f"y_{vi}"].to_numpy()
        au, ap_, _ = Ranked(rows[f"x_{vi}"].to_numpy(), y).metrics(w)
        npos = int(y.sum())
        out.append({"vocab_index": vi, "code": code, "group": b, "tuning_eq_auroc": tun, "n_pos": npos,
                    "prev": float(y.mean()), "xgb_auroc": au, "xgb_auroc_se": hanley_se(au, npos, len(y) - npos),
                    "xgb_auprc": ap_})
    df = pl.DataFrame(out).join(eq, on="vocab_index", how="left").with_columns(
        d_auroc=pl.col("xgb_auroc") - pl.col("eq_auroc"), d_auprc=pl.col("xgb_auprc") - pl.col("eq_auprc"))
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(f"{a.out_prefix}.per_code.csv")
    lines = [f"# Common lab codes at {a.horizon:g} day: XGBoost ({a.suffix or 'whole history'}) vs EQ", "",
             f"XGBoost on {rows.height:,} held-out panel rows; EQ = its held-out panel metrics on all rows at this "
             "horizon (same panel and labels, not the same row subset; unpaired). `weak` = lowest EQ-AUROC third on "
             "tuning.", "",
             "| group | codes | AUROC EQ / XGB | ΔAUROC (XGB − EQ) | codes XGB better by > 2 SE | AUPRC EQ / XGB |",
             "|---|---|---|---|---|---|"]
    for g in ["weak", "rest", "all"]:
        d = df if g == "all" else df.filter(pl.col("group") == g)
        better = int((d["d_auroc"] > 2 * d["xgb_auroc_se"]).sum())
        worse = int((d["d_auroc"] < -2 * d["xgb_auroc_se"]).sum())
        lines.append(f"| {g} | {d.height} | {d['eq_auroc'].mean():.3f} / {d['xgb_auroc'].mean():.3f} | "
                     f"{d['d_auroc'].mean():+.3f} | {better} better / {worse} worse | "
                     f"{d['eq_auprc'].mean():.3f} / {d['xgb_auprc'].mean():.3f} |")
    lines += ["", "| code | group | prevalence | n+ (XGB rows) | AUROC EQ / XGB | AUPRC EQ / XGB |", "|---|---|---|---|---|---|"]
    for r in df.sort("eq_auroc").iter_rows(named=True):
        lines.append(f"| {r['code'].replace('LAB//', '')} | {r['group']} | {r['prev']:.1%} | {r['n_pos']:,} | "
                     f"{r['eq_auroc']:.3f} / {r['xgb_auroc']:.3f} | {r['eq_auprc']:.3f} / {r['xgb_auprc']:.3f} |")
    Path(f"{a.out_prefix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
