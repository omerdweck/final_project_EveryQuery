"""Are EQ's top-ranked "false positives" patients who get the diagnosis a bit later?

For each of the 40 diagnoses, on the held-out panel rows at 30 days (EQ's scores from the dump): the negatives
(no diagnosis within 30 days) that EQ ranks highest, compared with all negatives, by when the diagnosis
first appears after the prediction time: 31-90 days, 91-365 days, or not within a year. If many top-ranked
negatives get it soon after the window, part of the weak top of the list is the hard 30-day cut, not a
failure to recognise the patient.

    python near_miss.py --work WORK --codes codes.parquet --events-dir EVENTS/data/held_out \
        --out-prefix ../results/near_miss
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

TOPS = (0.01, 0.05)
DAY = 86400.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--events-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--max-codes", type=int, default=0, help="probe: only the first N codes")
    a = ap.parse_args()
    codes = pl.read_parquet(a.codes).sort("pp")
    if a.max_codes:
        codes = codes.head(a.max_codes)
    names = codes["code"].to_list()
    rows = pl.read_parquet(a.work / "eq_rows.parquet",
                           columns=["subject_id", "prediction_time"]
                           + [f"{p}_{v}" for v in codes["vocab_index"] for p in ("logit", "y")])
    rows = rows.with_row_index("r")
    occ = (pl.scan_parquet(sorted(a.events_dir.glob("*.parquet")))
           .select("subject_id", "time", "code")
           .filter(pl.col("code").is_in(names) & pl.col("time").is_not_null())
           .unique().collect())
    out = []
    for vi, code, pbin in codes.select("vocab_index", "code", "rarity_bin").iter_rows():
        oc = occ.filter(pl.col("code") == code).select("subject_id", "time")
        nxt = (rows.select("r", "subject_id", "prediction_time").join(oc, on="subject_id", how="inner")
               .filter(pl.col("time") > pl.col("prediction_time"))
               .group_by("r").agg(((pl.col("time") - pl.col("prediction_time")).dt.total_seconds().min() / DAY)
                                  .alias("days")))
        days = np.full(rows.height, np.inf)
        days[nxt["r"].to_numpy()] = nxt["days"].to_numpy()
        y = rows[f"y_{vi}"].to_numpy().astype(bool)
        s = rows[f"logit_{vi}"].to_numpy()
        rank = np.empty(len(s), dtype=np.int64)
        rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
        neg = ~y
        rec = {"code": code, "rarity_bin": pbin, "n_rows": len(y), "n_pos": int(y.sum()),
               # consistency: negatives whose next occurrence falls inside the 30-day window (should be ~0)
               "neg_occ_within_30d": float((days[neg] <= 30).mean()),
               "all_neg_31_90": float(((days > 30) & (days <= 90))[neg].mean()),
               "all_neg_91_365": float(((days > 90) & (days <= 365))[neg].mean())}
        for t in TOPS:
            top = rank < int(t * len(s))
            tn = top & neg
            k = f"top{int(t * 100)}"
            rec[f"{k}_precision"] = float(y[top].mean())
            rec[f"{k}_neg_31_90"] = float(((days > 30) & (days <= 90))[tn].mean())
            rec[f"{k}_neg_91_365"] = float(((days > 90) & (days <= 365))[tn].mean())
            # precision if "within 90 days" / "within a year" counted as a hit
            rec[f"{k}_precision_90d"] = float((y | (days <= 90))[top].mean())
            rec[f"{k}_precision_365d"] = float((y | (days <= 365))[top].mean())
        out.append(rec)
        print(f"{code} done", flush=True)
    df = pl.DataFrame(out)
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(f"{a.out_prefix}.per_code.csv")

    pct = lambda v: f"{v:.1%}"  # noqa: E731
    lines = ["# Near misses: do EQ's top-ranked negatives get the diagnosis soon after the 30-day window?", "",
             f"Held-out panel rows at 30 days ({rows.height:,} rows), EQ scores. A negative = no diagnosis within 30 "
             "days. Means over the diagnoses of the bin. Consistency check (negatives with an occurrence inside "
             f"30 days): max {df['neg_occ_within_30d'].max():.2%}.", "",
             "| bin | codes | top-1% negatives: dx in 31–90 d / 91–365 d | all negatives: 31–90 d / 91–365 d | "
             "precision top 1%: as scored / counting ≤90 d / counting ≤365 d | precision top 5%: as scored / ≤90 d / ≤365 d |",
             "|---|---|---|---|---|---|"]
    for b in ["<1%", "1-5%", ">=5%", "all"]:
        d = df if b == "all" else df.filter(pl.col("rarity_bin") == b)
        if not d.height:
            continue
        m = {c: d[c].mean() for c in d.columns if c not in ("code", "rarity_bin")}
        lines.append(f"| {b} | {d.height} | {pct(m['top1_neg_31_90'])} / {pct(m['top1_neg_91_365'])} | "
                     f"{pct(m['all_neg_31_90'])} / {pct(m['all_neg_91_365'])} | "
                     f"{pct(m['top1_precision'])} / {pct(m['top1_precision_90d'])} / {pct(m['top1_precision_365d'])} | "
                     f"{pct(m['top5_precision'])} / {pct(m['top5_precision_90d'])} / {pct(m['top5_precision_365d'])} |")
    lines += ["", "| code | bin | n+ | top-1% neg: 31–90 / 91–365 d | all neg: 31–90 / 91–365 d | precision top 1%: scored / ≤365 d |",
              "|---|---|---|---|---|---|"]
    for r in df.sort("rarity_bin", "code").iter_rows(named=True):
        lines.append(f"| {r['code'].replace('DIAGNOSIS//ICD//', '')} | {r['rarity_bin']} | {r['n_pos']:,} | "
                     f"{pct(r['top1_neg_31_90'])} / {pct(r['top1_neg_91_365'])} | "
                     f"{pct(r['all_neg_31_90'])} / {pct(r['all_neg_91_365'])} | "
                     f"{pct(r['top1_precision'])} / {pct(r['top1_precision_365d'])} |")
    Path(f"{a.out_prefix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    main()
