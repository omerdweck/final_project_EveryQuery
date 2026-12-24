"""Which event type carries the whole-history gain? XGBoost on the last 256 events plus the whole-history
counts of one event type at a time (``make_hist_feats.py``), against the last 256 alone and the whole history.

Per rarity bin: mean AUPRC of every input, and ``recovered`` = (256+type − 256) / (all − 256), with a 95% CI
from a paired patient bootstrap. Per code: the same share for every type.

    python ablation_compare.py --work WORK --codes codes.parquet --groups dx lab med proc infusion other every \
        --out-prefix ../results/history_ablation [--n-boot 200]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import BIN_ORDER, Ranked  # noqa: E402

LABEL = {"dx": "diagnoses", "lab": "labs", "med": "medications", "proc": "procedures",
         "infusion": "infusions / fluids", "other": "other (admissions, transfers, DRG, vitals)",
         "every": "every type (check: ≈ whole history)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W = a.work
    models = {"eq": None, "256": "_last256", "all": "", **{g: f"_h{g}" for g in a.groups}}
    codes = pl.read_parquet(a.codes).sort("pp")
    rows = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    n = rows.height
    eq = pl.read_parquet(W / "eq_rows.parquet")
    rows = rows.join(eq.drop([c for c in eq.columns if c.startswith("y_")] + ["subject_id", "prediction_time"]),
                     on=["_source_shard", "_source_row"], how="left")
    for m, sfx in models.items():
        if sfx is None:
            continue
        xg = pl.read_parquet(W / f"xgb_pred{sfx}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
        rows = rows.join(xg.rename({c: f"m{m}_{c}" for c in xg.columns if c != "row_id"}), on="row_id", how="left")
    rows = rows.sort("row_id")
    assert rows.height == n

    _, g = np.unique(rows["subject_id"].to_numpy(), return_inverse=True)
    n_g = g.max() + 1
    rng = np.random.default_rng(a.seed)
    boots = [np.ones(n)] + [np.bincount(rng.integers(0, n_g, n_g), minlength=n_g)[g].astype(float)
                            for _ in range(a.n_boot)]
    reps, per = {}, []
    for vi, code, pbin in codes.select("vocab_index", "code", "rarity_bin").iter_rows():
        y = rows[f"y_{vi}"].to_numpy()
        col = lambda m: f"logit_{vi}" if m == "eq" else f"m{m}_{vi}"  # noqa: E731
        reps[vi] = (pbin, {m: np.array([Ranked(rows[col(m)].to_numpy(), y).metrics(w)[1] for w in boots])
                           for m in models})  # AUPRC, (1+B,)
        ap0 = {m: v[0] for m, v in reps[vi][1].items()}
        gain = ap0["all"] - ap0["256"]
        per.append({"code": code, "rarity_bin": pbin, "n_pos": int(y.sum()),
                    **{f"auprc_{m}": ap0[m] for m in models},
                    **{f"rec_{gg}": (ap0[gg] - ap0["256"]) / gain if abs(gain) > 1e-9 else np.nan for gg in a.groups}})
        print(f"{code} done", flush=True)
    per = pl.DataFrame(per)
    per.write_csv(f"{a.out_prefix}.per_code.csv")

    lines = ["# Which event type carries the whole-history gain? (XGBoost)", "",
             f"{n:,} held-out rows (30-day horizon), {n_g:,} patients, {codes.height} diagnoses. Every input = the last "
             "256 events + the whole-history counts of one event type. `recovered` = (256+type − 256) / (all − 256) "
             f"on mean AUPRC, 95% CI from a paired patient bootstrap ({a.n_boot} resamples).", "",
             "## Mean AUPRC", "",
             "| bin | codes | EQ | last 256 | " + " | ".join(f"256 + {gg}" for gg in a.groups) + " | whole history |",
             "|---|---|---|---|" + "---|" * len(a.groups) + "---|"]
    rec_lines = ["", "## Share of the whole-history gain recovered", "",
                 "| bin | gain (all − 256) | " + " | ".join(LABEL.get(gg, gg) for gg in a.groups) + " |",
                 "|---|---|" + "---|" * len(a.groups)]
    for b in BIN_ORDER + ["all"]:
        sel = [m for pb, m in reps.values() if b in (pb, "all")]
        mean = {m: np.nanmean(np.stack([s[m] for s in sel]), 0) for m in models}
        lines.append(f"| {b} | {len(sel)} | " + " | ".join(f"{mean[m][0]:.3f}" for m in ["eq", "256", *a.groups, "all"]) + " |")
        gain = mean["all"] - mean["256"]
        cells = []
        for gg in a.groups:
            r = (mean[gg] - mean["256"]) / np.where(np.abs(gain) > 1e-9, gain, np.nan)
            lo, hi = np.nanpercentile(r[1:], [2.5, 97.5])
            cells.append(f"{r[0]:.0%} [{lo:.0%}, {hi:.0%}]")
        glo, ghi = np.nanpercentile(gain[1:], [2.5, 97.5])
        rec_lines.append(f"| {b} | {gain[0]:+.3f} [{glo:+.3f}, {ghi:+.3f}] | " + " | ".join(cells) + " |")
    code_lines = ["", "## Per diagnosis: AUPRC and share recovered", "",
                  "| code | bin | n+ | last 256 | whole history | " + " | ".join(a.groups) + " |",
                  "|---|---|---|---|---|" + "---|" * len(a.groups)]
    for r in per.sort("rarity_bin", "code").iter_rows(named=True):
        code_lines.append(f"| {r['code'].replace('DIAGNOSIS//ICD//', '')} | {r['rarity_bin']} | {r['n_pos']:,} | "
                          f"{r['auprc_256']:.3f} | {r['auprc_all']:.3f} | "
                          + " | ".join(f"{r[f'rec_{gg}']:.0%}" for gg in a.groups) + " |")
    Path(f"{a.out_prefix}.md").write_text("\n".join(lines + rec_lines + code_lines) + "\n")
    print("\n".join(lines + rec_lines))


if __name__ == "__main__":
    main()
