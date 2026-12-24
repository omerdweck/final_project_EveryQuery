"""How much of the whole-history gain do past diagnoses alone bring back?

Three XGBoost inputs on the same held-out rows, plus EQ:
  xgb_256    the last 256 events (EQ's input)
  xgb_256dx  every past diagnosis + the most recent other events, 256 events in all
  xgb_all    the whole history
Per rarity bin (and all 40 diagnoses): mean AUROC / AUPRC / recall@5%, the paired differences with a 95% CI
from a patient bootstrap, and the share of the whole-history AUPRC gain that the diagnoses recover:
(256dx − 256) / (all − 256).

    python compare_variants.py --work WORK --codes codes.parquet --out-prefix ../results/xgb_variants [--n-boot 200]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import BIN_ORDER, Ranked  # noqa: E402

MODELS = {"eq": None, "xgb_256": "_last256", "xgb_256dx": "_last256dx", "xgb_all": ""}
MET = ["auroc", "auprc", "recall5"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W = a.work
    codes = pl.read_parquet(a.codes).sort("pp")
    rows = pl.read_parquet(W / "rows_held_out.parquet").sort("row_id")
    n = rows.height
    eq = pl.read_parquet(W / "eq_rows.parquet")
    rows = rows.join(eq.drop([c for c in eq.columns if c.startswith("y_")] + ["subject_id", "prediction_time"]),
                     on=["_source_shard", "_source_row"], how="left")
    for m, sfx in MODELS.items():
        if sfx is None:
            continue
        xg = pl.read_parquet(W / f"xgb_pred{sfx}.parquet").pivot(on="vocab_index", index="row_id", values="prob")
        rows = rows.join(xg.rename({c: f"{m}_{c}" for c in xg.columns if c != "row_id"}), on="row_id", how="left")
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
        col = lambda m: f"logit_{vi}" if m == "eq" else f"{m}_{vi}"  # noqa: E731
        rk ={m: Ranked(rows[col(m)].to_numpy(), y) for m in MODELS}
        reps[vi] = (pbin, {m: np.array([r.metrics(w) for w in boots]) for m, r in rk.items()})  # (1+B, 3)
        per.append({"code": code, "rarity_bin": pbin, "n_pos": int(y.sum()),
                    **{f"{m}_{k}": reps[vi][1][m][0, j] for m in MODELS for j, k in enumerate(MET)}})
        print(f"{code} done", flush=True)
    per = pl.DataFrame(per)
    per.write_csv(f"{a.out_prefix}.per_code.csv")

    def ci(x):
        lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
        return f"{x[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines = ["# XGBoost: last 256 events vs last 256 + every past diagnosis vs whole history", "",
             f"{n:,} held-out rows (30-day horizon), {n_g:,} patients, {codes.height} diagnoses. Means over the "
             f"diagnoses of the bin; Δ with a 95% CI from a paired patient bootstrap ({a.n_boot} resamples). "
             "`recovered` = (256+dx − 256) / (all − 256) on AUPRC.", "",
             "| bin | codes | AUPRC EQ / 256 / 256+dx / all | 256+dx − 256 | all − 256+dx | recovered | 256+dx − EQ | AUROC EQ / 256 / 256+dx / all | recall@5% EQ / 256 / 256+dx / all |",
             "|---|---|---|---|---|---|---|---|---|"]
    for b in BIN_ORDER + ["all"]:
        sel = [m for pb, m in reps.values() if b in (pb, "all")]
        mean = {m: np.nanmean(np.stack([s[m] for s in sel]), 0) for m in MODELS}  # (1+B, 3)
        ap_ = {m: mean[m][:, 1] for m in MODELS}
        gain_all, gain_dx = ap_["xgb_all"] - ap_["xgb_256"], ap_["xgb_256dx"] - ap_["xgb_256"]
        rec = gain_dx / np.where(np.abs(gain_all) > 1e-9, gain_all, np.nan)
        rlo, rhi = np.nanpercentile(rec[1:], [2.5, 97.5])
        f3 = lambda j: " / ".join(f"{mean[m][0, j]:.3f}" for m in MODELS)  # noqa: E731
        lines.append(f"| {b} | {len(sel)} | {f3(1)} | {ci(gain_dx)} | {ci(ap_['xgb_all'] - ap_['xgb_256dx'])} | "
                     f"{rec[0]:.0%} [{rlo:.0%}, {rhi:.0%}] | {ci(ap_['xgb_256dx'] - ap_['eq'])} | {f3(0)} | {f3(2)} |")
    lines += ["", "| code | bin | n+ | AUPRC EQ / 256 / 256+dx / all |", "|---|---|---|---|"]
    for r in per.sort("rarity_bin", "code").iter_rows(named=True):
        lines.append(f"| {r['code'].replace('DIAGNOSIS//ICD//', '')} | {r['rarity_bin']} | {r['n_pos']:,} | "
                     + " / ".join(f"{r[f'{m}_auprc']:.3f}" for m in MODELS) + " |")
    Path(f"{a.out_prefix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:10]))


if __name__ == "__main__":
    main()
