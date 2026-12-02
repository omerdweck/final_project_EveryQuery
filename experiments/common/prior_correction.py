"""Per-code prior correction for a model trained on a re-sampled label set.

Under pure prior shift, a model trained where code ``c`` is positive in a share ``r_train`` of windows
and deployed where it is positive in ``r_ref`` of them has odds inflated by
``[r_train / (1 - r_train)] / [r_ref / (1 - r_ref)]`` (literature review, B.9.1).  The correction is
``delta_c = logit(r_train) - logit(r_ref)``, subtracted from code ``c``'s logit before probabilities
are reported.  Rates come from ``realized_label_stats.py`` run on both training-label sets; codes
with no positives in either set get ``delta = 0``.  AUROC and top-k precision are unaffected (one
constant per code); only calibration changes.

    python prior_correction.py --train results/realized_train.per_code.parquet \
        --reference ../00_baseline/results/realized_train.per_code.parquet --out results/prior_delta.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl


def logit(p):
    return np.log(p) - np.log1p(-p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = pl.read_parquet(a.train, columns=["vocab_index", "code", "pos_rate"]).rename({"pos_rate": "r_train"})
    r = pl.read_parquet(a.reference, columns=["vocab_index", "pos_rate"]).rename({"pos_rate": "r_ref"})
    df = t.join(r, on="vocab_index", how="inner")
    rt, rr = df["r_train"].to_numpy(), df["r_ref"].to_numpy()
    ok = (rt > 0) & (rr > 0) & (rt < 1) & (rr < 1)
    delta = np.where(ok, logit(np.clip(rt, 1e-12, 1 - 1e-12)) - logit(np.clip(rr, 1e-12, 1 - 1e-12)), 0.0)
    df = df.with_columns(pl.Series("delta", delta))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    print(f"delta: {ok.sum()} codes corrected; mean {delta[ok].mean():.3f}, max {delta.max():.3f}, min {delta.min():.3f}")


if __name__ == "__main__":
    main()
