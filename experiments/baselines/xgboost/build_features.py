"""Bag-of-codes features for the task-specific XGBoost baselines (one row per prediction context).

    python build_features.py --events-dir $TOKENIZED_EVENTS_DIR/data/<split> --contexts ctx.parquet \
        --out feats_<split>.parquet [--workers 16]

For every context ``(subject_id, prediction_time)`` and every code observed *strictly before* the
prediction time (no same-timestamp leakage), counts in three look-back windows: the last 24 hours, the
last 7 days and the whole history; static codes (null time, e.g. sex) count in all three. Numeric values
are already binned into the codes by the MEDS preprocessing (fitted on train). Time tokens
(``TIMELINE//DELTA//*``) are dropped; age at the prediction time and the number of events per window are
added as dense features.

``--max-events 256`` restricts the history to what EveryQuery sees: the last 256 timed events before the
prediction time (time tokens excluded, as with ``strip_delta_tokens``); static codes and age are kept.

Output: long format ``(ctx, feature, value)`` plus ``_contexts.parquet`` mapping ``ctx`` to the key.
The feature vocabulary (which features become columns) is fitted on the train split in ``train_eval.py``.
"""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

WINDOWS = (("24h", 24), ("7d", 24 * 7), ("all", None))
DROP_PREFIXES = ("TIMELINE//DELTA",)


def shard_features(args) -> pl.DataFrame:
    fp, ctx, max_events = args
    ev = (
        pl.read_parquet(fp, columns=["subject_id", "time", "code"])
        .filter(pl.col("subject_id").is_in(ctx["subject_id"].unique().implode()))
    )
    if not ev.height:
        return pl.DataFrame(schema={"ctx": pl.Int64, "feature": pl.Utf8, "value": pl.Float32})
    birth = ev.filter(pl.col("code") == "MEDS_BIRTH").group_by("subject_id").agg(pl.col("time").min().alias("_birth"))
    ev = ev.filter(~pl.col("code").str.starts_with(DROP_PREFIXES[0]))
    j = ev.join(ctx, on="subject_id", how="inner").filter(
        pl.col("time").is_null() | (pl.col("time") < pl.col("prediction_time"))
    )
    if max_events:  # only the last max_events timed events before the prediction time (EveryQuery's input)
        j = pl.concat([
            j.filter(pl.col("time").is_null()),
            j.filter(pl.col("time").is_not_null()).sort(["ctx", "time"], descending=[False, True])
             .filter(pl.int_range(pl.len()).over("ctx") < max_events),
        ])
    hrs = ((pl.col("prediction_time") - pl.col("time")).dt.total_seconds() / 3600.0)
    parts = []
    for name, h in WINDOWS:
        w = j if h is None else j.filter(pl.col("time").is_null() | (hrs <= h))
        parts.append(w.group_by("ctx", "code").len().select(
            "ctx", (pl.col("code") + f"@{name}").alias("feature"), pl.col("len").cast(pl.Float32).alias("value")))
        parts.append(w.filter(pl.col("time").is_not_null()).group_by("ctx").len().select(
            "ctx", pl.lit(f"__n_events@{name}").alias("feature"), pl.col("len").cast(pl.Float32).alias("value")))
    age = ctx.join(birth, on="subject_id", how="inner").select(
        "ctx", pl.lit("__age_years").alias("feature"),
        ((pl.col("prediction_time") - pl.col("_birth")).dt.total_days() / 365.25).cast(pl.Float32).alias("value"))
    parts.append(age)
    return pl.concat(parts, how="vertical")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-dir", type=Path, required=True)
    ap.add_argument("--contexts", type=Path, required=True, help="parquet with subject_id, prediction_time")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-events", type=int, default=0,
                    help="keep only the last N timed events before the prediction time (0 = all history)")
    a = ap.parse_args()
    ctx = (pl.read_parquet(a.contexts, columns=["subject_id", "prediction_time"]).unique()
           .sort("subject_id", "prediction_time").with_row_index("ctx").with_columns(pl.col("ctx").cast(pl.Int64)))
    shards = sorted(a.events_dir.glob("*.parquet"))
    # spawn: forking after polars initialised its thread pool deadlocks the children
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        feats = pl.concat(list(ex.map(shard_features, [(fp, ctx, a.max_events) for fp in shards])), how="vertical")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(a.out)
    ctx.write_parquet(a.out.with_name(a.out.stem + "_contexts.parquet"))
    print(f"{a.contexts.name}: {ctx.height:,} contexts, {feats.height:,} non-zero entries, "
          f"{feats['feature'].n_unique():,} distinct features -> {a.out}")


if __name__ == "__main__":
    main()
