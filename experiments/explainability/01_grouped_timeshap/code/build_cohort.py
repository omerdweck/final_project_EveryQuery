"""Choose the 20 target codes and the held-out contexts to explain (research plan 7.5).

Codes (selected from the tuning panel of the explained model, never from held-out results):
  * 10 rare (patient-level training prevalence < 1%) and 10 common (>= 1%);
  * in each group 5 "weak" (bottom AUROC quartile of the group at the 30-day horizon) and 5 "strong"
    (top quartile), drawn at random with a fixed seed, at most ``--max-per-category`` per data
    category so the panel is not all labs;
  * at least ``--min-pos`` tuning positives at 30 days; TIMELINE / MEDS_BIRTH excluded.

Contexts: from the held-out all-vocabulary panel (``data/v3.1/eval_vocab_panel/held_out``), whose
every row carries labels at 1/7/30/90/365 days.  Per code up to ``--per-code`` contexts, half positive
and half negative at 30 days, one context per subject per code.

    python build_cohort.py --run-exp experiments/sampling/grid/REF_N10M --out ../results/cohort.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from players import feature_key  # noqa: E402

N_TRAIN_SUBJECTS = 228_945  # training subjects (prevalence = code/n_subjects / this)
PROJECT = Path(__file__).resolve().parents[4]


def pick_codes(tp: pl.DataFrame, horizon: float, min_pos: int, max_per_cat: int, seed: int) -> pl.DataFrame:
    t = (tp.filter((pl.col("horizon_days") == horizon) & (pl.col("n_pos") >= min_pos)
                   & ~pl.col("code").str.starts_with("TIMELINE") & ~pl.col("code").str.starts_with("MEDS_BIRTH"))
         .with_columns((pl.col("code_n_subjects") / N_TRAIN_SUBJECTS).alias("train_prevalence"),
                       pl.col("code").map_elements(lambda c: feature_key(c, "coarse"), return_dtype=pl.Utf8)
                       .alias("category"))
         .with_columns(pl.when(pl.col("train_prevalence") < 0.01).then(pl.lit("rare")).otherwise(pl.lit("common"))
                       .alias("group")))
    rng = np.random.default_rng(seed)
    out = []
    for g in ("rare", "common"):
        tg = t.filter(pl.col("group") == g)
        q1, q3 = tg["auroc"].quantile(0.25), tg["auroc"].quantile(0.75)
        for strength, cand in (("weak", tg.filter(pl.col("auroc") <= q1)), ("strong", tg.filter(pl.col("auroc") >= q3))):
            order = rng.permutation(cand.height)
            per_cat: dict[str, int] = {}
            chosen = []
            for i in order:
                r = cand.row(int(i), named=True)
                if per_cat.get(r["category"], 0) >= max_per_cat:
                    continue
                per_cat[r["category"]] = per_cat.get(r["category"], 0) + 1
                chosen.append({**r, "strength": strength})
                if len(chosen) == 5:
                    break
            out.extend(chosen)
    return pl.DataFrame(out).select("code", "vocab_index", "group", "strength", "category", "train_prevalence",
                                    "prevalence", "n_pos", "auroc", "auprc")


def scan_panel(panel_split: Path, codes: np.ndarray, horizon: float) -> pl.DataFrame:
    """One row per (context, code): subject, shard key, source row and the 30-day label."""
    frames = []
    for fp in sorted(panel_split.glob("*.parquet"), key=lambda p: int(p.stem)):
        meta = pl.read_parquet(fp, columns=["subject_id", "prediction_time", "durations"])
        lab = np.load(fp.with_suffix(".labels.npy"), mmap_mode="r")  # (rows, K, packed)
        dur = np.stack(meta["durations"].to_numpy())
        k = np.argmin(np.abs(dur - horizon), axis=1)
        assert np.allclose(dur[np.arange(len(k)), k], horizon)
        rows = np.arange(meta.height)
        bytes_ = lab[rows[:, None], k[:, None], (codes // 8)[None, :]]
        bits = (bytes_ >> (codes % 8)[None, :]) & 1  # bitorder "little"
        frames.append(pl.DataFrame({
            "shard": f"{panel_split.name}/{fp.stem}",
            "source_row": np.repeat(rows, len(codes)),
            "subject_id": np.repeat(meta["subject_id"].to_numpy(), len(codes)),
            "prediction_time": np.repeat(meta["prediction_time"].to_numpy(), len(codes)),
            "vocab_index": np.tile(codes, len(rows)),
            "label": bits.reshape(-1).astype(bool),
        }))
    return pl.concat(frames)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-exp", type=Path, default=PROJECT / "experiments/sampling/grid/REF_N10M")
    ap.add_argument("--panel-dir", type=Path, default=PROJECT / "data/v3.1/eval_vocab_panel")
    ap.add_argument("--split", default="held_out")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--per-code", type=int, default=200)
    ap.add_argument("--min-pos", type=int, default=40)
    ap.add_argument("--max-per-category", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()

    tp = pl.read_parquet(a.run_exp / "results" / "tuning_panel_metrics.parquet")
    codes = pick_codes(tp, a.horizon, a.min_pos, a.max_per_category, a.seed)
    print(codes)
    lab = scan_panel(a.panel_dir / a.split, codes["vocab_index"].to_numpy().astype(np.int64), a.horizon)

    rng = np.random.default_rng(a.seed)
    picked = []
    for v in codes["vocab_index"].to_list():
        for y in (True, False):
            c = lab.filter((pl.col("vocab_index") == v) & (pl.col("label") == y))
            c = c.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1 << 31))).unique("subject_id", keep="first",
                                                                                              maintain_order=True)
            picked.append(c.head(a.per_code // 2))
    cohort = (pl.concat(picked).join(codes.select("vocab_index", "code", "group", "strength"), on="vocab_index")
              .rename({"vocab_index": "primary_vocab_index", "code": "primary_code"}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cohort.write_parquet(a.out)
    codes.write_parquet(a.out.with_name("target_codes.parquet"))
    summary = (cohort.group_by("primary_code", "group", "strength")
               .agg(pl.col("label").sum().alias("pos"), (~pl.col("label")).sum().alias("neg")).sort("group", "strength"))
    print(summary)
    a.out.with_suffix(".json").write_text(json.dumps({
        "run_exp": str(a.run_exp), "panel": str(a.panel_dir / a.split), "horizon_days": a.horizon,
        "per_code": a.per_code, "seed": a.seed, "n_rows": cohort.height,
        "n_subjects": cohort["subject_id"].n_unique()}, indent=2))


if __name__ == "__main__":
    main()
