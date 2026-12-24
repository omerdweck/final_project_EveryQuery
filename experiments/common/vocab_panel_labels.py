"""Build and label the all-vocabulary horizon panel (natural distribution, held-out split).

Every context is drawn exactly as the reference sampler draws one (Stage 0 + Stage 2: subject
uniform, prediction time uniform among its eligible times), so the panel is *not* rebalanced.  Window
0 of context ``i`` is ``(pt, pt + h_i)`` with ``h_i`` cycling over ``horizons`` (days); windows 1..K-1
hold the other horizons and a fixed conditioning code.  Only window 0 is scored: with causal
attention its hidden state never sees the later windows or clauses, so each (code, horizon) pair is
a plain "does code c occur within h days" task, comparable across models.

Labels are produced by the repository's own Stage 3M / 4M (`label_multitask_shards`), into a
directory the multitask dataset reads as ``{out_dir}/{split}``.

    python vocab_panel_labels.py data_dir=$TOKENIZED_EVENTS_DIR out_dir=$V/eval_vocab_panel \
        query_codes=$TENSORIZED_COHORT_DIR split=held_out n_contexts=1000000

``contexts_from=PANEL_DIR`` reuses the (patient, prediction time, horizon) rows of an existing panel instead of
drawing new ones, to score models of two vocabularies on the same questions.  Every time must exist in this
cohort; missing ones (at most ``max_missing``, a share) are dropped and counted in ``panel.json``.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from every_query.generate_tasks import sample_multitask_sequences as smt
from every_query.generate_tasks.sample_tasks import (
    _require_path_arg,
    build_prediction_times,
    default_artifacts_dir,
    prediction_time_counts_path,
    sample_patient_contexts,
)
from every_query.utils.seeds import derive_seed

logger = logging.getLogger("vocab_panel_labels")
DEFAULTS = {"split": "held_out", "n_contexts": 2_000_000, "horizons": [1, 7, 30, 90, 365], "seed": 7,
            "min_prediction_times_per_subject": 50, "max_workers": 8, "label_chunk_rows": 2000, "overwrite": False,
            "contexts_from": None, "max_missing": 0.001}


def contexts_of_panel(panel_split_dir, art, split: str, horizons: list) -> tuple:
    """``(contexts, horizon slot, missing)`` of an existing panel, with this cohort's prediction-time indices."""
    import polars as pl

    old = pl.concat([pl.read_parquet(f, columns=["subject_id", "prediction_time", "durations"])
                     for f in sorted(panel_split_dir.glob("*.parquet"))])
    old = old.with_columns(pl.col("prediction_time").cast(pl.Datetime("us")), h=pl.col("durations").list.get(0).cast(pl.Float64))
    pts = pl.concat([pl.read_parquet(f, columns=["subject_id", "prediction_time_index", "time"]).with_columns(
        pl.col("time").cast(pl.Datetime("us")), shard=pl.lit(f.stem))
        for f in sorted((art / split / "_prediction_times").glob("*.parquet"))])
    j = old.join(pts, left_on=["subject_id", "prediction_time"], right_on=["subject_id", "time"], how="inner", maintain_order="left")
    slot = np.array([horizons.index(x) for x in j["h"].to_list()], dtype=np.int64)
    return j.select("subject_id", "shard", "prediction_time_index"), slot, old.height - j.height


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    import polars as pl

    cfg = OmegaConf.merge(OmegaConf.create(DEFAULTS), OmegaConf.from_cli(sys.argv[1:]))
    cfg.ontology_dir = None  # leaf-only panel: no ancestor boundaries or clauses
    path_to_data = _require_path_arg(cfg.get("data_dir"), "data_dir")
    out_root = _require_path_arg(cfg.get("out_dir"), "out_dir")
    art = default_artifacts_dir(out_root)
    vocab = smt.build_target_vocabulary(cfg.query_codes)
    H = np.asarray(cfg.horizons, dtype=np.float32)
    K = len(H)
    cond_code = vocab.condition_candidates()[0]

    build_prediction_times(path_to_data, art, cfg.split, cfg.min_prediction_times_per_subject, overwrite=cfg.overwrite)
    counts = pl.read_parquet(prediction_time_counts_path(art, cfg.split)).sort("subject_id")
    n = int(cfg.n_contexts)
    ctx = sample_patient_contexts(counts, n, cfg.min_prediction_times_per_subject,
                                  np.random.default_rng(derive_seed(cfg.seed, "contexts")))
    hz = np.arange(n) % K
    missing = 0
    if cfg.contexts_from:
        ctx, hz, missing = contexts_of_panel(Path(str(cfg.contexts_from)) / cfg.split, art, cfg.split, [float(h) for h in H])
        n = ctx.height
        if missing > float(cfg.max_missing) * (n + missing):
            raise SystemExit(f"{missing:,} of {n + missing:,} panel rows do not exist in this cohort")
        logger.info("Contexts of %s: %s rows, %s missing here", cfg.contexts_from, f"{n:,}", f"{missing:,}")
    durations = np.stack([H[(hz + j) % K] for j in range(K)], axis=1).astype(np.float32)
    sample = smt.BoundarySample(
        durations=durations,
        bound_events=np.full((n, K), None, dtype=object),
        condition_codes=np.full((n, K - 1), cond_code, dtype=object),
        start_durations=np.zeros((n, K), dtype=np.float32),
        start_events=np.full((n, K), None, dtype=object),
    )
    dist = smt.BoundaryDistribution(num_bounds=K, min_duration=float(H.min()), max_duration=float(H.max()),
                                    duration_distribution="uniform", eventbound_fraction=0.0, boundary_codes=(),
                                    condition_codes=(cond_code,))
    smt.build_multitask_index(sample, ctx, art, cfg.split)
    manifest = smt.build_manifest(dist, vocab)
    manifest["context_sampling"] = {"policy": "patient_uniform", "panel": "vocab_horizon_panel",
                                    "horizons_days": H.tolist(), "scored_window": 0}
    manifest = smt.write_manifest(out_root / cfg.split, manifest)
    smt.label_multitask_shards(cfg, path_to_data, out_root, art, manifest, n)
    (art / "panel.json").write_text(json.dumps({**OmegaConf.to_container(cfg), "n_subjects": counts.height,
                                             "n_contexts": n, "missing_contexts": missing}, indent=2))
    logger.info("Panel ready: %s contexts x %d horizons in %s", f"{n:,}", K, out_root / cfg.split)


if __name__ == "__main__":
    main()
