"""Tests for rare-event anchoring (sampling method 1).

Run with the EveryQuery venv:
    EveryQuery/.venv/bin/python -m pytest experiments/sampling_pipeline/tests -q
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strategies._anchoring_impl import (  # noqa: E402
    DAY_US,
    AnchorConfig,
    apply_anchoring,
    choose_anchor_slots,
    integer_allocation,
    stratified_target_selection,
    waterfill_allocation,
)

from every_query.generate_tasks import sample_multitask_sequences as smt  # noqa: E402
from every_query.generate_tasks.sample_tasks import build_prediction_times, sample_patient_contexts  # noqa: E402

# --- pure helpers ---------------------------------------------------------------------------------


def test_stratified_selection_is_proportional_and_deterministic():
    n = np.exp(np.linspace(np.log(100), np.log(2000), 1000))
    codes = [f"c{i}" for i in range(1000)]
    t1, s = stratified_target_selection(codes, n, 100, 10, seed=3)
    t2, _ = stratified_target_selection(codes, n, 100, 10, seed=3)
    assert t1.sum() == 100 and (t1 == t2).all()
    per = np.bincount(s[t1], minlength=10)
    assert per.min() >= 9 and per.max() <= 11  # ~10 per decile
    t3, _ = stratified_target_selection(codes, n, 100, 10, seed=4)
    assert (t1 != t3).any()


def test_selection_all_targets_when_band_is_small():
    t, _ = stratified_target_selection(["a", "b"], np.array([5, 6]), 10, 10, 0)
    assert t.all()


def test_waterfill_respects_caps_and_total():
    rng = np.random.default_rng(0)
    w, caps = rng.random(500), rng.integers(10, 1000, 500).astype(float)
    a = waterfill_allocation(w, caps, 50_000)
    assert (a <= caps + 1e-6).all()
    assert a.sum() == pytest.approx(min(50_000, caps.sum()))
    free = a < caps - 1e-6  # uncapped items are proportional to their weights
    ratio = a[free] / w[free]
    assert ratio.max() == pytest.approx(ratio.min(), rel=1e-6)


def test_integer_allocation_keeps_total():
    a = integer_allocation(np.array([1.5, 2.25, 0.25]), np.random.default_rng(0))
    assert a.sum() == 4 and (a >= np.array([1, 2, 0])).all()


def test_choose_anchor_slots_only_finite_and_uniform():
    sd = np.array([[0.0, -1.0, 3.0, 0.0, -1.0]] * 20000, dtype=np.float32)
    d = np.array([[5.0, 5.0, -1.0, 9.0, 4.0]] * 20000, dtype=np.float32)  # finite slots: 0 and 3
    slot, s0, dd = choose_anchor_slots(sd, d, np.random.default_rng(1).random(20000))
    assert set(np.unique(slot)) == {0, 3}
    assert abs((slot == 0).mean() - 0.5) < 0.02
    assert (dd[slot == 3] == 9.0).all() and (s0 == 0).all()


def test_config_validation():
    with pytest.raises(ValueError):
        AnchorConfig.from_mapping({"rate": 1.5})
    cfg = AnchorConfig.from_mapping({"rate": 0.3, "exclude_prefixes": ["X"]})
    assert cfg.exclude_prefixes == ("X",)


# --- end to end on a synthetic cohort ----------------------------------------------------------------

CODES = ["COMMON", "RARE//A", "RARE//B", "MID", "TIMELINE//END"]


def _cohort(tmp_path: Path, n_subjects: int = 60, seed: int = 0) -> tuple[Path, Path]:
    """Two event shards; every subject has 70-90 daily timestamps of COMMON, some carry rare codes."""
    rng = np.random.default_rng(seed)
    data = tmp_path / "data_dir"
    (data / "data" / "train").mkdir(parents=True)
    base = datetime(2020, 1, 1)  # noqa: DTZ001
    for shard, sids in (("0", range(1, n_subjects // 2 + 1)), ("1", range(n_subjects // 2 + 1, n_subjects + 1))):
        rows = []
        for sid in sids:
            n_t = int(rng.integers(70, 90))
            for t in range(n_t):
                rows.append((sid, base + timedelta(days=t), "COMMON"))
                if rng.random() < 0.3:
                    rows.append((sid, base + timedelta(days=t, hours=1), "MID"))
            for code, p in (("RARE//A", 0.5), ("RARE//B", 0.3)):
                if rng.random() < p:
                    for t in rng.integers(55, n_t, 2):
                        rows.append((sid, base + timedelta(days=int(t), hours=2), code))
        pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.Utf8},
                     orient="row").sort("subject_id", "time").write_parquet(data / "data" / "train" / f"{shard}.parquet")
    meta = tmp_path / "cohort" / "metadata"
    meta.mkdir(parents=True)
    pl.DataFrame({"code": CODES, "code/vocab_index": list(range(1, len(CODES) + 1))}).write_parquet(meta / "codes.parquet")
    return data, meta.parent


def _setup(tmp_path, n_ctx=4000, rate=0.5, **anchor):
    data, cohort = _cohort(tmp_path)
    art = tmp_path / "labels_artifacts"
    build_prediction_times(data, art, "train", 50)
    vocab = smt.build_target_vocabulary(str(cohort))
    dist = smt.BoundaryDistribution(
        num_bounds=5, min_duration=1, max_duration=60, duration_distribution="log-uniform",
        eventbound_fraction=0.5, boundary_codes=tuple(vocab.boundary_candidates()),
        condition_codes=tuple(vocab.condition_candidates()), eventstart_fraction=0.2,
        prediction_time_start_fraction=0.4, start_min_duration=1, start_max_duration=10,
        start_event_codes=tuple(vocab.boundary_candidates()),
    )
    rngs = [np.random.default_rng(i) for i in range(7)]
    sample = dist.sample(n_ctx, *rngs)
    counts = pl.read_parquet(art / "train" / "_prediction_time_counts.parquet").sort("subject_id")
    ctx = sample_patient_contexts(counts, n_ctx, 50, np.random.default_rng(9))
    acfg = AnchorConfig.from_mapping({"rate": rate, "gamma": -0.5, "band_min_subjects": 2, "band_max_subjects": 1000,
                                      "num_target_codes": 1, "n_strata": 1, "max_per_subject": 1000, **anchor})
    out = apply_anchoring(
        acfg, ctx, sample.start_durations, sample.durations, events_dir=data / "data" / "train",
        artifacts_split_dir=art / "train", candidate_codes=[c for c in CODES], min_pt_index=50,
        duration_min=1, duration_max=60, duration_distribution="log-uniform", seed=5, max_workers=1,
    )
    return data, cohort, art, vocab, dist, sample, ctx, out


def test_anchoring_end_to_end_labels_confirm_anchor(tmp_path):
    data, cohort, art, vocab, dist, sample, ref_ctx, (ctx, anchors, groups, summary) = _setup(tmp_path)
    assert ctx.height == ref_ctx.height and ctx.schema == ref_ctx.schema
    assert summary["n_target_codes"] == 1 and summary["n_control_codes"] >= 1
    target = groups.filter(pl.col("group") == "target")["code"][0]
    ok = anchors.filter(pl.col("status") == "ok")
    assert ok.height > 0.4 * 4000 * 0.9
    assert (ok["anchor_code"] == target).all()
    assert (ok["prediction_time_index"] >= 50).all()
    assert (ok["prediction_time"] < ok["anchor_time"]).all()
    # t_c sits at or after the drawn position: pt <= t* = t_c - s0 - U d
    t_star = ok["anchor_time"].cast(pl.Int64) - ((ok["s0_days"] + ok["anchor_U"] * ok["d_days"]) * DAY_US).cast(pl.Int64)
    assert (ok["prediction_time"].cast(pl.Int64) <= t_star).all()
    # exact sampling: no position bias and no length bias among anchored rows
    assert summary["n_fallback_to_reference"] <= 0.05 * anchors.height
    assert abs(ok["anchor_U"].mean() - 0.5) < 0.03
    all_rows = anchors.filter(pl.col("anchor_slot") >= 0)["d_days"]
    ok_rows = ok.filter(pl.col("anchor_slot") >= 0)["d_days"]
    assert abs(np.log(ok_rows.to_numpy()).mean() - np.log(all_rows.to_numpy()).mean()) < 0.05
    # rows that were not anchored keep their reference context exactly
    untouched = ~pl.Series(np.isin(np.arange(ctx.height), ok["_row"].to_numpy()))
    assert ctx.filter(untouched).equals(ref_ctx.filter(untouched))

    # Label with the repository's own Stage 3M/4M and check the anchor bit.
    smt.build_multitask_index(sample, ctx, art, "train")
    events = pl.concat([pl.read_parquet(p) for p in sorted((data / "data" / "train").glob("*.parquet"))])
    idx = pl.concat([pl.read_parquet(p) for p in sorted((art / "train" / "_index").glob("*.parquet"))])
    meta, packed, _ = smt.label_multitask_index(idx, events, vocab, 5)
    idx_sorted = smt.sort_index_for_labeling(smt.normalize_index(idx, 5))
    bits = np.unpackbits(packed, axis=-1, count=vocab.size, bitorder="little")
    pos = {cid: r for r, cid in enumerate(idx_sorted["_ctx_id"].to_list())}
    ci = vocab.code_to_index()[target]
    fin = ok.filter(pl.col("anchor_slot") >= 0)
    rows = np.array([pos[r] for r in fin["_row"].to_list()])
    hit = bits[rows, fin["anchor_slot"].to_numpy(), ci]
    inside = fin["anchor_inside"].to_numpy()
    assert inside.mean() > 0.5
    assert (hit[inside] == 1).all()  # every in-window anchor is a positive label
    # anchored contexts raise the realized positive rate of the target code
    ref_rows = np.array([pos[r] for r in range(ctx.height) if r not in set(ok["_row"].to_list())])
    assert bits[rows, :, ci].mean() > 2 * bits[ref_rows, :, ci].mean()


def test_rate_zero_is_a_no_op(tmp_path):
    *_, ref_ctx, (ctx, anchors, _, summary) = _setup(tmp_path, n_ctx=500, rate=0.0)
    assert ctx.equals(ref_ctx)
    assert summary["n_anchor_rows_drawn"] == 0


def test_caps_bound_the_budget(tmp_path):
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=4000, rate=0.5, max_per_subject=2)
    cap = groups.filter(pl.col("group") == "target")["cap"][0]
    assert summary["n_anchors_placed"] <= cap + 1
    assert summary["n_anchors_unplaced_caps"] > 0
