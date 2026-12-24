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
    place_inside,
    integer_allocation,
    multiplier_rate,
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
    # inside rows: the event is inside its window by construction, near the drawn position U
    strict = ok.filter(pl.col("anchor_slot") >= 0, ~pl.col("anchor_outside_intended"), pl.col("inside_round") < 5)
    assert strict.height > 0 and strict["anchor_inside"].all()
    assert abs(strict["anchor_position"].mean() - strict["anchor_U"].mean()) < 0.05
    # virtual-window rows keep the old rule: pt <= t* = t_c - s0 - U d
    virt = ok.filter(pl.col("anchor_slot") < 0)
    t_star = virt["anchor_time"].cast(pl.Int64) - ((virt["s0_days"] + virt["anchor_U"] * virt["d_days"]) * DAY_US).cast(pl.Int64)
    assert (virt["prediction_time"].cast(pl.Int64) <= t_star).all()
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
    assert inside.mean() > 0.9  # p_outside = 0 here: nearly every finite anchor is inside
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


def test_place_inside_picks_fitting_occurrence_and_nearest_pt():
    pts = np.arange(0, 100, 10)  # eligible prediction times 0, 10, ..., 90
    j, p = place_inside(np.array([5, 55]), pts, 0, 20, 7, 0.99, 0.5)
    assert j == 1 and p in (4, 5)  # target 48 between 40 and 50, both in (35, 55)
    # stochastic rounding: E[pt] = target
    picks = [pts[place_inside(np.array([55]), pts, 0, 20, 7, 0.0, v)[1]] for v in np.linspace(0, 1, 1001)[:-1]]
    assert abs(np.mean(picks) - 48) < 0.05
    j, p = place_inside(np.array([55]), pts, 30, 20, 30 + 15, 0.0, 0.5)  # window (pt+30, pt+50]: pt in (5, 25)
    assert pts[p] in (10, 20) and 55 - pts[p] > 30
    assert place_inside(np.array([1]), pts, 0, 0.5 * 1, 0, 0.0) is None


def test_p_outside_places_events_after_the_window(tmp_path):
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=4000, rate=0.5, p_outside=0.3)
    ok = anchors.filter(pl.col("status") == "ok", pl.col("anchor_slot") >= 0)
    out = ok.filter(pl.col("anchor_outside_intended"))
    assert abs(out.height / ok.height - 0.3) < 0.05
    assert not out["anchor_inside"].any()
    assert (out["anchor_position"] >= 1.0).all()
    assert summary["frac_inside_when_intended_outside"] == 0.0
    assert summary["frac_outside_intended"] == pytest.approx(out.height / ok.height)


def test_band_max_prevalence_overrides_subject_cap(tmp_path):
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=500, rate=0.2, band_max_prevalence=0.4)
    assert summary["band_max_subjects_effective"] == pytest.approx(0.4 * summary["n_eligible_subjects"])
    assert (groups["n_subjects"] < 0.4 * summary["n_eligible_subjects"]).all()


def test_bracket_position_makes_position_unbiased(tmp_path):
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=6000, rate=0.5, bracket_position=True)
    ok = anchors.filter(pl.col("status") == "ok", pl.col("anchor_slot") >= 0, ~pl.col("anchor_outside_intended"),
                        pl.col("bracketed"))
    assert ok.height > 500 and ok["anchor_inside"].all()
    strict = anchors.filter(pl.col("status") == "ok", pl.col("anchor_slot") >= 0, ~pl.col("anchor_outside_intended"),
                            pl.col("inside_round") < 10)
    assert strict["anchor_inside"].all()  # bracketed and non-bracketed strict rounds are always inside
    assert abs((ok["anchor_position"] - ok["anchor_U"]).mean()) < 0.02  # E[position] = U per row
    dec = np.histogram(ok["anchor_position"].to_numpy(), bins=5, range=(0, 1))[0]
    assert dec.min() > 0.7 * dec.mean()  # roughly uniform
    assert "pred_times_per_subject" in summary and "mean_abs_position_minus_U" in summary


def test_place_inside_bracket_rejects_one_sided_occurrences():
    pts = np.array([0, 10, 20, 30, 40, 90])
    # t=95, window (pt, pt+20], target 95-15=80: neighbours 40 (out of range) and 90 (in) -> one-sided
    assert place_inside(np.array([95]), pts, 0, 20, 15, 0.0, 0.5, bracket=False) is not None
    assert place_inside(np.array([95]), pts, 0, 20, 15, 0.0, 0.5, bracket=True) is None
    assert place_inside(np.array([35]), pts, 0, 20, 12, 0.0, 0.5, bracket=True) is not None  # 20 | 23 | 30


def test_pair_and_subject_caps_hold(tmp_path):
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=4000, rate=0.5, max_per_subject_code=3,
                                                 max_anchors_per_subject=4)
    ok = anchors.filter(pl.col("status") == "ok")
    assert ok.height > 0
    assert ok.group_by("anchor_code", "subject_id").len()["len"].max() <= 3
    assert ok.group_by("subject_id").len()["len"].max() <= 4
    # the budget follows the tighter per-code cap: at most 3 x subjects of the code
    cap = groups.filter(pl.col("group") == "target")["cap"][0]
    assert cap == 3 * groups.filter(pl.col("group") == "target")["n_subjects"][0]
    assert summary["caps"]["max_pair_count"] <= 3 and summary["caps"]["max_subject_count"] <= 4



def test_tight_caps_with_many_unplaced_rows_do_not_crash(tmp_path):
    # Regression: under tight caps the redraw rounds leave rows without a subject, so the drawn shard column
    # starts with Nones; built from an object array, polars could not infer its dtype and failed.
    *_, (ctx, anchors, groups, summary) = _setup(tmp_path, n_ctx=6000, rate=0.9, max_per_subject_code=1,
                                                 max_anchors_per_subject=1)
    ok = anchors.filter(pl.col("status") == "ok")
    assert ok.height > 0 and ok.group_by("subject_id").len()["len"].max() <= 1

def test_subject_only_keeps_subjects_but_uniform_times(tmp_path):
    *_, ref_ctx, (ctx_a, anch_a, _, _) = _setup(tmp_path / "a", n_ctx=3000, rate=0.5)
    *_, (ctx_s, anch_s, _, summary) = _setup(tmp_path / "s", n_ctx=3000, rate=0.5, subject_only=True)
    ok_a = anch_a.filter(pl.col("status") == "ok")
    ok_s = anch_s.filter(pl.col("status") == "ok")
    assert summary["subject_only"] is True
    assert ok_a["subject_id"].to_list() == ok_s["subject_id"].to_list()  # same subjects, same rows
    rows = ok_s["_row"].to_numpy()
    pti_s = ctx_s["prediction_time_index"].to_numpy()[rows]
    pti_a = ctx_a["prediction_time_index"].to_numpy()[rows]
    assert (pti_s >= 50).all() and (pti_s != pti_a).mean() > 0.8


def test_patient_fraction_is_nested_and_restricts_contexts():
    from strategies import SamplerState
    from strategies.patient_fraction import PatientFraction

    counts = pl.DataFrame({"subject_id": np.arange(1, 201), "shard": ["0"] * 200,
                           "n_prediction_times": np.full(200, 80)})
    base = sample_patient_contexts(counts, 1000, 50, np.random.default_rng(0))
    kept = {}
    for f in (0.1, 0.25, 0.5):
        st = SamplerState(cfg=None, vocab=None, dist=None, sample=None, contexts=base, counts=counts,
                          events_dir=Path("."), artifacts_split_dir=Path("."), min_pt_index=50, seed=1, max_workers=1)
        PatientFraction(fraction=f).select(st)
        kept[f] = set(st.allowed_subjects.tolist())
        assert len(kept[f]) == round(f * 200)
        assert set(st.contexts["subject_id"].to_list()) <= kept[f]
        assert st.contexts.height == 1000 and st.contexts.schema == base.schema
    assert kept[0.1] <= kept[0.25] <= kept[0.5]


def test_horizon_mix_replaces_a_share_of_slots_with_clinical_windows():
    from types import SimpleNamespace

    from strategies import SamplerState
    from strategies.horizon_mix import HorizonMix

    n, k = 20000, 5
    rng = np.random.default_rng(0)
    dur = np.exp(rng.uniform(0, np.log(1826), (n, k))).astype(np.float32)
    dur[rng.random((n, k)) < 0.5] = -1.0  # event-bound ends (sentinel)
    sample = SimpleNamespace(durations=dur.copy(), bound_events=np.full((n, k), "E", dtype=object),
                             start_durations=np.full((n, k), 5.0, np.float32),
                             start_events=np.full((n, k), None, dtype=object))
    st = SamplerState(cfg=None, vocab=None, dist=None, sample=sample, contexts=pl.DataFrame(), counts=pl.DataFrame(),
                      events_dir=Path("."), artifacts_split_dir=Path("."), min_pt_index=50, seed=1, max_workers=1)
    HorizonMix(weight=0.3).select(st)
    changed = (sample.start_durations == 0.0)
    assert abs(changed.mean() - 0.3) < 0.01
    assert set(np.unique(sample.durations[changed]).tolist()) <= {1, 2, 3, 7, 30, 90, 365, 1825}
    assert all(e is None for e in sample.bound_events[changed])
    assert (sample.durations[~changed] == dur[~changed]).all()
    assert st.report["horizon_mix"]["n_slots_replaced"] == int(changed.sum())


def test_subjects_from_reuses_the_source_runs_subjects(tmp_path):
    *_, (ctx_a, anch_a, _, _) = _setup(tmp_path / "a", n_ctx=3000, rate=0.5)
    # permute the subjects among the source's ok rows, so a match can only come from reading the file
    ok = anch_a.filter(pl.col("status") == "ok")
    perm = np.random.default_rng(0).permutation(ok.height)
    src = pl.concat([anch_a.filter(pl.col("status") != "ok"),
                     ok.with_columns(pl.Series("subject_id", ok["subject_id"].to_numpy()[perm]),
                                     pl.Series("shard", ok["shard"].to_numpy()[perm]))]).sort("_row")
    src.write_parquet(tmp_path / "src.parquet")
    *_, (ctx_s, anch_s, _, summary) = _setup(tmp_path / "s", n_ctx=3000, rate=0.5, subject_only=True,
                                             subjects_from=str(tmp_path / "src.parquet"))
    rows = src.filter(pl.col("status") == "ok")["_row"].to_numpy()
    assert (ctx_s["subject_id"].to_numpy()[rows] == src.filter(pl.col("status") == "ok")["subject_id"].to_numpy()).all()
    assert summary["subjects_from"].endswith("src.parquet")
    with pytest.raises(ValueError):
        AnchorConfig.from_mapping({"rate": 0.3, "subjects_from": "x"})


# --- multiplier mode (research plan Section 6: m x q0(c) over codes with pi_c < r) --------------------


def test_multiplier_rate_matches_the_plan_rescaling():
    q0 = np.array([0.02, 0.03, 0.05])  # S = 0.1
    for m in (1.0, 2.0, 5.0, 10.0):
        rho, S = multiplier_rate(q0, m)
        assert S == pytest.approx(0.1)
        # band code rate: rho * q0/S + (1 - rho) * q0 == m * q0; others scaled by (1 - mS) / (1 - S)
        assert rho * q0 / S + (1 - rho) * q0 == pytest.approx(m * q0)
        assert 1 - rho == pytest.approx((1 - m * S) / (1 - S))
    with pytest.raises(ValueError, match="infeasible"):
        multiplier_rate(q0, 10.5)


def test_multiplier_config_validation(tmp_path):
    q = str(tmp_path / "q0.parquet")
    ok = {"multiplier": 5, "q0_path": q, "band_max_prevalence": 0.05}
    assert AnchorConfig.from_mapping(ok).multiplier == 5
    for bad in ({**ok, "q0_path": None}, {**ok, "rate": 0.3}, {**ok, "multiplier": 0.5},
                {k: v for k, v in ok.items() if k != "band_max_prevalence"}, {**ok, "subject_only": True}):
        with pytest.raises(ValueError):
            AnchorConfig.from_mapping(bad)


def _q0(tmp_path, values):
    fp = tmp_path / "q0.parquet"
    pl.DataFrame({"code": list(values), "q0": list(values.values())}).write_parquet(fp)
    return str(fp)


def test_multiplier_mode_end_to_end(tmp_path):
    q = _q0(tmp_path, {"COMMON": 0.5, "MID": 0.2, "RARE//A": 0.05, "RARE//B": 0.03})
    *_, (ctx, anchors, groups, summary) = _setup(
        tmp_path, n_ctx=6000, rate=0.0, multiplier=5.0, q0_path=q, band_max_prevalence=0.6, band_min_subjects=1)
    mm = summary["multiplier_mode"]
    targets = groups.filter(pl.col("group") == "target")
    assert set(targets["code"]) == {"RARE//A", "RARE//B"}  # every band code is a target, no controls
    assert summary["n_control_codes"] == 0
    assert mm["S"] == pytest.approx(0.08) and mm["mS"] == pytest.approx(0.4)
    assert mm["derived_anchor_share"] == pytest.approx(4 * 0.08 / 0.92)
    assert abs(summary["n_anchor_rows_drawn"] / 6000 - mm["derived_anchor_share"]) < 0.03
    alloc = dict(zip(targets["code"], targets["allocated_anchors"]))
    assert alloc["RARE//A"] / alloc["RARE//B"] == pytest.approx(5 / 3, rel=0.15)  # q ∝ q0
    assert mm["realized_aggregate_m"] == pytest.approx(5.0, rel=0.1)
    assert "q0" in groups.columns


def test_multiplier_mode_rejects_infeasible_settings(tmp_path):
    q = _q0(tmp_path, {"COMMON": 0.5, "MID": 0.2, "RARE//A": 0.05, "RARE//B": 0.03})
    with pytest.raises(ValueError, match="infeasible"):
        _setup(tmp_path, n_ctx=500, rate=0.0, multiplier=15.0, q0_path=q, band_max_prevalence=0.6,
               band_min_subjects=1)


def test_multiplier_one_is_the_reference(tmp_path):
    q = _q0(tmp_path, {"COMMON": 0.5, "MID": 0.2, "RARE//A": 0.05, "RARE//B": 0.03})
    *_, ref_ctx, (ctx, anchors, _, summary) = _setup(
        tmp_path, n_ctx=500, rate=0.0, multiplier=1.0, q0_path=q, band_max_prevalence=0.6, band_min_subjects=1)
    assert summary["n_anchor_rows_drawn"] == 0 and ctx.equals(ref_ctx)
