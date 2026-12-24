"""Tests for grouped TimeSHAP on EQ-multitask.

    EveryQuery/.venv/bin/python -m pytest experiments/explainability/01_grouped_timeshap/tests -q
"""

import sys
from itertools import combinations
from math import factorial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import kernel_shap as ks  # noqa: E402
import players as pl_  # noqa: E402
from masked_forward import Row, masked_hidden, readout  # noqa: E402


# ---------------------------------------------------------------- KernelSHAP

def brute_shapley(P, v):
    """Exact Shapley values of a game given as a dict frozenset -> (D,) array."""
    phi = np.zeros((P, len(v[frozenset()])))
    for p in range(P):
        others = [q for q in range(P) if q != p]
        for k in range(P):
            for S in combinations(others, k):
                w = factorial(k) * factorial(P - k - 1) / factorial(P)
                phi[p] += w * (v[frozenset(S) | {p}] - v[frozenset(S)])
    return phi


def random_game(P, D, seed):
    rng = np.random.default_rng(seed)
    v = {}
    for r in range(P + 1):
        for S in combinations(range(P), r):
            v[frozenset(S)] = rng.normal(size=D)
    return v


@pytest.mark.parametrize("P", [2, 3, 5, 8])
def test_enumeration_is_exact_shapley(P):
    D = 4
    v = random_game(P, D, P)
    Z, w = ks.sample_coalitions(P, 10_000, np.random.default_rng(0))
    assert Z.shape[0] == 2**P - 2
    vals = torch.tensor(np.stack([v[frozenset(np.flatnonzero(z).tolist())] for z in Z]))
    phi = ks.solve(Z, w, vals, torch.tensor(v[frozenset()]), torch.tensor(v[frozenset(range(P))]))
    np.testing.assert_allclose(phi.numpy(), brute_shapley(P, v), atol=1e-5)


def test_sampled_estimate_is_efficient_and_close_on_additive_game():
    P, D = 30, 3
    rng = np.random.default_rng(1)
    true = rng.normal(size=(P, D))
    base = rng.normal(size=D)
    Z, w = ks.sample_coalitions(P, 2000, rng)
    vals = torch.tensor(base + Z.astype(float) @ true)
    phi = ks.solve(Z, w, vals, torch.tensor(base), torch.tensor(base + true.sum(0)))
    np.testing.assert_allclose(phi.sum(0).numpy(), true.sum(0), atol=1e-5)
    np.testing.assert_allclose(phi.numpy(), true, atol=1e-4)  # additive game: exact even when sampled


def test_projection_equals_solving_on_logits():
    P, D, C = 6, 8, 5
    v = random_game(P, D, 3)
    rng = np.random.default_rng(0)
    W = torch.tensor(rng.normal(size=(C, D)))
    b = torch.tensor(rng.normal(size=C))
    Z, w = ks.sample_coalitions(P, 10_000, rng)
    vh = torch.tensor(np.stack([v[frozenset(np.flatnonzero(z).tolist())] for z in Z]))
    e, f = torch.tensor(v[frozenset()]), torch.tensor(v[frozenset(range(P))])
    via_h = ks.project(ks.solve(Z, w, vh, e, f), W.float())
    direct = ks.solve(Z, w, vh @ W.T + b, e @ W.T + b, f @ W.T + b)
    np.testing.assert_allclose(via_h.numpy(), direct.numpy(), atol=1e-4)


def test_prune_point_on_additive_game():
    # unit k (0 = most recent) contributes 2^-k; older-block phi < eta once enough recent units are in
    n = 8
    contrib = 2.0 ** -np.arange(n)
    units = [np.array([k]) for k in range(n)]

    def value_fn(keep):
        return torch.tensor(keep.numpy().astype(float) @ contrib).unsqueeze(1)

    cut, phi_b = ks.prune_point(value_fn, units, n, lambda d: d.abs().amax(-1), eta=0.1)
    np.testing.assert_allclose(phi_b, [contrib[i:].sum() for i in range(1, n)], atol=1e-9)
    assert cut == int(np.flatnonzero(np.array([contrib[i:].sum() for i in range(1, n)]) < 0.1)[0]) + 1


# ---------------------------------------------------------------- players

NAMES = ["MEDS_BIRTH", "HOSPITAL_ADMISSION//EW EMER.//ER", "LAB//50912//mg/dL//value_[1.0,2.0)",
         "HOSPITAL_DISCHARGE//HOME", "HOSPITAL_ADMISSION//EW EMER.//ER", "LAB//50912//mg/dL//value_[2.0,inf)",
         "LAB//50971//mEq/L//value_[3.0,4.0)", "MEDICATION//Heparin//Administered//123",
         "DIAGNOSIS//ICD//10//I5023"]
HOURS = np.array([0, 100, 101, 150, 900, 901, 901, 905, 905])


def test_event_units_partition_and_order():
    units, st = pl_.event_units(NAMES, HOURS)
    assert st is not None and st.idx.tolist() == [0]
    covered = np.sort(np.concatenate([u.idx for u in units] + [st.idx]))
    assert covered.tolist() == list(range(len(NAMES)))
    assert [u.name for u in units] == ["0h before", "4h before", "5h before", "earlier visit -1"]
    lumped = pl_.lump(units, 2)
    assert len(lumped) == 3 and sorted(lumped[-1].idx.tolist()) == [1, 2, 3, 4]


def test_feature_groups_and_cells_partition():
    f = pl_.feature_groups(NAMES, "fine")
    keys = {p.name: p.idx.tolist() for p in f}
    assert keys["LAB//50912"] == [2, 5]
    assert "DIAGNOSIS//ICD10//I50" in keys
    units, _ = pl_.event_units(NAMES, HOURS)
    cells = pl_.cell_players(units, f, [0, 1], [0, 1])
    allidx = np.sort(np.concatenate([c.idx for c in cells]))
    assert allidx.tolist() == sorted(set(allidx.tolist()))  # disjoint
    assert set(allidx.tolist()) == set(np.concatenate([p.idx for p in units + f]).tolist())


# ---------------------------------------------------------------- masked forward

@pytest.fixture(scope="module")
def tiny_model():
    from every_query.model.conditional_multitask_ar_model import ConditionalMultitaskARModel

    torch.manual_seed(0)
    m = ConditionalMultitaskARModel(
        precision="32-true", max_windows=2, use_rope_time=True,
        config_overrides=dict(vocab_size=30, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64),
    )
    return m.eval()


def make_batch(codes, hours, S):
    B = 1
    code = torch.zeros(B, S, dtype=torch.long)
    tp = torch.zeros(B, S, dtype=torch.long)
    code[0, : len(codes)] = torch.tensor(codes)
    tp[0, : len(hours)] = torch.tensor(hours)
    return SimpleNamespace(code=code, time_pos_ids=tp, PAD_INDEX=0,
                           q_durations=torch.tensor([[30.0]]), q_bound_codes=torch.zeros(1, 1, dtype=torch.long),
                           q_start_durations=torch.zeros(1, 1), q_start_codes=torch.zeros(1, 1, dtype=torch.long),
                           q_mask=torch.ones(1, 1, dtype=torch.bool),
                           condition_codes=torch.zeros(1, 0, dtype=torch.long),
                           condition_answers=torch.zeros(1, 0, dtype=torch.bool))


def row_of(codes, hours):
    b = make_batch(codes, hours, len(codes))
    return Row(code=b.code[0], time_pos=b.time_pos_ids[0], q_durations=b.q_durations[0],
               q_bound_codes=b.q_bound_codes[0], q_start_durations=b.q_start_durations[0],
               q_start_codes=b.q_start_codes[0], condition_codes=b.condition_codes[0],
               condition_answers=b.condition_answers[0])


CODES, HRS = [3, 7, 9, 4, 12, 5], [0, 2, 2, 10, 30, 31]


def test_full_keep_equals_model(tiny_model):
    ref = tiny_model.window_hidden_states(make_batch(CODES, HRS, 8))[:, 0].float()
    got = masked_hidden(tiny_model, row_of(CODES, HRS), torch.ones(1, len(CODES), dtype=torch.bool))
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_masking_equals_rebuilt_history(tiny_model):
    keep = torch.tensor([[True, False, True, False, True, True]])
    kept = [i for i in range(len(CODES)) if keep[0, i]]
    ref = tiny_model.window_hidden_states(make_batch([CODES[i] for i in kept], [HRS[i] for i in kept], 6))[:, 0]
    got = masked_hidden(tiny_model, row_of(CODES, HRS), keep)
    torch.testing.assert_close(got, ref.float(), atol=1e-5, rtol=1e-5)


def test_query_hour_is_pinned(tiny_model):
    # dropping the last event must not move the query: equal to the model with the query placed at hour 31
    keep = torch.tensor([[True, True, True, True, True, False]])
    got = masked_hidden(tiny_model, row_of(CODES, HRS), keep)
    naive = tiny_model.window_hidden_states(make_batch(CODES[:5], HRS[:5], 6))[:, 0].float()
    assert not torch.allclose(got, naive, atol=1e-6)
    # shifting every kept event and the query by the same offset changes nothing (RoPE is relative)
    shifted = row_of(CODES, [h + 17 for h in HRS])
    torch.testing.assert_close(masked_hidden(tiny_model, shifted, keep), got, atol=1e-5, rtol=1e-5)


def test_empty_and_batched_coalitions(tiny_model):
    row = row_of(CODES, HRS)
    keep = torch.tensor([[False] * 6, [True] * 6, [True, False, True, False, True, True]])
    out = masked_hidden(tiny_model, row, keep)
    assert torch.isfinite(out).all()
    for i in range(3):
        torch.testing.assert_close(out[i : i + 1], masked_hidden(tiny_model, row, keep[i : i + 1]), atol=1e-5, rtol=1e-5)
    W, b = readout(tiny_model)
    logits = out @ W.T + b
    assert logits.shape == (3, 30)
