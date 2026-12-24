"""Weighted metrics of compare.Ranked against sklearn (ties included) and the replicated-rows identity."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare import Ranked  # noqa: E402


def _recall_top(score, y, frac):
    k = frac * len(y)
    o = np.argsort(-score, kind="stable")
    s, yy = score[o], y[o]
    # rows tied at the cut count pro rata, as in Ranked
    thr = s[int(np.ceil(k)) - 1]
    above = s > thr
    tie = s == thr
    take = k - above.sum()
    return (yy[above].sum() + yy[tie].sum() * take / tie.sum()) / y.sum()


@pytest.mark.parametrize("ties", [False, True])
def test_unit_weights_match_sklearn(ties):
    rng = np.random.default_rng(0)
    n = 20_000
    y = rng.random(n) < 0.02
    s = rng.normal(size=n) + 1.5 * y
    if ties:
        s = np.round(s, 1)
    auroc, auprc, rec = Ranked(s, y).metrics(np.ones(n))
    assert auroc == pytest.approx(roc_auc_score(y, s), abs=1e-10)
    assert auprc == pytest.approx(average_precision_score(y, s), abs=1e-10)
    assert rec == pytest.approx(_recall_top(s, y, 0.05), abs=1e-10)


def test_integer_weights_equal_replicated_rows():
    rng = np.random.default_rng(1)
    n = 5_000
    y = rng.random(n) < 0.05
    s = np.round(rng.normal(size=n) + y, 2)
    w = rng.integers(0, 3, n).astype(float)
    rep = np.repeat(np.arange(n), w.astype(int))
    got = Ranked(s, y).metrics(w)
    exp = Ranked(s[rep], y[rep]).metrics(np.ones(rep.size))
    assert np.allclose(got, exp, atol=1e-10)
    assert got[0] == pytest.approx(roc_auc_score(y[rep], s[rep]), abs=1e-10)
    assert got[1] == pytest.approx(average_precision_score(y[rep], s[rep]), abs=1e-10)
