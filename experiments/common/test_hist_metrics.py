"""Histogram metrics agree with exact sklearn metrics.  Run: EveryQuery/.venv/bin/python -m pytest experiments/common -q"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hist_metrics import N_BINS, bin_centers, bin_edges, metrics_from_hist  # noqa: E402


def _hist(scores, labels):
    idx = np.clip(np.searchsorted(bin_edges(), scores, side="right") - 1, 0, N_BINS - 1)
    return (np.bincount(idx[labels == 1], minlength=N_BINS)[None], np.bincount(idx, minlength=N_BINS)[None])


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    for prev in (0.002, 0.05, 0.4):
        y = (rng.random(200_000) < prev).astype(int)
        s = rng.normal(-6 + 1.5 * y, 1.2)
        pos, allc = _hist(s, y)
        m = metrics_from_hist(pos, allc, bin_centers())
        assert abs(m["auroc"][0] - roc_auc_score(y, s)) < 2e-3
        assert abs(m["auprc"][0] - average_precision_score(y, s)) < 1e-2
        k = int(np.ceil(0.01 * len(y)))
        exact_top1 = y[np.argsort(-s)[:k]].mean()
        assert abs(m["prec_top1"][0] - exact_top1) < 0.02
        p = 1 / (1 + np.exp(-s))
        assert abs(m["brier"][0] - np.mean((p - y) ** 2)) < 1e-3


def test_delta_shifts_only_calibration():
    rng = np.random.default_rng(1)
    y = (rng.random(50_000) < 0.05).astype(int)
    s = rng.normal(-3 + y, 1.0)
    pos, allc = _hist(s, y)
    a = metrics_from_hist(pos, allc, bin_centers())
    b = metrics_from_hist(pos, allc, bin_centers(), delta=np.array([2.0]))
    assert a["auroc"][0] == b["auroc"][0] and a["prec_top5"][0] == b["prec_top5"][0]
    assert b["mean_pred"][0] < a["mean_pred"][0]
