"""Per-task discrimination and calibration metrics from binned logit histograms.

Scoring every vocabulary code at every window of a large panel produces billions of (score, label)
pairs, too many to keep.  The scorer instead accumulates, per task (horizon x code), a histogram of
logits for positives and for all rows over fixed bins; every metric here is computed from those two
count arrays.  Ties inside a bin count as half, so with fine bins (default 0.04 logit) the AUROC
matches the exact value to ~1e-3.
"""

from __future__ import annotations

import numpy as np

LOGIT_MIN, LOGIT_MAX, N_BINS = -30.0, 12.0, 1024


def bin_edges(lo: float = LOGIT_MIN, hi: float = LOGIT_MAX, n: int = N_BINS) -> np.ndarray:
    return np.linspace(lo, hi, n + 1)


def bin_centers(lo: float = LOGIT_MIN, hi: float = LOGIT_MAX, n: int = N_BINS) -> np.ndarray:
    e = bin_edges(lo, hi, n)
    return (e[:-1] + e[1:]) / 2


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics_from_hist(pos: np.ndarray, allc: np.ndarray, centers: np.ndarray,
                      delta: np.ndarray | None = None, top_fracs=(0.01, 0.05)) -> dict[str, np.ndarray]:
    """Metrics for ``T`` tasks from ``(T, B)`` positive and total counts over ``B`` ascending bins.

    ``delta`` (``(T,)``) shifts every logit of a task before the probability-based metrics (prior
    correction); rank metrics (AUROC, AUPRC, top-k precision) do not depend on it.

    Returns arrays of shape ``(T,)``: ``n``, ``n_pos``, ``prevalence``, ``auroc``, ``auprc``,
    ``prec_top1``/``prec_top5`` (for the default ``top_fracs``), ``brier``, ``mean_pred``.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(allc, dtype=np.float64) - pos
    P, N = pos.sum(1), neg.sum(1)
    n = P + N
    with np.errstate(invalid="ignore", divide="ignore"):
        # AUROC = P(s_pos > s_neg) + 0.5 P(tie)
        neg_below = np.cumsum(neg, 1) - neg
        auroc = (pos * (neg_below + 0.5 * neg)).sum(1) / (P * N)
        # descending order for precision-based metrics
        pos_d, all_d = pos[:, ::-1], (pos + neg)[:, ::-1]
        cpos, call = np.cumsum(pos_d, 1), np.cumsum(all_d, 1)
        prec = np.where(call > 0, cpos / np.maximum(call, 1), 0.0)
        auprc = (pos_d * prec).sum(1) / P  # average precision, bin-level ties
        out = {"n": n, "n_pos": P, "prevalence": P / n, "auroc": np.where((P > 0) & (N > 0), auroc, np.nan),
               "auprc": np.where(P > 0, auprc, np.nan)}
        for f in top_fracs:
            k = np.maximum(np.ceil(f * n), 1)
            # rows in fully included bins + a pro-rata share of the boundary bin
            before = call - all_d  # rows strictly above each bin
            idx = np.argmax(call >= k[:, None], axis=1)
            r = np.arange(len(n))
            take = k - before[r, idx]
            frac_bin = np.where(all_d[r, idx] > 0, take / np.maximum(all_d[r, idx], 1), 0)
            hits = (cpos[r, idx] - pos_d[r, idx]) + frac_bin * pos_d[r, idx]
            out[f"prec_top{int(round(f * 100))}"] = np.where(n > 0, hits / k, np.nan)
        shift = 0.0 if delta is None else np.asarray(delta, dtype=np.float64)[:, None]
        p = sigmoid(centers[None, :] - shift)
        out["brier"] = (pos * (1 - p) ** 2 + neg * p**2).sum(1) / n
        out["mean_pred"] = ((pos + neg) * p).sum(1) / n
    return out
