"""KernelSHAP over groups of history tokens, with a vector-valued game.

The value of a coalition is the window hidden state ``h`` (``D`` = 384 numbers), not one logit.
Shapley values are linear in the game, so for any code ``c``

    phi_c[p] = phi_h[p] @ W[c]        (the bias cancels in v(S) - v(empty))

and one set of coalitions explains every code at once.  ``project`` does that step.

Estimator (Lundberg & Lee 2017): coalitions are drawn with the Shapley-kernel size distribution
``p(s) ∝ (P - 1) / (s (P - s))``, in complementary pairs, and the attributions are the least-squares
fit of ``v(z) - v(empty)`` on ``z`` under the efficiency constraint
``sum(phi) = v(full) - v(empty)``.  When all ``2^P - 2`` proper coalitions fit in the budget they are
enumerated with their exact kernel weights, and the result is the exact Shapley value.

Temporal-coalition pruning (Bento et al. 2021) is in ``prune_point``.
"""

from __future__ import annotations

from math import comb

import numpy as np
import torch


def kernel_weight(P: int, s: np.ndarray) -> np.ndarray:
    """Shapley kernel weight of a coalition of size ``s`` (0 < s < P)."""
    s = np.asarray(s)
    return (P - 1) / (np.array([comb(P, int(k)) for k in s.ravel()]).reshape(s.shape) * s * (P - s))


def sample_coalitions(P: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``(Z, w)``: proper coalitions ``(M, P)`` bool and their regression weights.

    Exact enumeration when ``2^P - 2 <= n`` (weights = kernel weights), otherwise ``n`` paired
    samples drawn from the kernel's size distribution (weights all 1: the kernel is in the sampling).
    """
    if P < 2:
        return np.zeros((0, P), dtype=bool), np.zeros(0)
    if P <= 20 and 2**P - 2 <= n:
        ids = np.arange(1, 2**P - 1, dtype=np.int64)
        Z = ((ids[:, None] >> np.arange(P)) & 1).astype(bool)
        return Z, kernel_weight(P, Z.sum(1))
    sizes = np.arange(1, P)
    p = (P - 1) / (sizes * (P - sizes))
    p = p / p.sum()
    half = max(1, n // 2)
    s = rng.choice(sizes, size=half, p=p)
    Z = np.zeros((half, P), dtype=bool)
    for i, k in enumerate(s):
        Z[i, rng.choice(P, size=k, replace=False)] = True
    Z = np.concatenate([Z, ~Z])
    return Z, np.ones(Z.shape[0])


def solve(Z: np.ndarray, w: np.ndarray, v: torch.Tensor, v_empty: torch.Tensor, v_full: torch.Tensor) -> torch.Tensor:
    """Constrained weighted least squares.

    Args:
        Z: ``(M, P)`` bool coalitions; ``w``: ``(M,)`` weights.
        v: ``(M, D)`` game values of the coalitions; ``v_empty`` / ``v_full``: ``(D,)``.

    Returns:
        ``(P, D)`` attributions with ``phi.sum(0) == v_full - v_empty`` exactly.
    """
    P = Z.shape[1]
    delta = (v_full - v_empty).double()
    if P == 1:
        return delta.unsqueeze(0).float()
    dev = v.device
    Zt = torch.as_tensor(Z, dtype=torch.float64, device=dev)
    wt = torch.as_tensor(w, dtype=torch.float64, device=dev).sqrt().unsqueeze(1)
    y = (v.double() - v_empty.double()) - Zt[:, -1:] * delta
    X = Zt[:, :-1] - Zt[:, -1:]
    sol = torch.linalg.lstsq(X * wt, y * wt).solution  # (P-1, D)
    last = delta - sol.sum(0)
    return torch.cat([sol, last.unsqueeze(0)]).float()


def project(phi_h: torch.Tensor, W: torch.Tensor, codes: torch.Tensor | None = None) -> torch.Tensor:
    """Attributions of code logits: ``(P, C)`` = ``phi_h (P, D) @ W[codes].T``."""
    Wc = W if codes is None else W[codes]
    return phi_h.float() @ Wc.float().T


def keep_matrix(Z: np.ndarray, groups: list[np.ndarray], S: int, always: np.ndarray | None = None) -> torch.Tensor:
    """Token-level keep mask ``(M, S)`` from player coalitions ``(M, P)``.

    ``groups[p]`` = token indices of player ``p``.  Tokens in no group are kept in every coalition
    when listed in ``always`` (e.g. the events outside a cell-level analysis) and dropped otherwise.
    """
    M = Z.shape[0]
    keep = np.zeros((M, S), dtype=bool)
    if always is not None:
        keep[:, always] = True
    for p, idx in enumerate(groups):
        keep[:, idx] |= Z[:, p : p + 1]
    return torch.from_numpy(keep)


def explain(value_fn, groups: list[np.ndarray], S: int, n_coalitions: int, rng: np.random.Generator,
            always: np.ndarray | None = None) -> dict:
    """KernelSHAP for one row.

    ``value_fn(keep (M, S) bool) -> (M, D)``.  Players not covered by ``always`` and not in a group
    are absent in every coalition including "full", so "full" means all players present.

    Returns ``phi_h (P, D)``, ``v_full``, ``v_empty`` and the number of model evaluations.
    """
    P = len(groups)
    Z, w = sample_coalitions(P, n_coalitions, rng)
    ends = np.stack([np.zeros(P, dtype=bool), np.ones(P, dtype=bool)])
    keep = keep_matrix(np.concatenate([ends, Z]), groups, S, always)
    v = value_fn(keep)
    v_empty, v_full = v[0], v[1]
    phi = solve(Z, w, v[2:], v_empty, v_full) if P > 1 else (v_full - v_empty).unsqueeze(0)
    return {"phi_h": phi, "v_full": v_full, "v_empty": v_empty, "n_evals": int(keep.shape[0])}


def prune_point(value_fn, units: list[np.ndarray], S: int, score, eta: float,
                always: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """Temporal-coalition pruning.

    ``units`` are event units ordered from the **most recent** backwards.  For every split ``i`` the
    history is a two-player game, A = the ``i`` most recent units, B = everything older; B's exact
    Shapley value is ``((v(B) - v(empty)) + (v(full) - v(A))) / 2``.  ``score`` maps a hidden-state
    difference ``(.., D)`` to a scalar per row (e.g. max |logit change| over the explained codes).

    Returns ``(i*, phi_B)``: the smallest ``i`` with ``|phi_B(i)| < eta`` (units ``i*`` and older are
    lumped into one player), or ``len(units)`` if no split qualifies, and the per-split ``phi_B``.
    """
    n = len(units)
    if n <= 1:
        return n, np.zeros(0)
    splits = np.arange(1, n)
    Zb = np.zeros((len(splits), n), dtype=bool)  # coalition "B only" (older)
    for k, i in enumerate(splits):
        Zb[k, i:] = True
    Za = ~Zb  # "A only" (recent)
    ends = np.stack([np.zeros(n, dtype=bool), np.ones(n, dtype=bool)])
    keep = keep_matrix(np.concatenate([ends, Zb, Za]), units, S, always)
    v = value_fn(keep)
    v_empty, v_full = v[0], v[1]
    vb, va = v[2 : 2 + len(splits)], v[2 + len(splits) :]
    phi_b = score(((vb - v_empty) + (v_full - va)) / 2).cpu().numpy()
    ok = np.flatnonzero(np.abs(phi_b) < eta)
    return (int(splits[ok[0]]) if len(ok) else n), phi_b
