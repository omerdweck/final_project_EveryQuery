"""Strategies that only change the subject / window distribution (no event lookups).

* ``reference``          no-op (the baseline sampler)
* ``patient_fraction``   train on a nested fraction of the training patients (review: amount of data)
* ``subject_weighting``  subject sampled ∝ n_prediction_times ** alpha
                         (alpha=0 patient-uniform reference, alpha=1 pooled-window; review: data mix)
* ``boundary_tempering`` window start / end codes drawn ∝ prevalence ** gamma (Method B)
"""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl

from . import SamplerState, Strategy, draw_contexts, register


@register("reference")
class Reference(Strategy):
    pass


def _nested_rank(subject_ids: np.ndarray, seed: int) -> np.ndarray:
    """A fixed pseudo-random value per subject: fraction f keeps rank < f, so smaller fractions are
    subsets of larger ones (nested), as the review's data-amount experiment requires."""
    return np.array([int.from_bytes(hashlib.sha256(f"{seed}:{s}".encode()).digest()[:8], "big") / 2**64
                     for s in subject_ids.tolist()])


@register("patient_fraction")
class PatientFraction(Strategy):
    """params: fraction (0, 1], seed (default 0)."""

    def select(self, state: SamplerState) -> None:
        f = float(self.params["fraction"])
        if not 0 < f <= 1:
            raise ValueError("patient_fraction.fraction must be in (0, 1]")
        sids = state.counts["subject_id"].to_numpy()
        keep = sids[_nested_rank(sids, int(self.params.get("seed", 0))) < f]
        state.allowed_subjects = keep if state.allowed_subjects is None else np.intersect1d(state.allowed_subjects, keep)
        sub = state.counts.filter(pl.col("subject_id").is_in(pl.Series(state.allowed_subjects).implode()))
        # same number of contexts and steps, fewer distinct patients
        state.contexts = draw_contexts(sub, state.contexts.height, state.min_pt_index, state.rng("patient_fraction"))
        state.report[self.name] = {"fraction": f, "n_subjects": int(sub.height), "n_all": int(state.counts.height)}


@register("subject_weighting")
class SubjectWeighting(Strategy):
    """params: alpha (0 = patient-uniform, 1 = pooled-window: long records seen proportionally more)."""

    def select(self, state: SamplerState) -> None:
        a = float(self.params["alpha"])
        c = state.counts
        if state.allowed_subjects is not None:
            c = c.filter(pl.col("subject_id").is_in(pl.Series(state.allowed_subjects).implode()))
        n_eligible_times = (c["n_prediction_times"].to_numpy() - state.min_pt_index).astype(float)
        w = np.power(n_eligible_times, a)
        state.contexts = draw_contexts(c, state.contexts.height, state.min_pt_index, state.rng("subject_weighting"), w)
        exp = state.contexts.group_by("subject_id").len()["len"].to_numpy()
        state.report[self.name] = {"alpha": a, "contexts_per_subject_mean": float(exp.mean()),
                                   "contexts_per_subject_p99": float(np.quantile(exp, 0.99)),
                                   "distinct_subjects": int(exp.size)}


@register("boundary_tempering")
class BoundaryTempering(Strategy):
    """Method B. params: gamma in [0, 1] (0 = uniform as baseline, 1 = proportional to prevalence),
    column (code/n_subjects | code/n_occurrences, default n_occurrences),
    exclude_prefixes (default [TIMELINE//DELTA])."""

    def configure(self, cfg) -> None:
        cfg.code_weighting = "prevalence"
        cfg.code_weight_power = float(self.params.get("gamma", 0.5))
        cfg.code_weight_column = str(self.params.get("column", "code/n_occurrences"))
        cfg.exclude_boundary_prefixes = list(self.params.get("exclude_prefixes", ["TIMELINE//DELTA"]))
