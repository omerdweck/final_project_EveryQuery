"""``anchoring``: rare-event-anchored contexts (review Method A, reference windows).

params: rate, gamma (or multiplier + q0_path + band_max_prevalence: multiplier mode, research plan Section 6), band_min_subjects, band_max_subjects,
num_target_codes, target_seed, n_strata, max_per_subject, max_per_subject_code,
max_anchors_per_subject, bracket_position (default true), subject_only, exclude_prefixes.  See _anchoring_impl.py.
"""

from __future__ import annotations

import polars as pl

from . import SamplerState, Strategy, register
from ._anchoring_impl import AnchorConfig, apply_anchoring


@register("anchoring")
class Anchoring(Strategy):
    def select(self, state: SamplerState) -> None:
        acfg = AnchorConfig.from_mapping(self.params)
        if acfg.rate <= 0 and acfg.multiplier is None:
            return
        cfg = state.cfg
        contexts, anchors, groups, summary = apply_anchoring(
            acfg, state.contexts, state.sample.start_durations, state.sample.durations,
            events_dir=state.events_dir, artifacts_split_dir=state.artifacts_split_dir,
            candidate_codes=[c for c, i in state.vocab.code_to_index().items() if i > 0],
            min_pt_index=state.min_pt_index, duration_min=float(cfg.duration_min),
            duration_max=float(cfg.duration_max), duration_distribution=str(cfg.duration_distribution),
            seed=int(state.rng("anchoring").integers(2**31)), max_workers=state.max_workers,
            allowed_subjects=state.allowed_subjects,
        )
        state.contexts = contexts
        if acfg.subject_only:  # no event anchoring: keep the table, but no row claims an anchor bit
            anchors = anchors.with_columns(
                pl.when(pl.col("status") == "ok").then(pl.lit("subject_only")).otherwise(pl.col("status")).alias("status"))
        state.tables["anchors"] = anchors
        state.tables["code_groups"] = groups
        state.report[self.name] = summary
