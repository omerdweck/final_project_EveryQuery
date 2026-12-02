"""``anchoring``: rare-event-anchored contexts (review Method A, reference windows).

params (all optional except rate): rate, gamma, band_min_subjects, band_max_subjects,
num_target_codes, target_seed, n_strata, max_per_subject, exclude_prefixes.  See _anchoring_impl.py.
"""

from __future__ import annotations

from . import SamplerState, Strategy, register
from ._anchoring_impl import AnchorConfig, apply_anchoring


@register("anchoring")
class Anchoring(Strategy):
    def select(self, state: SamplerState) -> None:
        acfg = AnchorConfig.from_mapping(self.params)
        if acfg.rate <= 0:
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
        state.tables["anchors"] = anchors
        state.tables["code_groups"] = groups
        state.report[self.name] = summary
