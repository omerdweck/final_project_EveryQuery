"""``patient_fraction``: train on a nested random fraction of the eligible training patients (H2).

params: fraction (0 < f <= 1), subset_seed (default 0).  Patients are ranked once by a seeded random
permutation that does not depend on the run seed, so the 10% set is inside the 25% set, which is inside
the 50% set.  The reference contexts are redrawn (Stage-2 style: subject uniform, then a prediction time
uniform) among the kept patients; the number of contexts, windows and clause codes stay unchanged.
List it before ``anchoring`` to combine the two (anchoring then honours ``state.allowed_subjects``).
"""

from __future__ import annotations

import numpy as np

from . import SamplerState, Strategy, draw_contexts, register


@register("patient_fraction")
class PatientFraction(Strategy):
    def select(self, state: SamplerState) -> None:
        f = float(self.params.get("fraction", 1.0))
        if not 0.0 < f <= 1.0:
            raise ValueError(f"patient_fraction.fraction must be in (0, 1], got {f}")
        counts = state.counts.sort("subject_id")
        rank = np.random.default_rng(int(self.params.get("subset_seed", 0))).permutation(counts.height)
        keep = rank < int(round(f * counts.height))
        kept = counts.filter(keep)
        state.allowed_subjects = kept["subject_id"].to_numpy()
        new = draw_contexts(kept, state.contexts.height, state.min_pt_index, state.rng("patient_fraction"))
        state.contexts = new.cast(dict(state.contexts.schema)).select(state.contexts.columns)
        state.report[self.name] = {"fraction": f, "subset_seed": int(self.params.get("subset_seed", 0)),
                                   "n_subjects": int(kept.height), "n_eligible_subjects": int(counts.height)}
