"""``horizon_mix``: clinical-horizon matching of the training windows (review Method A, safeguard 1 / stage 4).

The reference sampler draws window ends log-uniform on [1, 1826] days, or at an event, with starts at
the prediction time, after it, or at an event.  Clinical queries are "does c happen within h days of the
prediction time" for a few fixed h.  This strategy replaces each window slot, with probability
``weight``, by such a window: start = the prediction time, end = h days, h uniform over ``horizons``.

It edits ``state.sample`` in place, so it must be listed **before** ``anchoring`` in ``sampler.yaml``
(anchoring places the event inside the windows it reads from ``state.sample``).  It applies to every
context, anchored or not (one window distribution for the whole arm, safeguard 1).

params: weight (0..1, required), horizons (days; default 1, 2, 3, 7, 30, 90, 365, 1825).
"""

from __future__ import annotations

import numpy as np

from . import SamplerState, Strategy, register

DEFAULT_HORIZONS = (1, 2, 3, 7, 30, 90, 365, 1825)


@register("horizon_mix")
class HorizonMix(Strategy):
    def select(self, state: SamplerState) -> None:
        w = float(self.params.get("weight", 0.0))
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"horizon_mix.weight must be in [0, 1] (got {w})")
        horizons = np.asarray(self.params.get("horizons") or DEFAULT_HORIZONS, dtype=np.float64)
        if (horizons <= 0).any():
            raise ValueError("horizon_mix.horizons must be > 0 days")
        s = state.sample
        rng = state.rng("horizon_mix")
        shape = s.durations.shape
        replace = rng.random(shape) < w
        h = horizons[rng.integers(0, len(horizons), shape)]
        s.durations[replace] = h[replace].astype(s.durations.dtype)
        s.bound_events[replace] = None
        s.start_durations[replace] = 0.0
        s.start_events[replace] = None
        n = int(replace.sum())
        state.report[self.name] = {
            "weight": w, "horizons": horizons.tolist(), "n_slots_replaced": n,
            "frac_slots_replaced": n / max(replace.size, 1),
            "per_horizon": {str(int(x) if float(x).is_integer() else x): int(((h == x) & replace).sum())
                            for x in horizons},
        }
