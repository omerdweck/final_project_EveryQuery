# Sampling method 1: rare-event anchoring (Method A, reference windows)

`01_rare_event_anchoring` · generated 2026-11-29T09:58:22

30% of the 5M training contexts are anchored on an occurrence of one of 1,000 randomly chosen,
prevalence-stratified target codes (100-2,000 eligible train subjects), drawn with
q(c) ∝ pi_c^-0.5 and capped at 10 anchored contexts per eligible subject; the rest of the band is
the control group. Windows, clauses, labels, model and training are identical to the baseline;
only which (subject, prediction time) rows are sampled changes. See PLAN.md.

## Training

_pending: no training run yet_

## Realized training distribution

_pending_

### Anchoring

- 1,499,855 anchored contexts (30.0%); 1000 target codes, 5848 control codes; fallbacks 1,044; targets at cap 138
- lookback from prediction time to the anchor event (days): q10% 2.1, q25% 14.2, q50% 79.9, q75% 270.9, q90% 699.8
- anchored contexts per (subject, code): {'max': 88, 'mean': 2.9615241081495203, 'p99': 18.0}

## Table 7 (38 ICU tasks)

_pending_

## All-vocabulary panel (held-out, natural distribution)

_pending_
