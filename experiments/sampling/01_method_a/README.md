# 01 · Method A (Arm 1): rare-event-anchored window sampling

> **ריצת בדיקה, לפני התוכנית המקורית.** הריצה הזו (2–8.12.2026) קדמה לתוכנית המחקר שהוגשה ואינה חלק מהגריד של 27 הקונפיגורציות. היא נשמרת כאן כי ניתוחים מאוחרים יותר נשענים עליה.

First configuration of Method A from the literature review (reference windows, no horizon matching yet):
ρ = 0.3, γ = −0.5, p_outside = 0.1, 1,000 random target codes from the rare band
(≥ 100 eligible train subjects, prevalence < 1%); the other band codes are the control group.
Parameters: [sampler.yaml](sampler.yaml). Code: [../../sampling_pipeline/strategies/_anchoring_impl.py](../../sampling_pipeline/strategies/_anchoring_impl.py).

Compared with the archived first implementation (`_archive/01_rare_event_anchoring`):
- `p_outside`: an explicit share of anchors is placed after the window end (review safeguard 3).
- inside anchors are guaranteed to fall inside their window: the occurrence is drawn among those with an
  eligible prediction time inside the window range, the prediction time is the eligible one nearest to
  `t_c − L`, and a subject with no such occurrence is redrawn (window and U kept). Before, snapping to the
  previous timestamp pushed 38% of the anchors out of their window.
- the band's upper edge is prevalence < 1% (1% of eligible train subjects) instead of 2,000 subjects.

Model and training are identical to `00_baseline` (6 layers, paper Table 3); only `TASK_LABELS_DIR` changes.

```bash
bash /home/omerdw/final_project/experiments/sampling_pipeline/submit.sh /home/omerdw/final_project/experiments/sampling/01_method_a   # labels -> train -> eval
```

Outputs: `results/sampling_report.json` (anchoring diagnostics: inside / outside shares, realized position,
redraws, patient exposure), `results/realized_train.*` (realized positives per code), `results/prior_delta.parquet`
(per-code prior correction), then Table 7, the all-vocabulary panel and `results/summary.md`.

## Realized sampling (full 5M run) and the position skew

From `results/sampling_report.json`: 1,497,812 anchored contexts over 1,000 targets (band: 5,403 codes with
100 to 1,421 eligible subjects), 1,074 fallbacks to reference; 97.7% of the inside anchors fall inside their
window; p_outside realized 10.0% and none of those fall inside.

**Known deviation in this run:** the realized position is skewed to the window start (mean 0.425 vs. drawn
U 0.50; first decile ×2). Cause: sparse timelines; after a long gap the only eligible in-window prediction
time is just before the event. Decided 2026-12-02 to keep this run as the first version and fix it for the
next configurations with `bracket_position: true` (an occurrence is eligible only if eligible prediction
times bracket the drawn position; stochastic rounding then gives E[position] = U; non-bracketable rows fall
back to non-bracketed in-window placement). Smoke test on 100k real contexts:

| | run 01 (`bracket_position: false`) | `bracket_position: true` |
|---|---|---|
| inside anchors inside their window | 97.7% | 98.5% |
| mean realized position (U mean 0.50) | 0.425 | 0.488 |
| mean \|position − U\| | 0.149 | 0.070 |
| first decile vs. average | ×2.0 | ×1.37 |
| prediction times per anchored subject, median (all eligible: 219) | 1,637 | 1,814 |

Anchoring already tilts towards long records (patients with rare codes are sicker); bracketing adds ~11%.
