# 01 · Method A (Arm 1): rare-event-anchored window sampling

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
