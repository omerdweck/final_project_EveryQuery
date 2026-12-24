# Method A, N = 5M, m = x10, r = 3%

`A_N5M_m10_r3` · generated 2026-12-15T13:31:12

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 3% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 2.66 h
- best tuning loss 0.04677 at step 80727 (final 0.04709)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m10_r3"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 639 | 2769 | 7542 | 23913 | 292 | 868 |
| 500-2000 | 3318 | 11837 | 31173 | 95871 | 1988 | 5162 |
| 2000-10000 | 10428 | 38089 | 98477 | 302047 | 6386 | 15563 |
| 10000-inf | 73391 | 225867 | 497594 | 1453248 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 255, max 1430
- positive codes per window (case-mix density): 452.2 (baseline 187.3)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.03, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 10, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 1430, 'mean': 35.16891630501298, 'p99': 255.0}

### Anchoring

- 3,280,019 anchored contexts (65.6%); 9898 target codes, 0 control codes; fallbacks 1,363; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.2, q75% 151.2, q90% 437.6
- anchored contexts per (subject, code): {'max': 31, 'mean': 1.3080671784316924, 'p99': 4.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8290 (baseline 0.8422, paper 0.8489); Δ = -0.0132; better on 5, worse on 33 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9046 | 0.9253 | -0.0207 | -0.0001 |
| 100-500 | 8696 | 0.9290 | 0.9426 | -0.0136 | -0.0004 |
| 500-2k | 22531 | 0.9375 | 0.9471 | -0.0096 | -0.0018 |
| 2k-10k | 22980 | 0.9273 | 0.9372 | -0.0099 | -0.0066 |
| >=10k | 12433 | 0.8886 | 0.9008 | -0.0122 | -0.0220 |

**Target vs control (H1):** ΔAUROC target -0.0106, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0122.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
