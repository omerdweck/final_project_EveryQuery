# Method A, N = 1M, m = x10, r = 3%

`A_N1M_m10_r3` · generated 2026-12-15T00:03:09

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 3% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.86 h
- best tuning loss 0.04892 at step 15096 (final 0.04928)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m10_r3"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 129 | 546 | 1515 | 4773 | 59 | 173 |
| 500-2000 | 664 | 2372 | 6246 | 19158 | 401 | 1041 |
| 2000-10000 | 2093 | 7608 | 19755 | 60284 | 1284 | 3132 |
| 10000-inf | 14726 | 45106 | 99818 | 290206 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.3, p99 52, max 281
- positive codes per window (case-mix density): 452.1 (baseline 187.5)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.03, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 10, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 137,177; contexts per subject: {'max': 281, 'mean': 7.289851797312961, 'p99': 52.0}

### Anchoring

- 654,860 anchored contexts (65.5%); 9898 target codes, 0 control codes; fallbacks 294; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 36.0, q75% 151.3, q90% 438.0
- anchored contexts per (subject, code): {'max': 9, 'mean': 1.063398601534869, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.7918 (baseline 0.8062, paper 0.8489); Δ = -0.0144; better on 6, worse on 32 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8835 | 0.8978 | -0.0144 | -0.0001 |
| 100-500 | 8696 | 0.9087 | 0.9260 | -0.0173 | -0.0003 |
| 500-2k | 22531 | 0.9201 | 0.9328 | -0.0127 | -0.0019 |
| 2k-10k | 22980 | 0.9114 | 0.9232 | -0.0118 | -0.0060 |
| >=10k | 12433 | 0.8732 | 0.8878 | -0.0146 | -0.0210 |

**Target vs control (H1):** ΔAUROC target -0.0133, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0146.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
