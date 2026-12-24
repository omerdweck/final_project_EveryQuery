# Method A, N = 1M, m = x2, r = 5%

`A_N1M_m2_r5` · generated 2026-12-14T20:16:49

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 5% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.85 h
- best tuning loss 0.04484 at step 19256 (final 0.04491)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m2_r5"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 70 | 238 | 563 | 1833 | 59 | 173 |
| 500-2000 | 448 | 1274 | 2608 | 8056 | 401 | 1041 |
| 2000-10000 | 1424 | 3932 | 8116 | 24860 | 1284 | 3132 |
| 10000-inf | 9966 | 23993 | 44532 | 130835 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.0, p99 16, max 60
- positive codes per window (case-mix density): 231.2 (baseline 187.5)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.05, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 2, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 141,997; contexts per subject: {'max': 60, 'mean': 7.042402304274034, 'p99': 16.0}

### Anchoring

- 107,851 anchored contexts (10.8%); 11038 target codes, 0 control codes; fallbacks 41; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 35.8, q75% 152.5, q90% 437.4
- anchored contexts per (subject, code): {'max': 3, 'mean': 1.0073225176758478, 'p99': 1.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8085 (baseline 0.8062, paper 0.8489); Δ = 0.0022; better on 15, worse on 23 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8954 | 0.8978 | -0.0025 | -0.0000 |
| 100-500 | 8696 | 0.9197 | 0.9260 | -0.0063 | -0.0001 |
| 500-2k | 22531 | 0.9281 | 0.9328 | -0.0047 | -0.0007 |
| 2k-10k | 22980 | 0.9192 | 0.9232 | -0.0040 | -0.0020 |
| >=10k | 12433 | 0.8840 | 0.8878 | -0.0038 | -0.0054 |

**Target vs control (H1):** ΔAUROC target -0.0047, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0038.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
