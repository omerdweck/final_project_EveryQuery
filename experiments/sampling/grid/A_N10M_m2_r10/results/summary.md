# Method A, N = 10M, m = x2, r = 10%

`A_N10M_m2_r10` · generated 2026-12-17T16:03:13

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 10% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N10M).

## Training

- steps: 208299 · wall time: 9.14 h
- best tuning loss 0.04349 at step 166662 (final 0.04374)
- baseline: best tuning loss 0.04244 at step 156246
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N10M_m2_r10"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 765 | 2853 | 6887 | 21833 | 593 | 1742 |
| 500-2000 | 4796 | 14423 | 30724 | 94506 | 3990 | 10330 |
| 2000-10000 | 15503 | 44907 | 95988 | 295059 | 12823 | 31006 |
| 10000-inf | 109552 | 271283 | 528600 | 1531206 | 90950 | 199116 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 70.3, p99 188, max 704
- positive codes per window (case-mix density): 261.7 (baseline 187.3)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.1, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 2, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 704, 'mean': 70.33783261002596, 'p99': 188.0}

### Anchoring

- 1,787,025 anchored contexts (17.9%); 12288 target codes, 0 control codes; fallbacks 405; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 36.3, q75% 151.5, q90% 438.7
- anchored contexts per (subject, code): {'max': 7, 'mean': 1.0736648770499684, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8424 (baseline 0.8486, paper 0.8489); Δ = -0.0062; better on 11, worse on 27 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9170 | 0.9288 | -0.0118 | -0.0001 |
| 100-500 | 8696 | 0.9401 | 0.9430 | -0.0028 | -0.0001 |
| 500-2k | 22531 | 0.9452 | 0.9486 | -0.0033 | -0.0008 |
| 2k-10k | 22980 | 0.9349 | 0.9386 | -0.0037 | -0.0029 |
| >=10k | 12433 | 0.8978 | 0.9019 | -0.0041 | -0.0083 |

**Target vs control (H1):** ΔAUROC target -0.0036, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0041.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
