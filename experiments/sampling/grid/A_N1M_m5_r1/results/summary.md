# Method A, N = 1M, m = x5, r = 1%

`A_N1M_m5_r1` · generated 2026-12-14T21:39:03

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 1% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.86 h
- best tuning loss 0.04475 at step 19776 (final 0.04476)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m5_r1"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 71 | 224 | 530 | 1723 | 59 | 173 |
| 500-2000 | 439 | 1222 | 2442 | 7660 | 401 | 1041 |
| 2000-10000 | 1365 | 3656 | 7489 | 22963 | 1284 | 3132 |
| 10000-inf | 9668 | 22398 | 41300 | 122456 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.0, p99 15, max 46
- positive codes per window (case-mix density): 219.1 (baseline 187.5)
- anchor check: 98.3% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,016; contexts per subject: {'max': 46, 'mean': 7.041460117169897, 'p99': 15.0}

### Anchoring

- 81,496 anchored contexts (8.1%); 5966 target codes, 0 control codes; fallbacks 51; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.3, q25% 5.7, q50% 36.1, q75% 150.8, q90% 428.2
- anchored contexts per (subject, code): {'max': 4, 'mean': 1.0286262432473368, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8045 (baseline 0.8062, paper 0.8489); Δ = -0.0017; better on 12, worse on 26 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8931 | 0.8978 | -0.0047 | -0.0000 |
| 100-500 | 8696 | 0.9209 | 0.9260 | -0.0051 | -0.0001 |
| 500-2k | 22531 | 0.9291 | 0.9328 | -0.0037 | -0.0006 |
| 2k-10k | 22980 | 0.9196 | 0.9232 | -0.0037 | -0.0018 |
| >=10k | 12433 | 0.8841 | 0.8878 | -0.0037 | -0.0052 |

**Target vs control (H1):** ΔAUROC target -0.0043, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0037.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
