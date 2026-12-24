# Method A, N = 1M, m = x5, r = 10%

`A_N1M_m5_r10` · generated 2026-12-14T22:10:02

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 10% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.85 h
- best tuning loss 0.04968 at step 18216 (final 0.04982)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m5_r10"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 136 | 603 | 1591 | 4987 | 59 | 173 |
| 500-2000 | 689 | 2520 | 6550 | 19998 | 401 | 1041 |
| 2000-10000 | 2280 | 8235 | 21123 | 64006 | 1284 | 3132 |
| 10000-inf | 17298 | 50794 | 109391 | 314435 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.4, p99 55, max 267
- positive codes per window (case-mix density): 484.4 (baseline 187.5)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.1, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 135,178; contexts per subject: {'max': 267, 'mean': 7.397653464321118, 'p99': 55.23000000001048}

### Anchoring

- 714,173 anchored contexts (71.4%); 12288 target codes, 0 control codes; fallbacks 163; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.3, q75% 152.1, q90% 439.9
- anchored contexts per (subject, code): {'max': 8, 'mean': 1.0295914204198966, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.7946 (baseline 0.8062, paper 0.8489); Δ = -0.0117; better on 9, worse on 29 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8834 | 0.8978 | -0.0144 | -0.0001 |
| 100-500 | 8696 | 0.9091 | 0.9260 | -0.0169 | -0.0003 |
| 500-2k | 22531 | 0.9209 | 0.9328 | -0.0119 | -0.0016 |
| 2k-10k | 22980 | 0.9126 | 0.9232 | -0.0107 | -0.0054 |
| >=10k | 12433 | 0.8745 | 0.8878 | -0.0133 | -0.0191 |

**Target vs control (H1):** ΔAUROC target -0.0123, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0133.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
