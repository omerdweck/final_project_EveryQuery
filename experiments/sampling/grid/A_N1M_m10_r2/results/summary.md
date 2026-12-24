# Method A, N = 1M, m = x10, r = 2%

`A_N1M_m10_r2` · generated 2026-12-14T23:29:45

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 2% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.84 h
- best tuning loss 0.04703 at step 14576 (final 0.04724)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m10_r2"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 112 | 433 | 1163 | 3707 | 59 | 173 |
| 500-2000 | 588 | 1992 | 4918 | 15314 | 401 | 1041 |
| 2000-10000 | 1798 | 6135 | 15128 | 47288 | 1284 | 3132 |
| 10000-inf | 12627 | 36464 | 77667 | 228708 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.1, p99 39, max 184
- positive codes per window (case-mix density): 369.1 (baseline 187.5)
- anchor check: 98.4% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.02, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 10, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 140,688; contexts per subject: {'max': 184, 'mean': 7.107926759922666, 'p99': 39.0}

### Anchoring

- 462,174 anchored contexts (46.2%); 8675 target codes, 0 control codes; fallbacks 232; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.3, q25% 5.8, q50% 36.0, q75% 151.3, q90% 436.2
- anchored contexts per (subject, code): {'max': 8, 'mean': 1.06395850742764, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.7948 (baseline 0.8062, paper 0.8489); Δ = -0.0114; better on 9, worse on 29 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8952 | 0.8978 | -0.0026 | -0.0000 |
| 100-500 | 8696 | 0.9160 | 0.9260 | -0.0100 | -0.0002 |
| 500-2k | 22531 | 0.9246 | 0.9328 | -0.0082 | -0.0014 |
| 2k-10k | 22980 | 0.9146 | 0.9232 | -0.0086 | -0.0046 |
| >=10k | 12433 | 0.8773 | 0.8878 | -0.0105 | -0.0158 |

**Target vs control (H1):** ΔAUROC target -0.0086, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0105.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
