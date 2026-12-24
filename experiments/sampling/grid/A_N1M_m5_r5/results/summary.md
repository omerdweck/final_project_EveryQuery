# Method A, N = 1M, m = x5, r = 5%

`A_N1M_m5_r5` · generated 2026-12-14T18:23:45

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 5% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.78 h
- best tuning loss 0.04677 at step 16656 (final 0.04714)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m5_r5"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 104 | 422 | 1105 | 3523 | 59 | 173 |
| 500-2000 | 575 | 1936 | 4678 | 14400 | 401 | 1041 |
| 2000-10000 | 1853 | 6135 | 14793 | 45850 | 1284 | 3132 |
| 10000-inf | 13010 | 36872 | 77183 | 225318 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.1, p99 36, max 194
- positive codes per window (case-mix density): 361.7 (baseline 187.5)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.05, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 140,963; contexts per subject: {'max': 194, 'mean': 7.094060143441896, 'p99': 36.0}

### Anchoring

- 430,074 anchored contexts (43.0%); 11038 target codes, 0 control codes; fallbacks 133; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.0, q75% 151.0, q90% 438.1
- anchored contexts per (subject, code): {'max': 5, 'mean': 1.0287153555991952, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.7982 (baseline 0.8062, paper 0.8489); Δ = -0.0081; better on 6, worse on 32 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8914 | 0.8978 | -0.0064 | -0.0000 |
| 100-500 | 8696 | 0.9147 | 0.9260 | -0.0113 | -0.0002 |
| 500-2k | 22531 | 0.9241 | 0.9328 | -0.0087 | -0.0012 |
| 2k-10k | 22980 | 0.9151 | 0.9232 | -0.0082 | -0.0041 |
| >=10k | 12433 | 0.8779 | 0.8878 | -0.0099 | -0.0140 |

**Target vs control (H1):** ΔAUROC target -0.0090, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0099.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
