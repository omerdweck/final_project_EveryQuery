# Method A, N = 1M, m = x10, r = 1%

`A_N1M_m10_r1` · generated 2026-12-14T22:35:47

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 1% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N1M).

## Training

- steps: 20799 · wall time: 0.87 h
- best tuning loss 0.04531 at step 19776 (final 0.04533)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N1M_m10_r1"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 85 | 288 | 727 | 2317 | 59 | 173 |
| 500-2000 | 484 | 1438 | 3165 | 9824 | 401 | 1041 |
| 2000-10000 | 1474 | 4332 | 9474 | 29535 | 1284 | 3132 |
| 10000-inf | 10299 | 25882 | 50602 | 151210 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.0, p99 21, max 99
- positive codes per window (case-mix density): 258.5 (baseline 187.5)
- anchor check: 98.4% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 10, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 141,875; contexts per subject: {'max': 99, 'mean': 7.048458149779735, 'p99': 21.0}

### Anchoring

- 183,132 anchored contexts (18.3%); 5966 target codes, 0 control codes; fallbacks 107; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 35.9, q75% 150.5, q90% 437.0
- anchored contexts per (subject, code): {'max': 6, 'mean': 1.0637375914125895, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8064 (baseline 0.8062, paper 0.8489); Δ = 0.0002; better on 12, worse on 26 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8948 | 0.8978 | -0.0031 | -0.0000 |
| 100-500 | 8696 | 0.9197 | 0.9260 | -0.0063 | -0.0001 |
| 500-2k | 22531 | 0.9281 | 0.9328 | -0.0047 | -0.0007 |
| 2k-10k | 22980 | 0.9183 | 0.9232 | -0.0049 | -0.0026 |
| >=10k | 12433 | 0.8822 | 0.8878 | -0.0056 | -0.0081 |

**Target vs control (H1):** ΔAUROC target -0.0053, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0056.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
