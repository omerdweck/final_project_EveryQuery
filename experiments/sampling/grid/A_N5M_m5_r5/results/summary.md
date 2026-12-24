# Method A, N = 5M, m = x5, r = 5%

`A_N5M_m5_r5` · generated 2026-12-15T07:09:07

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 5% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 3.9 h
- best tuning loss 0.04516 at step 93747 (final 0.04531)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m5_r5"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 516 | 2101 | 5539 | 17565 | 292 | 868 |
| 500-2000 | 2862 | 9663 | 23548 | 72132 | 1988 | 5162 |
| 2000-10000 | 9244 | 30704 | 74245 | 229247 | 6386 | 15563 |
| 10000-inf | 65289 | 184320 | 387217 | 1128200 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 178, max 813
- positive codes per window (case-mix density): 362.4 (baseline 187.3)
- anchor check: 98.6% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.05, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 813, 'mean': 35.16891630501298, 'p99': 178.0}

### Anchoring

- 2,153,414 anchored contexts (43.1%); 11038 target codes, 0 control codes; fallbacks 693; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.0, q75% 151.2, q90% 437.0
- anchored contexts per (subject, code): {'max': 22, 'mean': 1.1428427378160457, 'p99': 3.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8300 (baseline 0.8422, paper 0.8489); Δ = -0.0123; better on 7, worse on 31 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9110 | 0.9253 | -0.0143 | -0.0001 |
| 100-500 | 8696 | 0.9337 | 0.9426 | -0.0090 | -0.0003 |
| 500-2k | 22531 | 0.9405 | 0.9471 | -0.0066 | -0.0013 |
| 2k-10k | 22980 | 0.9303 | 0.9372 | -0.0069 | -0.0050 |
| >=10k | 12433 | 0.8926 | 0.9008 | -0.0082 | -0.0151 |

**Target vs control (H1):** ΔAUROC target -0.0073, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0082.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
