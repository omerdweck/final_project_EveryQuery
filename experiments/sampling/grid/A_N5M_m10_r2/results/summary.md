# Method A, N = 5M, m = x10, r = 2%

`A_N5M_m10_r2` · generated 2026-12-15T17:56:57

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 2% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 4.08 h
- best tuning loss 0.04591 at step 52079 (final 0.05068)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m10_r2"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 554 | 2183 | 5854 | 18693 | 292 | 868 |
| 500-2000 | 2910 | 9938 | 24680 | 76718 | 1988 | 5162 |
| 2000-10000 | 8979 | 30510 | 76080 | 237458 | 6386 | 15563 |
| 10000-inf | 62763 | 181992 | 390872 | 1145922 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 191, max 971
- positive codes per window (case-mix density): 369.7 (baseline 187.3)
- anchor check: 98.5% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.02, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 10, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 971, 'mean': 35.16891630501298, 'p99': 191.0}

### Anchoring

- 2,313,731 anchored contexts (46.3%); 8675 target codes, 0 control codes; fallbacks 1,088; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 36.1, q75% 150.8, q90% 436.6
- anchored contexts per (subject, code): {'max': 31, 'mean': 1.3099999037485415, 'p99': 4.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8183 (baseline 0.8422, paper 0.8489); Δ = -0.0239; better on 1, worse on 37 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9038 | 0.9253 | -0.0215 | -0.0001 |
| 100-500 | 8696 | 0.9288 | 0.9426 | -0.0138 | -0.0004 |
| 500-2k | 22531 | 0.9361 | 0.9471 | -0.0110 | -0.0022 |
| 2k-10k | 22980 | 0.9256 | 0.9372 | -0.0116 | -0.0077 |
| >=10k | 12433 | 0.8869 | 0.9008 | -0.0139 | -0.0236 |

**Target vs control (H1):** ΔAUROC target -0.0121, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0139.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
