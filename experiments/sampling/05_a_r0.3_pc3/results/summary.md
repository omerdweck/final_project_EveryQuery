# Method A, rho 0.3, at most 3 anchors per patient-code pair (plan run A4)

`05_a_r0.3_pc3` · generated 2026-12-08T01:37:45

As 02_a_r0.3 with max_per_subject_code 3 (the per-code budget becomes 3 x its subjects).

## Training

- steps: 104149 · wall time: 3.78 h
- best tuning loss 0.04500 at step 70311 (final 0.04510)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_r0.3_br_pc3"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 691 | 2564 | 6128 | 17941 | 292 | 868 |
| 500-2000 | 3040 | 9912 | 22824 | 69096 | 1988 | 5162 |
| 2000-10000 | 9562 | 30396 | 71394 | 212700 | 6386 | 15563 |
| 10000-inf | 78501 | 193860 | 387304 | 1081284 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 133, max 535
- positive codes per window (case-mix density): 341.7 (baseline 187.3)
- anchor check: 86.2% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 100, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "gamma": -0.5, "max_inside_rounds": 5, "max_per_subject": 10, "max_per_subject_code": 3, "n_strata": 10, "name": "anchoring", "num_target_codes": 1000, "p_outside": 0.1, "rate": 0.3, "target_seed": 0}]`
- distinct subjects: 142,171; contexts per subject: {'max': 535, 'mean': 35.16891630501298, 'p99': 133.0}

### Anchoring

- 1,427,819 anchored contexts (28.6%); 1000 target codes, 4403 control codes; fallbacks 71,067; targets at cap 518
- lookback from prediction time to the anchor event (days): q10% 1.3, q25% 6.2, q50% 42.8, q75% 193.3, q90% 573.0
- anchored contexts per (subject, code): {'max': 3, 'mean': 2.4914089586928565, 'p99': 3.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8271 (baseline 0.8422, paper 0.8489); Δ = -0.0151; better on 6, worse on 32 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8977 | 0.9253 | -0.0276 | -0.0001 |
| 100-500 | 8696 | 0.9317 | 0.9426 | -0.0109 | -0.0004 |
| 500-2k | 22531 | 0.9377 | 0.9471 | -0.0094 | -0.0020 |
| 2k-10k | 22980 | 0.9270 | 0.9372 | -0.0102 | -0.0072 |
| >=10k | 12433 | 0.8894 | 0.9008 | -0.0114 | -0.0215 |

**Target vs control (H1):** ΔAUROC target -0.0102, control -0.0101; difference -0.0000 (95% CI -0.0006 to +0.0005); common codes (≥10k) ΔAUROC -0.0114.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
