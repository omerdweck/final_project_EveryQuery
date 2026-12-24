# Method A, rho 0.1 (plan run A3)

`04_a_r0.1` · generated 2026-12-07T23:49:00

As 02_a_r0.3 with rho = 0.1.

## Training

- steps: 104149 · wall time: 3.8 h
- best tuning loss 0.04371 at step 104163 (final 0.04371)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_r0.1_br"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 506 | 1579 | 3688 | 11244 | 292 | 868 |
| 500-2000 | 2404 | 7102 | 14804 | 44832 | 1988 | 5162 |
| 2000-10000 | 7596 | 21458 | 45399 | 137350 | 6386 | 15563 |
| 10000-inf | 55986 | 132664 | 249427 | 711552 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 84, max 475
- positive codes per window (case-mix density): 245.3 (baseline 187.3)
- anchor check: 88.7% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 100, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "gamma": -0.5, "max_inside_rounds": 5, "max_per_subject": 10, "n_strata": 10, "name": "anchoring", "num_target_codes": 1000, "p_outside": 0.1, "rate": 0.1, "target_seed": 0}]`
- distinct subjects: 142,171; contexts per subject: {'max': 475, 'mean': 35.16891630501298, 'p99': 84.0}

### Anchoring

- 498,841 anchored contexts (10.0%); 1000 target codes, 4403 control codes; fallbacks 413; targets at cap 10
- lookback from prediction time to the anchor event (days): q10% 1.4, q25% 6.8, q50% 42.5, q75% 173.7, q90% 523.9
- anchored contexts per (subject, code): {'max': 46, 'mean': 2.073053762815265, 'p99': 13.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8338 (baseline 0.8422, paper 0.8489); Δ = -0.0084; better on 7, worse on 31 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9165 | 0.9253 | -0.0088 | -0.0001 |
| 100-500 | 8696 | 0.9372 | 0.9426 | -0.0054 | -0.0002 |
| 500-2k | 22531 | 0.9425 | 0.9471 | -0.0046 | -0.0011 |
| 2k-10k | 22980 | 0.9319 | 0.9372 | -0.0053 | -0.0038 |
| >=10k | 12433 | 0.8955 | 0.9008 | -0.0053 | -0.0097 |

**Target vs control (H1):** ΔAUROC target -0.0048, control -0.0050; difference +0.0002 (95% CI -0.0003 to +0.0006); common codes (≥10k) ΔAUROC -0.0053.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
