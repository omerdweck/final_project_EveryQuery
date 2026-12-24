# Method A, rho 0.2 (plan run A2)

`03_a_r0.2` · generated 2026-12-07T22:58:21

As 02_a_r0.3 with rho = 0.2.

## Training

- steps: 104149 · wall time: 3.78 h
- best tuning loss 0.04433 at step 78123 (final 0.04449)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_r0.2_br"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 719 | 2268 | 5417 | 16265 | 292 | 868 |
| 500-2000 | 2730 | 8802 | 19699 | 60351 | 1988 | 5162 |
| 2000-10000 | 8738 | 26896 | 61169 | 185004 | 6386 | 15563 |
| 10000-inf | 67170 | 168798 | 334226 | 940562 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 130, max 815
- positive codes per window (case-mix density): 304.7 (baseline 187.3)
- anchor check: 88.7% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 100, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "gamma": -0.5, "max_inside_rounds": 5, "max_per_subject": 10, "n_strata": 10, "name": "anchoring", "num_target_codes": 1000, "p_outside": 0.1, "rate": 0.2, "target_seed": 0}]`
- distinct subjects: 142,171; contexts per subject: {'max': 815, 'mean': 35.16891630501298, 'p99': 130.0}

### Anchoring

- 998,785 anchored contexts (20.0%); 1000 target codes, 4403 control codes; fallbacks 737; targets at cap 95
- lookback from prediction time to the anchor event (days): q10% 1.4, q25% 6.8, q50% 42.4, q75% 173.2, q90% 521.9
- anchored contexts per (subject, code): {'max': 75, 'mean': 2.7820456754806955, 'p99': 18.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8308 (baseline 0.8422, paper 0.8489); Δ = -0.0114; better on 7, worse on 31 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9037 | 0.9253 | -0.0216 | -0.0001 |
| 100-500 | 8696 | 0.9327 | 0.9426 | -0.0100 | -0.0003 |
| 500-2k | 22531 | 0.9390 | 0.9471 | -0.0082 | -0.0017 |
| 2k-10k | 22980 | 0.9287 | 0.9372 | -0.0085 | -0.0058 |
| >=10k | 12433 | 0.8915 | 0.9008 | -0.0092 | -0.0165 |

**Target vs control (H1):** ΔAUROC target -0.0089, control -0.0090; difference +0.0001 (95% CI -0.0005 to +0.0006); common codes (≥10k) ΔAUROC -0.0092.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
