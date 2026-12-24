# Data amount: Arm 0 on 10% of training patients (plan run D1)

`07_frac10` · generated 2026-12-07T20:54:07

Reference sampler on a nested 10% patient subset (subset_seed 0); same 5M contexts and steps (H2).

## Training

- steps: 62499 · wall time: 2.32 h
- best tuning loss 0.04687 at step 10415 (final 0.05133)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_frac10"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 294 | 871 | 1834 | 5993 | 292 | 868 |
| 500-2000 | 1945 | 5055 | 9126 | 28544 | 1988 | 5162 |
| 2000-10000 | 6262 | 15398 | 28814 | 88344 | 6386 | 15563 |
| 10000-inf | 45616 | 98224 | 168742 | 498256 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 351.7, p99 396, max 428
- positive codes per window (case-mix density): 187.0 (baseline 187.3)

### Sampling strategies

- strategies: `[{"fraction": 0.1, "name": "patient_fraction", "subset_seed": 0}]`
- distinct subjects: 14,217; contexts per subject: {'max': 428, 'mean': 351.69163677287753, 'p99': 396.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.7873 (baseline 0.8422, paper 0.8489); Δ = -0.0550; better on 0, worse on 38 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8692 | 0.9253 | -0.0561 | -0.0003 |
| 100-500 | 8696 | 0.8935 | 0.9426 | -0.0492 | -0.0011 |
| 500-2k | 22531 | 0.9091 | 0.9471 | -0.0380 | -0.0059 |
| 2k-10k | 22980 | 0.9038 | 0.9372 | -0.0334 | -0.0175 |
| >=10k | 12433 | 0.8720 | 0.9008 | -0.0288 | -0.0454 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
