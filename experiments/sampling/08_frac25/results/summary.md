# Data amount: Arm 0 on 25% of training patients (plan run D2)

`08_frac25` · generated 2026-12-07T21:35:43

Reference sampler on a nested 25% patient subset (subset_seed 0); same 5M contexts and steps (H2).

## Training

- steps: 72899 · wall time: 2.66 h
- best tuning loss 0.04504 at step 33851 (final 0.04651)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_frac25"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 292 | 848 | 1801 | 6088 | 292 | 868 |
| 500-2000 | 1956 | 5012 | 9030 | 28296 | 1988 | 5162 |
| 2000-10000 | 6252 | 15320 | 28379 | 86972 | 6386 | 15563 |
| 10000-inf | 44512 | 97092 | 165873 | 493886 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 140.7, p99 169, max 193
- positive codes per window (case-mix density): 185.7 (baseline 187.3)

### Sampling strategies

- strategies: `[{"fraction": 0.25, "name": "patient_fraction", "subset_seed": 0}]`
- distinct subjects: 35,543; contexts per subject: {'max': 193, 'mean': 140.67467574487242, 'p99': 169.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8186 (baseline 0.8422, paper 0.8489); Δ = -0.0236; better on 1, worse on 37 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.8911 | 0.9253 | -0.0341 | -0.0002 |
| 100-500 | 8696 | 0.9214 | 0.9426 | -0.0212 | -0.0005 |
| 500-2k | 22531 | 0.9315 | 0.9471 | -0.0156 | -0.0026 |
| 2k-10k | 22980 | 0.9230 | 0.9372 | -0.0142 | -0.0080 |
| >=10k | 12433 | 0.8872 | 0.9008 | -0.0136 | -0.0219 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
