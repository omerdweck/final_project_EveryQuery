# Data amount: Arm 0 on 50% of training patients (plan run D3)

`09_frac50` · generated 2026-12-07T21:56:14

Reference sampler on a nested 50% patient subset (subset_seed 0); same 5M contexts and steps (H2).

## Training

- steps: 98949 · wall time: 3.67 h
- best tuning loss 0.04373 at step 46871 (final 0.04409)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_frac50"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 301 | 857 | 1862 | 6195 | 292 | 868 |
| 500-2000 | 1987 | 5168 | 9287 | 29130 | 1988 | 5162 |
| 2000-10000 | 6384 | 15471 | 28726 | 88162 | 6386 | 15563 |
| 10000-inf | 45336 | 98758 | 167779 | 498695 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 70.3, p99 91, max 109
- positive codes per window (case-mix density): 187.4 (baseline 187.3)

### Sampling strategies

- strategies: `[{"fraction": 0.5, "name": "patient_fraction", "subset_seed": 0}]`
- distinct subjects: 71,086; contexts per subject: {'max': 109, 'mean': 70.33733787243621, 'p99': 91.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8336 (baseline 0.8422, paper 0.8489); Δ = -0.0087; better on 6, worse on 32 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9103 | 0.9253 | -0.0150 | -0.0001 |
| 100-500 | 8696 | 0.9326 | 0.9426 | -0.0101 | -0.0003 |
| 500-2k | 22531 | 0.9393 | 0.9471 | -0.0078 | -0.0014 |
| 2k-10k | 22980 | 0.9300 | 0.9372 | -0.0072 | -0.0042 |
| >=10k | 12433 | 0.8936 | 0.9008 | -0.0072 | -0.0118 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
