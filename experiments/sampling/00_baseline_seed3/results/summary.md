# Arm 0 (reference sampler), seed 3 of 3 (training seed 140801)

`00_baseline_seed3` · generated 2026-12-03T02:43:17

Identical to 00_baseline (same 5M reference labels, 6 layers, paper Table 3 hyper-parameters); only the
training seed differs (140801 instead of 140799). Measures seed-to-seed noise of Arm 0 (review 7.2 / 7.6).

## Training

- steps: 104149 · wall time: 3.81 h
- best tuning loss 0.04238 at step 91143 (final 0.04240)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140801, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

_pending_

## Table 7 (38 ICU tasks)

- mean AUROC 0.8438 (baseline 0.8422, paper 0.8489); Δ = 0.0015; better on 27, worse on 11 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9225 | 0.9253 | -0.0028 | -0.0000 |
| 100-500 | 8696 | 0.9425 | 0.9426 | -0.0002 | 0.0000 |
| 500-2k | 22531 | 0.9475 | 0.9471 | 0.0004 | 0.0001 |
| 2k-10k | 22980 | 0.9376 | 0.9372 | 0.0004 | 0.0004 |
| >=10k | 12433 | 0.9016 | 0.9008 | 0.0008 | 0.0018 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
