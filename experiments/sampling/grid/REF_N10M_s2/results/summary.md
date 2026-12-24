# Reference sampler, N = 10M prompts, sampling seed 2, training seed 140800

`REF_N10M_s2` · generated 2026-12-17T05:50:09

Arm 0 at budget N = 10M (METHOD_A_GRID_PLAN.md). The _s2 run changes both seeds: the noise level at this budget.

## Training

- steps: 208299 · wall time: 8.59 h
- best tuning loss 0.04268 at step 145830 (final 0.04288)
- baseline: best tuning loss 0.04244 at step 156246
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140800, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/REF_N10M_s2"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 592 | 1735 | 3755 | 12296 | 593 | 1742 |
| 500-2000 | 4011 | 10352 | 18524 | 58054 | 3990 | 10330 |
| 2000-10000 | 12814 | 31008 | 57684 | 176458 | 12823 | 31006 |
| 10000-inf | 91166 | 198998 | 336610 | 998573 | 90950 | 199116 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 70.3, p99 91, max 114
- positive codes per window (case-mix density): 187.3 (baseline 187.3)

### Sampling strategies

- strategies: `[]`
- distinct subjects: 142,171; contexts per subject: {'max': 114, 'mean': 70.33783261002596, 'p99': 91.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8467 (baseline 0.8486, paper 0.8489); Δ = -0.0018; better on 19, worse on 19 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9258 | 0.9288 | -0.0030 | -0.0000 |
| 100-500 | 8696 | 0.9427 | 0.9430 | -0.0003 | -0.0000 |
| 500-2k | 22531 | 0.9480 | 0.9486 | -0.0006 | -0.0002 |
| 2k-10k | 22980 | 0.9379 | 0.9386 | -0.0007 | -0.0007 |
| >=10k | 12433 | 0.9017 | 0.9019 | -0.0003 | -0.0010 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
