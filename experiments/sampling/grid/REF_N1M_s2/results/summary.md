# Reference sampler, N = 1M prompts, sampling seed 2, training seed 140800

`REF_N1M_s2` · generated 2026-12-14T18:23:43

Arm 0 at budget N = 1M (METHOD_A_GRID_PLAN.md). The _s2 run changes both seeds: the noise level at this budget.

## Training

- steps: 20799 · wall time: 0.79 h
- best tuning loss 0.04397 at step 19776 (final 0.04398)
- baseline: best tuning loss 0.04418 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140800, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/REF_N1M_s2"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 59 | 173 | 375 | 1236 | 59 | 173 |
| 500-2000 | 402 | 1026 | 1866 | 5816 | 401 | 1041 |
| 2000-10000 | 1290 | 3095 | 5814 | 17730 | 1284 | 3132 |
| 10000-inf | 9144 | 19874 | 33656 | 100094 | 9132 | 19948 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 7.0, p99 14, max 20
- positive codes per window (case-mix density): 187.6 (baseline 187.5)

### Sampling strategies

- strategies: `[]`
- distinct subjects: 142,041; contexts per subject: {'max': 20, 'mean': 7.040220781323702, 'p99': 14.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8103 (baseline 0.8062, paper 0.8489); Δ = 0.0040; better on 20, worse on 18 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9017 | 0.8978 | 0.0038 | 0.0000 |
| 100-500 | 8696 | 0.9278 | 0.9260 | 0.0018 | 0.0000 |
| 500-2k | 22531 | 0.9339 | 0.9328 | 0.0011 | 0.0002 |
| 2k-10k | 22980 | 0.9243 | 0.9232 | 0.0011 | 0.0008 |
| >=10k | 12433 | 0.8888 | 0.8878 | 0.0010 | 0.0016 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
