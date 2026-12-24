# Arm 0 (reference sampler), sampling seed 2 (plan run R0-4)

`00_baseline_lseed2` · generated 2026-12-07T22:52:20

Reference sampler with sampling seed 2 (new training contexts); training seed 140799 as in 00_baseline, so the
difference to 00_baseline is sampling noise only. Step checkpoints give the Arm 0 learning curve.

## Training

- steps: 104149 · wall time: 4.95 h
- best tuning loss 0.04709 at step 62499 (final 0.04716)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_baseline_lseed2"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 292 | 864 | 1867 | 6136 | 292 | 868 |
| 500-2000 | 1992 | 5155 | 9260 | 28988 | 1988 | 5162 |
| 2000-10000 | 6389 | 15514 | 28832 | 88122 | 6386 | 15563 |
| 10000-inf | 45342 | 99460 | 168100 | 499876 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 50, max 65
- positive codes per window (case-mix density): 187.2 (baseline 187.3)

### Sampling strategies

- strategies: `[]`
- distinct subjects: 142,171; contexts per subject: {'max': 65, 'mean': 35.16891630501298, 'p99': 50.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8217 (baseline 0.8422, paper 0.8489); Δ = -0.0206; better on 3, worse on 35 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9158 | 0.9253 | -0.0095 | -0.0000 |
| 100-500 | 8696 | 0.9404 | 0.9426 | -0.0022 | -0.0001 |
| 500-2k | 22531 | 0.9454 | 0.9471 | -0.0017 | -0.0004 |
| 2k-10k | 22980 | 0.9353 | 0.9372 | -0.0019 | -0.0012 |
| >=10k | 12433 | 0.8983 | 0.9008 | -0.0024 | -0.0048 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
