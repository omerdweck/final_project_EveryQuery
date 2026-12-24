# Diagnostic: the patients of 02_a_r0.3 without anchoring (plan run A5)

`06_a_subject_matched` · generated 2026-12-08T02:18:45

Same configuration and seed as 02_a_r0.3, so the same subjects are drawn, but each anchored row gets a
prediction time uniform among that subject's eligible ones (subject_only). Patient population of
anchoring without anchoring to the event.

## Training

- steps: 104149 · wall time: 3.8 h
- best tuning loss 0.04369 at step 80727 (final 0.04385)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_r0.3_br_subjonly"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 534 | 2093 | 4861 | 16630 | 292 | 868 |
| 500-2000 | 2860 | 8828 | 19091 | 62348 | 1988 | 5162 |
| 2000-10000 | 8825 | 27366 | 59529 | 193509 | 6386 | 15563 |
| 10000-inf | 71990 | 174669 | 330084 | 985556 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 175, max 1198
- positive codes per window (case-mix density): 316.0 (baseline 187.3)

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 100, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "gamma": -0.5, "max_inside_rounds": 5, "max_per_subject": 10, "n_strata": 10, "name": "anchoring", "num_target_codes": 1000, "p_outside": 0.1, "rate": 0.3, "subject_only": true, "subjects_from": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_r0.3_br_artifacts/train/_anchors.parquet", "target_seed": 0}]`
- distinct subjects: 142,171; contexts per subject: {'max': 1198, 'mean': 35.16891630501298, 'p99': 175.0}

### Anchoring

- 1,497,812 anchored contexts (30.0%); 1000 target codes, 4403 control codes; fallbacks 1,074; targets at cap 171
- lookback from prediction time to the anchor event (days): q10% 1.4, q25% 6.8, q50% 42.7, q75% 174.0, q90% 525.6
- anchored contexts per (subject, code): {'max': 95, 'mean': 3.422701897347187, 'p99': 21.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8378 (baseline 0.8422, paper 0.8489); Δ = -0.0044; better on 12, worse on 26 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9164 | 0.9253 | -0.0089 | -0.0000 |
| 100-500 | 8696 | 0.9393 | 0.9426 | -0.0033 | -0.0001 |
| 500-2k | 22531 | 0.9449 | 0.9471 | -0.0023 | -0.0005 |
| 2k-10k | 22980 | 0.9346 | 0.9372 | -0.0026 | -0.0018 |
| >=10k | 12433 | 0.8974 | 0.9008 | -0.0034 | -0.0065 |

**Target vs control (H1):** ΔAUROC target -0.0025, control -0.0026; difference +0.0001 (95% CI -0.0003 to +0.0005); common codes (≥10k) ΔAUROC -0.0034.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
