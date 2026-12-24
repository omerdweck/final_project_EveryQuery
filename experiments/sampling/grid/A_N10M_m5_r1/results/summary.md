# Method A, N = 10M, m = x5, r = 1%

`A_N10M_m5_r1` · generated 2026-12-17T21:32:46

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 1% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (REF_N10M).

## Training

- steps: 208299 · wall time: 9.75 h
- best tuning loss 0.04287 at step 171870 (final 0.04299)
- baseline: best tuning loss 0.04244 at step 156246
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N10M_m5_r1"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 708 | 2241 | 5323 | 17147 | 593 | 1742 |
| 500-2000 | 4360 | 12192 | 24501 | 76406 | 3990 | 10330 |
| 2000-10000 | 13661 | 36418 | 74668 | 228714 | 12823 | 31006 |
| 10000-inf | 96327 | 223403 | 411700 | 1221180 | 90950 | 199116 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 70.3, p99 127, max 395
- positive codes per window (case-mix density): 218.6 (baseline 187.3)
- anchor check: 98.4% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 395, 'mean': 70.33783261002596, 'p99': 127.0}

### Anchoring

- 811,817 anchored contexts (8.1%); 5966 target codes, 0 control codes; fallbacks 412; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.7, q50% 36.1, q75% 150.7, q90% 434.8
- anchored contexts per (subject, code): {'max': 22, 'mean': 1.2724903013440965, 'p99': 4.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8448 (baseline 0.8486, paper 0.8489); Δ = -0.0037; better on 14, worse on 24 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9246 | 0.9288 | -0.0042 | -0.0000 |
| 100-500 | 8696 | 0.9418 | 0.9430 | -0.0012 | -0.0001 |
| 500-2k | 22531 | 0.9467 | 0.9486 | -0.0019 | -0.0004 |
| 2k-10k | 22980 | 0.9365 | 0.9386 | -0.0021 | -0.0014 |
| >=10k | 12433 | 0.8999 | 0.9019 | -0.0020 | -0.0032 |

**Target vs control (H1):** ΔAUROC target -0.0018, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0020.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
