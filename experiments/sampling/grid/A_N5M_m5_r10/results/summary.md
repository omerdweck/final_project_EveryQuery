# Method A, N = 5M, m = x5, r = 10%

`A_N5M_m5_r10` · generated 2026-12-15T12:44:41

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 10% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 4.28 h
- best tuning loss 0.04761 at step 91143 (final 0.04761)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m5_r10"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 688 | 3005 | 7910 | 25062 | 292 | 868 |
| 500-2000 | 3450 | 12604 | 32775 | 100286 | 1988 | 5162 |
| 2000-10000 | 11358 | 41328 | 105493 | 321048 | 6386 | 15563 |
| 10000-inf | 86087 | 254492 | 547102 | 1576544 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 269, max 1292
- positive codes per window (case-mix density): 485.3 (baseline 187.3)
- anchor check: 98.5% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.1, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 5, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,170; contexts per subject: {'max': 1292, 'mean': 35.169163677287756, 'p99': 269.0}

### Anchoring

- 3,576,595 anchored contexts (71.5%); 12288 target codes, 0 control codes; fallbacks 821; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.3, q75% 151.8, q90% 438.8
- anchored contexts per (subject, code): {'max': 18, 'mean': 1.1460444492579989, 'p99': 3.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8247 (baseline 0.8422, paper 0.8489); Δ = -0.0175; better on 5, worse on 33 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9060 | 0.9253 | -0.0193 | -0.0001 |
| 100-500 | 8696 | 0.9282 | 0.9426 | -0.0144 | -0.0004 |
| 500-2k | 22531 | 0.9365 | 0.9471 | -0.0106 | -0.0019 |
| 2k-10k | 22980 | 0.9270 | 0.9372 | -0.0102 | -0.0069 |
| >=10k | 12433 | 0.8874 | 0.9008 | -0.0134 | -0.0234 |

**Target vs control (H1):** ΔAUROC target -0.0113, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0134.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
