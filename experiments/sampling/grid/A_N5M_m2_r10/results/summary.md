# Method A, N = 5M, m = x2, r = 10%

`A_N5M_m2_r10` · generated 2026-12-15T09:49:56

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 10% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 3.81 h
- best tuning loss 0.04374 at step 80727 (final 0.04378)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m2_r10"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 383 | 1440 | 3457 | 10905 | 292 | 868 |
| 500-2000 | 2397 | 7212 | 15310 | 47202 | 1988 | 5162 |
| 2000-10000 | 7749 | 22491 | 47897 | 147424 | 6386 | 15563 |
| 10000-inf | 54790 | 135642 | 264352 | 765454 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 95, max 330
- positive codes per window (case-mix density): 261.7 (baseline 187.3)
- anchor check: 98.5% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.1, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 2, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 330, 'mean': 35.16891630501298, 'p99': 95.0}

### Anchoring

- 894,200 anchored contexts (17.9%); 12288 target codes, 0 control codes; fallbacks 185; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 36.4, q75% 151.6, q90% 436.9
- anchored contexts per (subject, code): {'max': 6, 'mean': 1.0367500171013897, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8342 (baseline 0.8422, paper 0.8489); Δ = -0.0080; better on 9, worse on 29 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9142 | 0.9253 | -0.0111 | -0.0000 |
| 100-500 | 8696 | 0.9375 | 0.9426 | -0.0052 | -0.0001 |
| 500-2k | 22531 | 0.9429 | 0.9471 | -0.0042 | -0.0009 |
| 2k-10k | 22980 | 0.9322 | 0.9372 | -0.0050 | -0.0035 |
| >=10k | 12433 | 0.8948 | 0.9008 | -0.0060 | -0.0100 |

**Target vs control (H1):** ΔAUROC target -0.0049, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0060.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
