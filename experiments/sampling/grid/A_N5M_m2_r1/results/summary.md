# Method A, N = 5M, m = x2, r = 1%

`A_N5M_m2_r1` · generated 2026-12-15T04:51:35

Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
< 1% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N (../00_baseline).

## Training

- steps: 104149 · wall time: 2.45 h
- best tuning loss 0.04255 at step 98955 (final 0.04256)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/A_N5M_m2_r1"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 309 | 936 | 2060 | 6742 | 292 | 868 |
| 500-2000 | 2036 | 5396 | 10038 | 31368 | 1988 | 5162 |
| 2000-10000 | 6485 | 16146 | 31031 | 94572 | 6386 | 15563 |
| 10000-inf | 46002 | 102868 | 177886 | 527280 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 51, max 87
- positive codes per window (case-mix density): 195.1 (baseline 187.3)
- anchor check: 98.4% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 1, "bracket_position": true, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "max_per_subject": 1000000000.0, "multiplier": 2, "name": "anchoring", "p_outside": 0.0, "q0_path": "/home/omerdw/final_project/data/v3.1/reference_q0.parquet"}]`
- distinct subjects: 142,171; contexts per subject: {'max': 87, 'mean': 35.16891630501298, 'p99': 51.0}

### Anchoring

- 101,954 anchored contexts (2.0%); 5966 target codes, 0 control codes; fallbacks 48; targets at cap 0
- lookback from prediction time to the anchor event (days): q10% 1.2, q25% 5.8, q50% 35.8, q75% 150.7, q90% 431.5
- anchored contexts per (subject, code): {'max': 4, 'mean': 1.0349714239308083, 'p99': 2.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8410 (baseline 0.8422, paper 0.8489); Δ = -0.0012; better on 24, worse on 14 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9211 | 0.9253 | -0.0042 | -0.0000 |
| 100-500 | 8696 | 0.9417 | 0.9426 | -0.0009 | -0.0000 |
| 500-2k | 22531 | 0.9469 | 0.9471 | -0.0003 | -0.0001 |
| 2k-10k | 22980 | 0.9368 | 0.9372 | -0.0004 | -0.0001 |
| >=10k | 12433 | 0.9006 | 0.9008 | -0.0002 | 0.0003 |

**Target vs control (H1):** ΔAUROC target -0.0006, control +nan; difference +nan (95% CI +nan to +nan); common codes (≥10k) ΔAUROC -0.0002.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
