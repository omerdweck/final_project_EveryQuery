# Method A (Arm 1): rare-event-anchored window sampling, reference windows

`01_method_a` · generated 2026-12-03T00:26:34

30% of the 5M training contexts are anchored on an occurrence of one of 1,000 randomly chosen,
prevalence-stratified rare target codes (>= 100 eligible train subjects and prevalence < 1%),
drawn with q(c) ∝ pi_c^-0.5 and capped at 10 anchored contexts per eligible subject. The event
sits inside one of the context's own (unchanged) finite windows at position ~U(0,1); 10% of the
anchors are placed after the window end (p_outside). The rest of the band is the control group.
Windows, clauses, labels, model (6 layers, as Arm 0) and training are identical to the baseline.

## Training

- steps: 104149 · wall time: 3.78 h
- best tuning loss 0.04474 at step 83331 (final 0.04477)
- baseline: best tuning loss 0.04241 at step 85935
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks_m1a_rho0.3_g-0.5_po0.1"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 869 | 2795 | 6800 | 20195 | 292 | 868 |
| 500-2000 | 3019 | 10111 | 23684 | 72601 | 1988 | 5162 |
| 2000-10000 | 9635 | 31508 | 75194 | 225622 | 6386 | 15563 |
| 10000-inf | 77952 | 200424 | 407296 | 1142568 | 45402 | 99794 |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 168, max 953
- positive codes per window (case-mix density): 356.5 (baseline 187.3)
- anchor check: 88.0% of anchors inside their window; positive label given inside = 1.000

### Sampling strategies

- strategies: `[{"band_max_prevalence": 0.01, "band_min_subjects": 100, "exclude_prefixes": ["TIMELINE", "MEDS_BIRTH"], "gamma": -0.5, "max_inside_rounds": 5, "max_per_subject": 10, "n_strata": 10, "name": "anchoring", "num_target_codes": 1000, "p_outside": 0.1, "rate": 0.3, "target_seed": 0}]`
- distinct subjects: 142,171; contexts per subject: {'max': 953, 'mean': 35.16891630501298, 'p99': 168.0}

### Anchoring

- 1,497,812 anchored contexts (30.0%); 1000 target codes, 4403 control codes; fallbacks 1,074; targets at cap 171
- lookback from prediction time to the anchor event (days): q10% 0.9, q25% 4.8, q50% 36.3, q75% 164.1, q90% 503.2
- anchored contexts per (subject, code): {'max': 70, 'mean': 3.3935134522798074, 'p99': 20.0}

## Table 7 (38 ICU tasks)

- mean AUROC 0.8351 (baseline 0.8422, paper 0.8489); Δ = -0.0071; better on 8, worse on 30 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9069 | 0.9253 | -0.0184 | -0.0001 |
| 100-500 | 8696 | 0.9331 | 0.9426 | -0.0096 | -0.0004 |
| 500-2k | 22531 | 0.9388 | 0.9471 | -0.0083 | -0.0018 |
| 2k-10k | 22980 | 0.9284 | 0.9372 | -0.0088 | -0.0063 |
| >=10k | 12433 | 0.8912 | 0.9008 | -0.0096 | -0.0180 |

**Target vs control (H1):** ΔAUROC target -0.0090, control -0.0090; difference -0.0001 (95% CI -0.0006 to +0.0005); common codes (≥10k) ΔAUROC -0.0096.

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)

### Along training

![steps](figures/panel_auroc_by_step.png)
