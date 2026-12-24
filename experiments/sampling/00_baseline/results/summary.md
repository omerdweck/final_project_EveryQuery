# Baseline: reference sampler (patient-uniform), MIMIC-IV v3.1

`00_baseline` · generated 2026-12-08T02:18:44

EQ-multitask (EveryQuery commit 13d7df8) trained with the paper's Table 3 hyper-parameters on 5M
training contexts from the reference sampler: subjects uniform, prediction times uniform, window
starts/ends and clause codes uniform over all 21,071 ontology nodes. Produced by the shared pipeline
slurm/pipeline/01_etl -> 02_process -> 03_labels -> 04_train -> 05_eval (MIMIC_VERSION=3.1).
Every sampling experiment is compared against this run.

## Training

- steps: 104149 · wall time: 3.78 h
- best tuning loss 0.04241 at step 85935 (final 0.04242)
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/multitask_tasks"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |
|---|---|---|---|---|---|---|
| 100-500 | 292 | 868 | 1871 | 6123 | – | – |
| 500-2000 | 1988 | 5162 | 9290 | 29011 | – | – |
| 2000-10000 | 6386 | 15563 | 28842 | 88336 | – | – |
| 10000-inf | 45402 | 99794 | 168393 | 499300 | – | – |

(median positive windows per code, all codes of the band)

- contexts per subject: mean 35.2, p99 50, max 67
- positive codes per window (case-mix density): 187.3

## Table 7 (38 ICU tasks)

- mean AUROC 0.8422 (baseline –, paper 0.8489); Δ = –; better on –, worse on – tasks

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9253 | – | – | – |
| 100-500 | 8696 | 0.9426 | – | – | – |
| 500-2k | 22531 | 0.9471 | – | – | – |
| 2k-10k | 22980 | 0.9372 | – | – | – |
| >=10k | 12433 | 0.9008 | – | – | – |

