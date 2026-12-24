# Context window 1024 (Reference sampler, N = 1M prompts)

`CTX1024_N1M` · generated 2026-12-24T16:03:53

Same as CTX256_N1M (same label files, seed, 6 layers, 2 epochs); the only change is
datamodule.config.max_seq_len = 1024 instead of 256.

## Training

- steps: 20799 · wall time: 1.96 h
- best tuning loss 0.04267 at step 20816 (final 0.04267)
- baseline: best tuning loss 0.04422 at step 20816
- hyper-parameters: `{"layers": 6, "hidden": 384, "heads": 6, "lr": 0.0005, "weight_decay": 0.05, "batch_size": 96, "max_epochs": 2, "precision": "bf16-mixed", "seed": 140799, "mlp_dropout": 0.0, "task_labels_dir": "/home/omerdw/final_project/data/v3.1/grid/REF_N1M"}`

Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.

![training](figures/training_curves.png)

## Realized training distribution

_pending_

## Table 7 (38 ICU tasks)

- mean AUROC 0.8329 (baseline 0.8090, paper 0.8489); Δ = 0.0239; better on 35, worse on 3 tasks

![table7](figures/table7_delta_auroc.png)

## All-vocabulary panel (held-out, natural distribution)

Tasks = (code, horizon) with ≥10 positives and negatives: 67,526.

| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |
|---|---|---|---|---|---|
| <100 | 886 | 0.9075 | 0.9009 | 0.0066 | 0.0000 |
| 100-500 | 8696 | 0.9346 | 0.9257 | 0.0089 | 0.0003 |
| 500-2k | 22531 | 0.9402 | 0.9328 | 0.0074 | 0.0015 |
| 2k-10k | 22980 | 0.9303 | 0.9231 | 0.0072 | 0.0045 |
| >=10k | 12433 | 0.8956 | 0.8879 | 0.0077 | 0.0118 |

![panel_delta_auroc_by_band.png](figures/panel_delta_auroc_by_band.png)
![panel_delta_auroc_by_horizon.png](figures/panel_delta_auroc_by_horizon.png)
