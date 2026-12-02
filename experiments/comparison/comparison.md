# Comparison of experiments

| run | kind | best tuning loss | Table 7 AUROC | Δ vs baseline | panel AUROC 100–500 | 500–2k | 2k–10k | ≥10k | target−control ΔAUROC (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline | sampling | 0.04241 | 0.8422 | – | – | – | – | – | – |

![training curves](figures/training_curves.png)

![headline](figures/headline_metrics.png)

Each run's own report: `experiments/<kind>/<id>/results/summary.md`.