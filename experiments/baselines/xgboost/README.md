# Task-specific XGBoost baselines (Table 7, MIMIC-IV v3.1)

The literature review (Section 5, H1) defines a **weak event** as a code with prevalence < 1% *or* one on
which EveryQuery Arm 0 has a lower AUROC than a task-specific XGBoost model (the 95% bootstrap CI of the
difference entirely below 0). This folder builds those XGBoost models and that comparison.

| step | what | where |
|---|---|---|
| cohorts | ICU stays still ongoing 24h after admission (`in_icu`), train / tuning / held-out | `eval/build_icu24h_contexts.py` |
| labels | the same 38 designed tasks, labeled by EveryQuery's own labeler on train and tuning; held-out = the frozen grid Arm 0 was scored on | `EQ_generate_evaluation_query_sequences` |
| features | counts of every code in the last 24h / 7d / whole history, strictly before the prediction time; age; event counts. Lab values are already binned into the codes. Vocabulary fitted on train (>= 20 contexts) | [build_features.py](build_features.py) |
| models | one XGBoost per task (EveryQuery's TASK_KEY), no class re-weighting, early stopping on tuning AUROC | [train_eval.py](train_eval.py) |
| metrics | `EQ_evaluate_multitask` (identical metric code to Arm 0) | |
| comparison | EQ vs XGB on the same rows: AUROC, AUPRC, P@1%/5%, Brier, calibration slope/intercept; ΔAUROC with a patient-clustered paired bootstrap; `weak_event` flag | [compare_eq_xgb.py](compare_eq_xgb.py) |
| explanations | top-30 features per task by mean \|TreeSHAP\| (1,000 held-out rows) for the interpretability comparison | `results/xgb_shap_top.parquet` |

```bash
sbatch --chdir=experiments/baselines/xgboost/logs experiments/baselines/xgboost/xgb.sbatch   # CPU, ~1-3 h
```

Results: `results/eq_vs_xgb.md` / `.csv` (per-task comparison and weak-event list), `results/xgb_vs_paper.csv`.
Environment: `envs/xgb` (uv venv: xgboost-cpu, polars, scikit-learn), kept apart from the pinned EveryQuery venv.
