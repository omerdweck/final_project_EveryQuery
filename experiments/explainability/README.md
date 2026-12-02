# שיטות הסברתיות

כל שיטה מקבלת תיקייה `NN_name/` עם אותו מבנה כמו בניסויי הדגימה (ראו [../README.md](../README.md)), למשל:

```
explainability/
├── 01_grouped_occlusion/
├── 02_sparse_autoencoders/
└── 03_counterfactual_interventions/
```

ב־`run.yaml` של ניסוי הסברתיות, `kind: explainability`. השדה `run_dir` מצביע על המודל המוסבר: ה־baseline, או מודל של אחת משיטות הדגימה. כך אפשר להריץ את אותה שיטה על כמה מודלים ולהשוות ביניהם.

`results/summary.json` צריך לכלול לפחות `id`, `kind` ו־`title`, כדי ש־`compare_runs.py` יכלול את הריצה בהשוואה. המדדים הייחודיים לשיטה, למשל faithfulness או cross-level consistency, נכנסים לאותו קובץ.
