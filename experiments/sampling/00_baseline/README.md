# 00 · Baseline (MIMIC-IV v3.1)

EQ-multitask עם הדוגם המקורי (patient-uniform) וההיפר־פרמטרים של Table 3 במאמר. כל ניסויי הדגימה מושווים לריצה הזו.

- **הקוד:** הצנרת המשותפת [slurm/pipeline](../../../slurm/pipeline): `01_etl` → `02_process` → `03_labels` → `04_train` → `05_eval`, עם `MIMIC_VERSION=3.1`. אין קוד ייעודי לתיקייה הזו.
- **תיקיית האימון:** `data/v3.1/results/baseline_paper/2026-11-17/12-56-32`
- **התוויות:** `data/v3.1/multitask_tasks` (5M קונטקסטים, seed 1)
- **תוצאות:** [results/summary.md](results/summary.md)

הפאנל על כל אוצר המילים והאבחון של התפלגות התוויות בפועל נוצרים כאן אוטומטית, בפעם הראשונה ש־job של ניסוי אחר צריך אותם (ראו `01_rare_event_anchoring/slurm`).
