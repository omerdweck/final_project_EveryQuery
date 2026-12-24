# 01 · האם ה־baseline חלש יותר על קודים נדירים, ואיפה כדאי לשנות את הדגימה

> **הערה:** ריצות 01–09 הן ריצות בדיקה מלפני התוכנית המקורית (2–8.12.2026), ואינן חלק מהגריד של 27 הקונפיגורציות.

ניתוח של Arm 0 (`sampling/00_baseline`) לפי נדירות הקוד. המטרה: להבין איפה המודל טועה, ובאילו אזורים שינוי של שיטת הדגימה עשוי לעזור.
אין כאן אימון חדש. הכול נבנה מהתוצאות הקיימות של הריצות, ויש ג'וב GPU אחד שמחשב מחדש את הציונים על הפאנל עם פיצול נוסף.

**הדו"ח:** [results/report.md](results/report.md)

## איך מריצים

```bash
PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
cd experiments/analysis/01_rarity_errors/code
$PY build_task_table.py                        # שלב 1: טבלת משימות לשני הפאנלים
$PY analyze_rarity.py --split tuning           # שלבים 2-3: חקירה (tuning)
$PY data_sensitivity.py --split tuning         # שלב 4: רעב לדאטה (07-09) ושיטה A (target מול control)
$PY strata_analysis.py --split tuning          # שלב 5: אחרי ג'וב ה־GPU
$PY figures.py --split tuning
# אישור, פעם אחת: אותם סקריפטים עם --split held_out
sbatch --chdir=$PWD/../logs ../slurm/rescore_strata.sbatch   # שלב 5, GPU, כ־30 דקות
$PY -m pytest ../tests -q
```

## הקבצים

| קובץ | מה הוא עושה |
|---|---|
| `code/rarity_common.py` | טקסונומיה (קטגוריה, משפחה, פרק ICD), bins של שכיחות, מדדים מנורמלים, SE של Hanley–McNeil, ‏AUPRC שנגזר מה־AUROC במודל binormal, ורגרסיה עם SE שמקובץ לפי קוד |
| `code/build_task_table.py` | שורה לכל (קוד, אופק): מדדים, שלושה צירי נדירות, רעש (seeds ופיצול tuning/held-out) |
| `code/analyze_rarity.py` | כיסוי, טבלאות לפי bin, קטגוריה, אופק ופרק ICD, רגרסיות (כולל בתוך משפחה), ומפת אזורים חלשים |
| `code/data_sensitivity.py` | שיפוע לכל משימה מול כמות המטופלים (07–09), ו־ΔAUROC של קודים מעוגנים מול קודים שלא עוגנו (02–04, 06) |
| `code/strata_analysis.py` | הופעה חוזרת מול הופעה חדשה בקונטקסט, ושיפוע/קבוע כיול לכל משימה |
| `code/figures.py` | שלושה גרפים ב־`results/figures/` |
| `slurm/rescore_strata.sbatch` | ‏`vocab_panel_score.py --strata in_context --save-hist` על שני הפאנלים. לפני הריצה המלאה יש בדיקה על 20 batches |

ההיסטוגרמות הגולמיות (כ־100MB לכל פאנל) נשמרות ב־`data/v3.1/analysis_rarity_hist/` ולא נכנסות ל־git.

## החלטות

- **מכנה השכיחות:** 228,945. זה מספר מטופלי ה־train שנשארו אחרי העיבוד (`code/n_subjects` של `MEDS_BIRTH`), אותו מכנה כמו ב־`METHOD_A_GRID_PLAN.md`.
- **חקירה על tuning ואישור על held-out**, כי התוצאות ישפיעו על עיצוב הדגימה.
- **משימה בהערכה:** לפחות 10 חיוביים ו־10 שליליים, כמו בכל שאר הניתוחים. טבלת הכיסוי מראה מה נשאר בחוץ.
