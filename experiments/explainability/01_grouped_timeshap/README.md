# שיטה 1: Grouped TimeSHAP על EveryQuery

הסבר של כל תחזית לפי קבוצות קליניות של אירועים בהיסטוריה: כמה כל קבוצה דחפה את הלוגיט של קוד מסוים למעלה או למטה. מבוסס על סעיפים 3.5, 6, 7.4 (H2) ו־7.5 בתוכנית המחקר. המודל המוסבר בפיילוט: `REF_N10M`.

## ההתאמות למודל שלנו

| נושא | במאמר | אצלנו |
|---|---|---|
| הסתרת קבוצה | מיסוך ששומר על אורך | הטוקנים מוצאים והרצף נדחס. המודל רץ עם `use_rope_time`, כך שהמיקום הוא שעה קלינית, וזמן כל אירוע נשמר. PAD באמצע לא אפשרי (המודל דורש ריפוד מימין) |
| זמן השאילתה | — | נקבע לשעה של האירוע האחרון בהיסטוריה המלאה, גם כשהוא מוסתר (`masked_forward.py`) |
| כל הקודים בבת אחת | נטען במאמר | מדויק: Shapley מחושב לווקטור ה־hidden של W0 (384), ולכל קוד `φ_c = φ_h · W_c` |
| שחקנים: אירועים | ביקורים | באשפוז הנוכחי: כל שעה היא שחקן. אשפוז קודם: שחקן אחד. דמוגרפיה: שחקן נפרד |
| שחקנים: פיצ'רים | אב באונטולוגיה | `fine`: בדיקה, תרופה, קטגוריית ICD-3, פרוצדורה. `coarse`: סוג הדאטה (LAB, MEDICATION ...) |
| שאילתה | — | חלון אחד, 30 יום מזמן החיזוי (K=1) |

## הקבצים

| קובץ | תפקיד |
|---|---|
| `code/masked_forward.py` | forward עם הסתרה (`masked_hidden`), והטבלה ל־readout |
| `code/kernel_shap.py` | KernelSHAP על ערך וקטורי, ספירה מדויקת כשאפשר, pruning טמפורלי |
| `code/players.py` | בניית השחקנים ברמות event, feature ו־cell |
| `code/build_cohort.py` | בחירת 20 הקודים (מ־tuning) וההקשרים (מ־held-out) |
| `code/explain.py` | ההרצה הראשית: pruning, ואחר כך event, feature ו־cell |
| `code/validate.py` | יציבות, deletion curves, ו־randomization של משקלים |
| `code/summarize.py` | סיכום על פני הקוהורט: `results/summary.md`/`.json`, `results/summary/*.csv`, `results/figures/*.png` |
| `slurm/pilot.sbatch`, `slurm/pilot_report.sh` | הפיילוט: גריד הגדרות על 20 הקשרים × 3 seeds, ודוח יציבות |
| `slurm/explain.sbatch` | הריצה המלאה על כל הקוהורט (array של 1,000 הקשרים למשימה) |
| `code/table7_cohort.py` | השוואה ל־XGBoost, שלב 1 (env של xgb): 100 שורות Table 7 לכל משימה, ו־TreeSHAP של מודל ה־last-256 מקופל לאותן קבוצות |
| `code/explain_table7.py`, `slurm/explain_table7.sbatch` | שלב 2 (GPU): TimeSHAP ברמת feature על אותן שורות, להסתברות של שאילתת Table 7 עצמה |
| `code/compare_table7.py` | שלב 3: הסכמה בין ההסברים, מול קו הבסיס של seed שני → `results/table7/summary.md` |
| `slurm/validate.sbatch` | deletion (500 הקשרים) ו־randomization (100 הקשרים) על ריצה גמורה |
| `tests/test_timeshap.py` | 13 בדיקות: שקילות ל־forward של המודל, Shapley מדויק, efficiency, שקילות ההטלה, שחקנים |

## הקוהורט (`results/cohort.parquet`)

- 20 קודים: 10 נדירים (שכיחות מטופלים מתחת ל־1%) ו־10 נפוצים. בכל קבוצה 5 weak (רבעון AUROC תחתון) ו־5 strong (רבעון עליון), לפי פאנל ה־tuning של REF_N10M באופק 30 יום, עם עד 2 קודים לכל סוג דאטה (`results/target_codes.parquet`).
- 3,926 הקשרים מ־held-out: לכל קוד עד 100 חיוביים ו־100 שליליים, הקשר אחד למטופל.

## איך מריצים

```bash
PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
cd /home/omerdw/final_project
$PY -m pytest experiments/explainability/01_grouped_timeshap/tests -q
# 1. פיילוט: 32 הגדרות × 3 seeds על 20 הקשרים
sbatch --array=0-2 --chdir=experiments/explainability/01_grouped_timeshap/logs experiments/explainability/01_grouped_timeshap/slurm/pilot.sbatch
# 2. דוח יציבות -> results/pilot_stability.csv, ובוחרים את ההגדרה הזולה שעומדת ב־Spearman ≥ 0.9 ו־top-5 ≥ 0.8
bash experiments/explainability/01_grouped_timeshap/slurm/pilot_report.sh
# 3. ריצה מלאה עם ההגדרה שנבחרה (32,768 צירופים), ואותה ריצה על המודל של seed 2
sbatch --array=0-3 --chdir=experiments/explainability/01_grouped_timeshap/logs experiments/explainability/01_grouped_timeshap/slurm/explain.sbatch 32768 0.01 fine
sbatch --array=0-3 --chdir=experiments/explainability/01_grouped_timeshap/logs experiments/explainability/01_grouped_timeshap/slurm/explain.sbatch 32768 0.01 fine /home/omerdw/final_project/data/v3.1/results/grid_REF_N10M_s2/2026-12-16/20-10-57 main_s2
# 4. ולידציה -> results/validation/
sbatch --chdir=experiments/explainability/01_grouped_timeshap/logs experiments/explainability/01_grouped_timeshap/slurm/validate.sbatch main
# 5. סיכום (כולל ההסכמה עם main_s2)
cd experiments/explainability/01_grouped_timeshap/code && $PY summarize.py
```

## סטטוס

- ✅ קוד, בדיקות, וקוהורט.
- ✅ פיילוט (2026-12-20): רמות event ו־cell יציבות כבר ב־2,048 צירופים; הרמה המפורטת (כ־80–120 קבוצות) מגיעה ל־Spearman 0.89 ב־16,384, ולכן הריצה המלאה ב־32,768. ה־pruning (η) אף פעם לא איחד היסטוריה.
- ✅ ריצה מלאה על REF_N10M ועל REF_N10M_s2: 3,926 הקשרים, כ־15 שעות GPU לכל מודל.
- ✅ ולידציה (H2): deletion עדיף על אקראי ב־99% מ־500 הקשרים; randomization מוריד את ה־Spearman מ־0.99 ל־‎−0.05; ההסכמה בין שני seeds של המודל היא כ־0.57 בלבד (קו הבסיס ל־H3).
- ✅ סיכום: [results/summary.md](results/summary.md).
- ✅ השוואה ל־TreeSHAP של XGBoost: 3,733 שורות Table 7 (38 משימות), ראו `results/table7/summary.md`. ברמת השורה Spearman 0.14 (שני seeds של EQ: 0.63); ברמת המשימה 0.67 (שני seeds: 0.88).
- ⏳ deletion ו־randomization רצו רק על רמת הזמן (event). צריך להרחיב את `code/validate.py` לרמת הסוג (feature).
