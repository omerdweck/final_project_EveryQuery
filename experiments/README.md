# ניסויים: שיטות דגימה ושיטות הסברתיות

כל הרצה של שיטת דגימה או שיטת הסברתיות מקבלת תיקייה משלה, עם הקוד, הקונפיגורציה, סקריפטי SLURM, ה־logs והתוצאות. הנתונים הגדולים (תוויות, checkpoints) נשארים ב־`data/v3.1/` ולא נכנסים לתיקיית הניסוי. כל ניסוי מצביע עליהם מתוך `run.yaml`.

```
experiments/
├── README.md                  (הקובץ הזה)
├── sampling_pipeline/         הצנרת: הדוגם המקורי + נקודת חיבור לשיטת דגימה, בדיקת שלמות, SLURM
├── common/                    כלי הערכה, גרפים וסיכום משותפים
├── comparison/                השוואה בין כל הריצות (נוצרת אוטומטית)
├── sampling/
│   └── 00_baseline/           ה־baseline של v3.1 (אומן ב־slurm/pipeline)
├── explainability/            שיטות ההסברתיות (אותו מבנה)
├── analysis/                  ניתוחים של ריצות קיימות, בלי אימון (למשל 01_rarity_errors: ביצועים לפי נדירות)
└── _archive/                  שיטות שמומשו לפני ההחלטה הסופית (לא פעילות)
```

> **ניסוי דגימה חדש:** `sampling_pipeline/new_experiment.py`, ואז `sampling_pipeline/submit.sh`. ההסבר המלא ב־[sampling_pipeline/README.md](sampling_pipeline/README.md).

## מבנה של תיקיית ניסוי

```
NN_short_name/
├── README.md         מה הניסוי, איך מריצים, ואיפה הכול
├── PLAN.md           התוכנית: מה משתנה, הפרמטרים ואיך נקבעו (אם יש)
├── run.yaml          מזהה, כותרת, גרסת MIMIC, שם תיקיית האימון, תיקיית התוויות, ה־baseline להשוואה
├── sampler.yaml      אילו אסטרטגיות דגימה ועם אילו פרמטרים (ניסויי דגימה)
├── code/             (אופציונלי) קוד ייחודי לניסוי, למשל אסטרטגיה כ־plugin
├── logs/             פלט ה־jobs
└── results/
    ├── summary.md    הדו"ח של הריצה
    ├── summary.json  המספרים המרכזיים (מכאן נבנית ההשוואה)
    ├── figures/      גרפים
    └── ...           קבצי תוצאות (parquet / csv / json)
```

## הכלים המשותפים (`common/`)

| קובץ | תפקיד |
|---|---|
| `vocab_panel_labels.py` | בונה את פאנל ההערכה: 2M קונטקסטים טבעיים מ־held-out, ולכל אחד חלון של 1/7/30/90/365 ימים מזמן החיזוי. נבנה פעם אחת ומשמש את כל הריצות |
| `vocab_panel_score.py` | מריץ מודל על הפאנל ומחשב לכל (קוד, אופק) AUROC, AUPRC, precision ב־top-1%/5% ו־Brier |
| `hist_metrics.py` | חישוב המדדים מהיסטוגרמות (בדיקה מול sklearn ב־`test_hist_metrics.py`) |
| `realized_label_stats.py` | מה המודל ראה בפועל: חיוביים לכל קוד לפי סוג חלון, וחשיפה של מטופלים |
| `prior_correction.py` | תיקון ה־prior לכל קוד אחרי דגימת־יתר (רק לכיול) |
| `plot_training.py` | גרפי למידה: train loss, tuning loss ו־learning rate לאורך הצעדים, לכמה ריצות יחד |
| `summarize_run.py` | בונה את `results/summary.md` ואת `summary.json` של ריצה, כולל השוואה ל־baseline |
| `compare_runs.py` | טבלה וגרפים שמשווים את כל הריצות: `comparison/comparison.md` |
| `runcfg.py` | קורא את `run.yaml` ומאתר את תיקיית האימון האחרונה |

## הוספת ניסוי חדש

ניסוי דגימה: `new_experiment.py NAME --new-method METHOD` יוצר את התיקייה ואת קובץ השיטה מתוך התבנית. אחר כך ממלאים את השיטה ואת `sampler.yaml` ומריצים `submit.sh`. ניסוי הסברתיות: אותו מבנה תיקייה, עם `kind: explainability`.

## הרצת הכלים ידנית

```bash
PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python
$PY experiments/common/summarize_run.py experiments/sampling/<NN_name>
$PY experiments/common/compare_runs.py
$PY -m pytest experiments -q
```
