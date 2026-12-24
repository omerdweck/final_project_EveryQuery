# צנרת הדגימה: הקוד המקורי, עם נקודת חיבור לשיטת דגימה

**המצב היום:** הצנרת מריצה את הדוגם המקורי של EveryQuery (`EQ_generate_multitask_sequences` מהריפו), ללא שינוי. בדיקה מוודאת שהפלט זהה לו בייט לבייט. שיטת הדגימה הראשונה, עיגון לאירועים נדירים, ממומשת ב־[strategies/anchoring.py](strategies/anchoring.py); הגריד המלא נוצר ב־[grid.py](grid.py).

**הרעיון:** כשתחליט על שיטה, כותבים אותה בקובץ אחד, לפי התבנית [strategies/_template.py](strategies/_template.py), ומפעילים אותה מתוך `sampler.yaml` של הניסוי. כל השאר נשאר בדיוק כמו ב־baseline: התיוג (Stage 3M/4M של הריפו), המודל, ההיפר־פרמטרים ([04_train.sbatch](../../slurm/pipeline/04_train.sbatch)) וההערכה. כך כל הבדל בתוצאות מיוחס לשיטת הדגימה בלבד.

## איך זה עובד

`generate_labels.py` מריץ את שלבי הדוגם המקורי ועוצר בשתי נקודות שבהן שיטה יכולה להתערב:

```
config ─► [configure(cfg)] ─► Stage 0  זמני חיזוי כשירים
                              Stage 1M חלונות + קודים מתנים
                              Stage 2  (מטופל, זמן חיזוי) לכל קונטקסט
                            ─► [select(state)]  ◄── כאן משנים אילו קונטקסטים נכנסים
                              Stage 3M/4M  תיוג כל הקודים (קוד הריפו)
                            ─► בדיקת שלמות ─► התפלגות בפועל ─► אימון ─► הערכה
```

- **`configure(cfg)`:** שינוי ההגדרות של הדוגם המקורי לפני הדגימה. למשל התפלגות אורכי החלונות, שיעור החלונות שמוגדרים באירוע, או משקל קודי הגבולות.
- **`select(state)`:** שינוי או החלפה של רשימת הקונטקסטים (`subject_id, shard, prediction_time_index`). לרשות השיטה: כל המטופלים הכשירים, החלונות שנדגמו, קבצי האירועים ומחולל אקראי משוחזר. החוזה היחיד: אותו מספר שורות ואותן עמודות.

כל השדות והדוגמאות מתועדים בתבנית.

## שימוש

```bash
cd /home/omerdw/final_project/experiments
PY=/home/omerdw/final_project/EveryQuery/.venv/bin/python

# ניסוי חדש עם קובץ שיטה מוכן למילוי:
$PY sampling_pipeline/new_experiment.py my_experiment --new-method my_rule
#  -> sampling/01_my_experiment/{run.yaml, sampler.yaml, code/my_rule.py, README.md, logs/, results/}

# ממלאים את code/my_rule.py ואת הפרמטרים ב־sampler.yaml, ואז:
bash sampling_pipeline/submit.sh sampling/01_my_experiment labels-only   # תוויות + בדיקות (CPU)
bash sampling_pipeline/submit.sh sampling/01_my_experiment train         # אימון -> הערכה
```

שיטה שתשמש כמה ניסויים אפשר לשים ב־`strategies/`, ואז היא נטענת אוטומטית.

## הקבצים

| קובץ | תפקיד |
|---|---|
| `generate_labels.py` | הדוגם המקורי עם נקודות החיבור |
| `strategies/__init__.py` | הממשק (`Strategy`, `SamplerState`, `register`, `draw_contexts`) |
| `strategies/reference.py` | הדוגם המקורי, ללא שינוי |
| `strategies/_template.py` | התבנית לשיטה חדשה |
| `validate_labels.py` | בדיקת שלמות ותיקון של התוויות. רצה אוטומטית, כי בריצה קודמת shard אחד נכתב פגום |
| `new_experiment.py` | יוצר תיקיית ניסוי |
| `submit.sh`, `slurm/` | שרשרת ה־jobs: תוויות → אימון → הערכה |
| `tests/` | 5 בדיקות, ביניהן זהות בייט לבייט לדוגם המקורי, שני ה־hooks, החוזה, ויצירת ניסוי |

שיטות שמומשו קודם (עיגון לאירועים נדירים ועוד) נמצאות ב־[../_archive](../_archive/README.md), אם תרצה לחזור אליהן.
