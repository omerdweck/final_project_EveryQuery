# QuEHRy: שיפור מודל בסיס לרשומות רפואיות בחיזוי אירועים נדירים, והסבר ההחלטות שלו

פרויקט גמר · עומר דוויק ועידו אלויה · מנחים: פרופ׳ נעה דגן, ד״ר ליאת אנטוורג פרידמן

הפרויקט בנוי על [EveryQuery](https://github.com/payalchandak/EveryQuery), מודל שמקבל את היסטוריית המטופל ושאילתה על חלון זמן עתידי, ומחזיר הסתברות לכל קוד רפואי. שינויי הקוד שלנו במודל עצמו נמצאים ב־[fork, ענף omer-dev](https://github.com/omerdweck/EveryQuery/tree/omer-dev).

- [סקירת הספרות ותוכנית המחקר](reports/QuEHRy_Literature_Review_Research_Plan.docx)
- [מצגת הסטטוס](reports/) (הקובץ `QuEHRy_מצגת_סטטוס_פרויקט_v4.pptx`)

## שלבי העבודה, לפי סדר כרונולוגי

| תאריכים | שלב | תוצאה מרכזית | איפה |
|---|---|---|---|
| 11.11–3.12.2026 | **1. שחזור המודל מהמאמר** על MIMIC-IV ‏v2.2 ו־v3.1 | AUROC ממוצע 0.842 ב־38 משימות (במאמר 0.849) | [reports/](reports/), [eval/](eval/), [00_baseline](experiments/sampling/00_baseline/) |
| 2.12 | **2. השוואה ל־XGBoost** | ‏0.897 עם כל ההיסטוריה, ‏0.864 עם 256 אירועים | [baselines/xgboost](experiments/baselines/xgboost/) |
| 2–8.12 | **3. ריצות בדיקה, לפני התוכנית המקורית** | אף הגדרה של עיגון לא שיפרה את המודל | ריצות 01–09 ב־[sampling/](experiments/sampling/), [_archive](experiments/_archive/) |
| 14–19.12 | **4. שיטת דגימה 1: עיגון אירועים נדירים**, גריד של 27 הגדרות | אף הגדרה לא שיפרה באופן עקבי. יותר נתונים עזרו: 0.806 (1M) ← 0.849 (10M) | [sampling/grid](experiments/sampling/grid/), [sampling_pipeline](experiments/sampling_pipeline/) |
| 19–23.12 | **5. שיטת הסבר 1: Grouped TimeSHAP** | ההסבר עדיף על סדר אקראי ב־99% מהמקרים | [01_grouped_timeshap](experiments/explainability/01_grouped_timeshap/), [תוצאות](experiments/explainability/01_grouped_timeshap/results/summary.md) |
| 20–22.12 | **6. ביצועים לפי נדירות**, כולל XGBoost על 40 אבחנות | בקודים נדירים ה־AUROC גבוה אבל ה־AUPRC נמוך | [01_rarity_errors](experiments/analysis/01_rarity_errors/results/report.md), [02_xgb_rare_dx](experiments/analysis/02_xgb_rare_dx/) |
| 24.12 | **7. הגריד מול XGBoost, ולמה העיגון פגע** | לא בעיקר overfitting; העיגון התרכז במעט מטופלים | [04_method_a_vs_xgb](experiments/analysis/04_method_a_vs_xgb/results/report.md), [06_why_anchoring_hurts](experiments/analysis/06_why_anchoring_hurts/results/report.md) |
| 24.12 | **8. ניסויי המרתון** (ניסויים קטנים) | משקל ×3 לקודים נדירים בלוס: AUPRC ‏+7%. חלון של 1024 אירועים: AUROC ‏0.809 ← 0.833 | [pos_weight](experiments/sampling/pos_weight/), [07_context_window](experiments/analysis/07_context_window/results/report.md) |

תאריכי העבודה מופיעים בכותרות ה־commits. חלק מהשלבים הועלו יחד ב־24.12.2026, ולכן תאריך ה־commit עצמו מאוחר מהם.

## מבנה הריפו

| תיקייה | תוכן |
|---|---|
| `slurm/` | הקמת הסביבות וצנרת הנתונים: ETL, תוויות, אימון והערכה |
| `eval/` | 38 משימות ההערכה מהמאמר (Table 7) |
| `experiments/` | הניסויים, התוצאות והניתוחים ([הסבר על המבנה](experiments/README.md)) |
| `reports/` | דוחות, סקירת הספרות והמצגת |

## נתונים

הריפו אינו כולל נתוני MIMIC-IV, תוויות, תחזיות ברמת המטופל או משקלי מודלים. הגישה ל־MIMIC-IV היא דרך [PhysioNet](https://physionet.org/content/mimiciv/), בכפוף להסכם השימוש שלו.
