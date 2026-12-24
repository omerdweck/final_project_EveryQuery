# 02: XGBoost מול EQ על אבחנות נדירות מהפאנל

**השאלה:** ניתוח 01 מצא שבאבחנות נדירות ה־AUROC של EQ גבוה, אבל ראש הרשימה חלש: ה־AUPRC רחוק ממה שה־AUROC מבטיח. האם גם XGBoost נופל בזה, או שהוא מבודד טוב יותר את החולים האמיתיים? ההשוואה ל־XGBoost ב־Table 7 לא עונה על זה, כי שם אין אבחנות, והמשימות שם "נדירות" רק יחסית (0.6%–2.4%).

## התכנון

| שלב | מה | קובץ |
|---|---|---|
| קודים | 40 אבחנות שנבחרו באקראי (seed 0) מתוך פאנל ה־**tuning**: ‏20 עם פחות מ־1% מהמטופלים, ‏15 עם 1–5%, ו־5 עם ≥5% לביקורת. האופק הוא 30 יום | `code/select_codes.py` → `results/codes.parquet` |
| EQ | ‏Arm 0 על פאנל ה־held-out, רק שורות של 30 יום (400K). לכל שורה נשמרים ה־logit וה־label של כל אחת מ־40 האבחנות | `vocab_panel_score.py --dump-*`,‏ `slurm/eq_dump.sbatch` |
| שורות | ‏train: פאנל train חדש באותו דוגם (750K קונטקסטים, מתוכם 150K של 30 יום). ‏tuning: ‏50K שורות מפאנל ה־tuning. ‏held-out: ‏150K מהשורות של EQ. ה־labels נקראים מאותם קבצי `.labels.npy` שמהם EQ מקבל אותם | `code/build_rows.py` |
| פיצ'רים | אותו bag-of-codes כמו ב־Table 7 (24 שעות, 7 ימים, כל ההיסטוריה, וגיל). בשתי גרסאות: כל ההיסטוריה, ו־256 האירועים האחרונים (הקלט של EQ) | `baselines/xgboost/build_features.py` |
| מודלים | ‏XGBoost אחד לכל אבחנה, עם אותם היפר־פרמטרים כמו ב־Table 7, ו־early stopping על ה־tuning | `code/xgb_panel.py` |
| השוואה | על אותן שורות בדיוק: AUROC,‏ AUPRC,‏ recall@5% ופער בראש הרשימה, log(AUPRC / binormal AUPRC). ה־CI מ־bootstrap מזווג על מטופלים, עם אותן דגימות לכל הקודים ולשני המודלים | `code/compare.py` |

```bash
J=$(sbatch --parsable --chdir=experiments/analysis/02_xgb_rare_dx/logs experiments/analysis/02_xgb_rare_dx/slurm/eq_dump.sbatch)
sbatch --dependency=afterok:$J --chdir=experiments/analysis/02_xgb_rare_dx/logs experiments/analysis/02_xgb_rare_dx/slurm/xgb.sbatch
```

התוצרים: `results/eq_vs_xgb.md` (כל ההיסטוריה) ו־`results/eq_vs_xgb_last256.md`, כל אחד עם `.per_code.csv` ו־`.by_bin.csv`. ‏קבצי השורות והפיצ'רים, שהם ברמת מטופל, נשמרים ב־`data/v3.1/xgb_rare_dx/` ולא ב־git.

## הסתייגויות

- אופק אחד בלבד (30 יום) ו־40 קודים. זה מדגם, לא כל הפאנל.
- ‏XGBoost מאומן על 150K שורות. ‏EQ מאומן על 5M קונטקסטים לכל הקודים יחד.
- כל הקודים בפאנל הם מעל כ־1,000 מטופלים. "נדיר" כאן אומר 0.46%–1% מהמטופלים.
