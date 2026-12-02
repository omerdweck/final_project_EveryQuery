# ארכיון

שיטות דגימה שמומשו לפני שנבחרו השיטות הסופיות. הן הוצאו מהצנרת הפעילה ונשמרו כאן כמו שהן.

- `01_rare_event_anchoring/`: ניסוי העיגון לאירועים נדירים (התוכנית, הקונפיגורציה, יומן הריצה). התוויות שלו נשארו ב־`data/v3.1/multitask_tasks_m1_anchor/` ועברו בדיקת שלמות.
- `strategies/`: מימושים של `anchoring`, `patient_fraction`, `subject_weighting` ו־`boundary_tempering`.
- `tests/`: הבדיקות של העיגון.

**החזרה של שיטה לשימוש:** מעתיקים את הקובץ שלה ל־`sampling_pipeline/strategies/`. קבצי `anchoring.py` ו־`_anchoring_impl.py` הולכים יחד.
