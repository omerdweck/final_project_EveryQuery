# 01 · שיטת דגימה 1: עיגון לאירועים נדירים (rare-event anchoring)

אסטרטגיית `anchoring` (Method A עם חלונות רגילים). 30% מהקונטקסטים מעוגנים למופע של אחד מ־1,000 קודי יעד שנבחרו באקראי, ושאר הרצועה היא קבוצת ביקורת. ההסבר המלא, הפרמטרים ואיך נקבעו נמצאים ב־[PLAN.md](PLAN.md). הפרמטרים עצמם ב־[sampler.yaml](sampler.yaml). הקוד נמצא בצנרת המשותפת: [../../sampling_pipeline/strategies/](../../sampling_pipeline/strategies/).

## מצב

- תוויות האימון כבר נוצרו: `data/v3.1/multitask_tasks_m1_anchor/train`, 5M קונטקסטים, מהם 1,499,855 מעוגנים. הן עברו בדיקת שלמות (shard 35 תוקן). התקציר ב־[results/anchoring_summary.json](results/anchoring_summary.json).
- עוד לא אומן מודל.

## הרצה (כשנחליט)

```bash
S=/home/omerdw/final_project/experiments/sampling_pipeline
bash $S/submit.sh /home/omerdw/final_project/experiments/sampling/01_rare_event_anchoring train   # התוויות קיימות: אימון -> הערכה
```
