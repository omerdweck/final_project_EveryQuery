# ריצת מבחן: חלון של 1024 אירועים מול 256

השאלה: האם EveryQuery משתפר כשהוא רואה 1024 אירועים אחרונים במקום 256.

| | חלון 256 | חלון 1024 |
|---|---|---|
| ריצה | `CTX256_N1M` | `CTX1024_N1M` |
| מה שונה | | רק `max_seq_len` |

זהים: אותם קובצי תוויות (מיליון דוגמאות, הדוגם המקורי), 6 שכבות, seed, ‏batch 96, ‏2 epochs.

```bash
sbatch experiments/sampling/context/ctx_gpu.sbatch 256
sbatch experiments/sampling/context/ctx_gpu.sbatch 1024
```

הג'וב של 1024 מתחיל ב-probe קצר. אם האימון צפוי לקחת יותר מ-2.9 שעות, שני החלונות מאומנים epoch אחד
(`CTX1024_N1M_ep1`, `CTX256_N1M_ep1`). ההשוואה: `experiments/analysis/07_context_window`.
