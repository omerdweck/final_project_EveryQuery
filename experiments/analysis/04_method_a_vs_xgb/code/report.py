"""Markdown tables of compare_all.py's CSVs -> results/report.md"""
from pathlib import Path
import polars as pl
R = Path(__file__).resolve().parents[1] / "results"
P = ["auroc", "auprc", "ppv5", "recall5", "lift5", "npv5"]
HEAD = "| מודל | AUROC | AUPRC | Precision@5% = PPV | Recall@5% | Lift@5% | NPV@5% |\n|---|---|---|---|---|---|---|"
f = lambda k, v: f"{v:.2f}" if k == "lift5" else (f"{v:.4f}" if k == "npv5" else f"{v:.3f}")
def table(df, name="model"):
    return [HEAD] + ["| " + " | ".join([r[name], *(f(k, r[k]) for k in P)]) + " |" for r in df.iter_rows(named=True)]
t = pl.read_csv(R / "table7_summary.csv", infer_schema_length=None).filter(pl.col("group") == "all")
p = pl.read_csv(R / "panel_summary.csv")
d = pl.read_csv(R / "dx40_summary.csv")
L = ["# שיטה A (גריד) מול Reference מול XGBoost", "",
     "‏Precision@5% ו־PPV הם אותו מספר, כי הסף הוא 5% הציונים הגבוהים. ‏REF_5M הוא `00_baseline`, ו־`_s2` הוא seed שני. לכל קונפיגורציה בגריד יש seed אחד.", "",
     "## Table 7: ‏38 משימות ICU, אותן שורות לכל המודלים", *table(t.pivot(on="metric", index="model", values="value")), "",
     "## הפאנל, קודים עם פחות מ־1% מהמטופלים (אין XGBoost)", *table(p.filter(pl.col("bin") == "<1%").pivot(on="metric", index="model", values="value")), "",
     "## הפאנל, כל 67,526 המשימות (אין XGBoost)", *table(p.filter(pl.col("bin") == "all").pivot(on="metric", index="model", values="value")), ""]
for b in ["<1%", "1-5%", ">=5%", "all"]:
    L += [f"## ‏40 אבחנות, 30 יום, שכיחות {b}", "‏XGBoost על 150K שורות, ו־EQ על 400K שורות שמכילות אותן. `REF_5M (150K)` הוא EQ על אותן שורות כמו XGBoost.",
          *table(d.filter(pl.col("rarity_bin") == b)), ""]
L += ["## קבצים", "‏`table7_summary.csv` כולל רווחי סמך (bootstrap מזווג על מטופלים), פיצול לפי שכיחות, ו־PPV/NPV בסף של 80% רגישות. ‏`table7_per_task.csv` ו־`dx40_per_code.csv` הם לפי משימה."]
(R / "report.md").write_text("\n".join(L) + "\n")
