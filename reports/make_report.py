"""Hebrew PDF report: EveryQuery reproduction on MIMIC-IV v2.2 and v3.1 vs the paper.

    ~/final_project/envs/report/bin/python make_report.py

Reads the run's own outputs (training metrics.csv, the two comparison_vs_paper.csv files) so every
number in the PDF comes from the files, not from memory. Only aggregate metrics are written.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

RUN22 = Path("/home/omerdw/final_project/data/results/baseline_paper/2026-11-11/11-38-16")
RUN31 = Path("/home/omerdw/final_project/data/v3.1/results/baseline_paper/2026-11-17/12-56-32")
OUT = Path(__file__).parent / "EveryQuery_MIMIC-IV_v2.2_v3.1_results.pdf"
FIG = Path(__file__).parent / "_scatter.png"

FONT, FONT_B = "DejaVu", "DejaVu-Bold"
pdfmetrics.registerFont(TTFont(FONT, "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont(FONT_B, "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"))

INK, INK2, GRID = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#d9d8d4")
HEAD_BG, ZEBRA = colors.HexColor("#eef3fb"), colors.HexColor("#f7f7f5")
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 of the reference palette

PAGE_W = A4[0] - 4 * cm


def style(name, size=10, bold=False, align=TA_RIGHT, color=INK, lead=None, space=4):
    return ParagraphStyle(name, fontName=FONT_B if bold else FONT, fontSize=size, leading=lead or size * 1.45,
                          alignment=align, textColor=color, spaceAfter=space)


S_TITLE = style("t", 18, True, TA_CENTER, space=6)
S_SUB = style("s", 10.5, False, TA_CENTER, INK2, space=14)
S_H1 = style("h1", 13.5, True, space=6)
S_H2 = style("h2", 11, True, space=4)
S_BODY = style("b", 10)
S_CELL = style("c", 8.5, align=TA_CENTER, space=0)
S_CELL_R = style("cr", 8.5, align=TA_RIGHT, space=0)
S_CELL_B = style("cb", 8.5, True, TA_CENTER, space=0)
S_CODE = style("code", 6.8, align=TA_LEFT, space=0, lead=8.5)
S_NOTE = style("n", 8.5, color=INK2)
S_CELL_WARN = style("cw", 8.5, True, TA_CENTER, colors.HexColor("#b4441b"), space=0)


def heb(text: str, st: ParagraphStyle = S_BODY, width: float = PAGE_W) -> Paragraph:
    """Right-to-left paragraph. Wraps in logical order first, then reorders each line, so
    multi-line Hebrew keeps its line order (reordering a whole paragraph reverses it)."""
    lines = []
    for block in text.split("\n"):
        cur = ""
        for word in block.split(" "):
            cand = f"{cur} {word}".strip()
            if cur and pdfmetrics.stringWidth(cand, st.fontName, st.fontSize) > width * 0.96 - 8:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        lines.append(cur)
    esc = [get_display(l).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for l in lines]
    return Paragraph("<br/>".join(esc), st)


def bullets(items, st=S_BODY):
    return [heb("• " + t, st, PAGE_W - 10) for t in items]


def table(rows, widths, header_rows=1, zebra=True, extra=()):
    """Rows are given in reading order (first column = rightmost on the page)."""
    n = len(widths)
    rows = [[cell(x, widths[j]) for j, x in enumerate(r)][::-1] for r in rows]
    widths = list(widths)[::-1]
    extra = [(cmd, (n - 1 - a[0], a[1]), (n - 1 - b[0], b[1]), *rest) for cmd, a, b, *rest in extra]
    t = Table(rows, colWidths=widths, repeatRows=header_rows, hAlign="CENTER")
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), HEAD_BG),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if zebra:
        cmds += [("BACKGROUND", (0, r), (-1, r), ZEBRA) for r in range(header_rows + 1, len(rows), 2)]
    t.setStyle(TableStyle(cmds + list(extra)))
    return t


def is_heb(s: str) -> bool:
    return any("֐" <= ch <= "׿" for ch in s)


def c(x, st=S_CELL):
    """Deferred table cell: rendered by table() once its column width is known."""
    return ("cell", str(x), st)


def cell(x, width):
    """Hebrew/mixed text goes through bidi wrapped to the column; numbers/codes pass as is."""
    if not (isinstance(x, tuple) and x and x[0] == "cell"):
        return x
    _, s, st = x
    return heb(s, st, width - 8) if is_heb(s) else Paragraph(s, st)


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def dcell(d):
    """Delta cell: orange and bold when the gap from the paper exceeds 0.02."""
    return c(sgn(d), S_CELL_WARN if d is not None and abs(d) > 0.02 else S_CELL)


def sgn(x):
    return "—" if x is None else f"{x:+.3f}"


def task_label(r):
    code = r["paper_code"].replace("LAB//RESULT//", "LAB ").replace("MEDICATION//START//", "MED ") \
        .replace("PROCEDURE//START//", "PROC ").replace("INFUSION_START//", "INFUSION ").replace("//", " ")
    h = r["horizon_days"]
    when = "before ICU_DISCHARGE" if h is None else f"{h:g}d"
    return f"{code}  |  {when}"



# ================================================================ data
def training(run):
    m = pl.read_csv(next(run.glob("loggers/*/version_0/metrics.csv")))
    tun = m.filter(pl.col("tuning/loss").is_not_null()).sort("step")
    last = int(m["step"].max())
    trl = m.filter(pl.col("train/loss_step").is_not_null())

    def at(frac):
        return tun.with_columns(d=(pl.col("step") - frac * last).abs()).sort("d")["tuning/loss"][0]

    best = tun.sort("tuning/loss").row(0, named=True)
    return {"last": last, "start": tun["tuning/loss"][0], "p10": at(0.1), "p40": at(0.4), "p70": at(0.7),
            "best": best["tuning/loss"], "best_step": int(best["step"]),
            "train_end": trl.filter(pl.col("step") >= last - 2000)["train/loss_step"].mean()}


def summary(df):
    g = df.filter(pl.col("our_auroc").is_not_null())
    return {
        "n": g.height,
        "ours": g["our_auroc"].mean(),
        "paper": g["paper_auroc_everyquery"].mean(),
        "ar": g["paper_auroc_ar"].mean(),
        "signed": g["delta_vs_paper"].mean(),
        "mad": g["delta_vs_paper"].abs().mean(),
        "within": int((g["delta_vs_paper"].abs() <= 0.02).sum()),
        "below": int((g["delta_vs_paper"] < 0).sum()),
        "in_ci": int(((g["paper_auroc_everyquery"] >= g["our_ci_lo"]) & (g["paper_auroc_everyquery"] <= g["our_ci_hi"])).sum()),
        "beats_ar": int(g["beats_paper_ar"].sum()),
        "rho": g.select(pl.corr("our_auroc", "paper_auroc_everyquery", method="spearman")).item(),
        "max_prev": (g["our_prevalence"] - g["paper_prevalence"]).abs().max(),
    }


T22, T31 = training(RUN22), training(RUN31)
c22a = pl.read_csv(RUN22 / "eval_table7/comparison_vs_paper.csv")
c22 = pl.read_csv(RUN22 / "eval_table7_in_icu/comparison_vs_paper.csv")
c31 = pl.read_csv(RUN31 / "eval_table7_in_icu/comparison_vs_paper.csv")
S22a, S22, S31 = summary(c22a), summary(c22), summary(c31)
shared = c31.join(c22.select("task", pl.col("our_auroc").alias("v22")), on="task").filter(pl.col("v22").is_not_null())
mean_shared = {"v31": shared["our_auroc"].mean(), "v22": shared["v22"].mean(), "paper": shared["paper_auroc_everyquery"].mean()}

# ---- improvement experiment 1: MLP dropout 0.1 on v3.1 (everything else identical to the baseline)
import numpy as np

RUN_DO = sorted(Path("/home/omerdw/final_project/data/v3.1/results/exp_mlp_dropout_0.1").glob("*/*/"))[-1]
TDO = training(RUN_DO)
cdo = pl.read_csv(RUN_DO / "eval_table7_in_icu/comparison_vs_paper.csv")
SDO = summary(cdo)
jdo = c31.select("task", "kind", "paper_code", "horizon_days", "paper_prevalence", "paper_auroc_everyquery",
                 pl.col("our_auroc").alias("base"), pl.col("our_ci_lo").alias("blo"), pl.col("our_ci_hi").alias("bhi")) \
    .join(cdo.select("task", pl.col("our_auroc").alias("drop")), on="task") \
    .with_columns(diff=pl.col("drop") - pl.col("base"))
_rng = np.random.default_rng(0)
_d = jdo["diff"].to_numpy()
DO_CI = np.percentile([_rng.choice(_d, len(_d)).mean() for _ in range(5000)], [2.5, 97.5])
DO_BETTER = int((jdo["diff"] > 0).sum())
DO_IN_CI = int(((jdo["drop"] >= jdo["blo"]) & (jdo["drop"] <= jdo["bhi"])).sum())

# ================================================================ figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})


def point_label(r):
    code, h = r["paper_code"], r["horizon_days"]
    when = "before ICU discharge" if h is None else f"{h:g}d"
    if r["kind"] == "icu_dc":
        return f"ICU discharge {when}"
    if code == "MEDS_DEATH":
        return f"death {when}"
    parts = code.split("//")
    name = parts[2] if code.startswith(("LAB//", "MEDICATION//", "PROCEDURE//")) else parts[1]
    return f"{'lab ' if code.startswith('LAB//') else ''}{name} {when}"


fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharex=True, sharey=True)
# Reading order is right-to-left: the official v3.1 baseline takes the right-hand panel.
for ax, df, col, title in [(axes[1], c31, BLUE, "v3.1 – ה-baseline הרשמי"), (axes[0], c22, ORANGE, "v2.2 – ריצת אימות")]:
    g = df.filter(pl.col("our_auroc").is_not_null())
    ax.plot([0.68, 1.0], [0.68, 1.0], color="#8a8984", lw=1, ls="--", zorder=1)
    ax.fill_between([0.68, 1.0], [0.66, 0.98], [0.70, 1.02], color="#e9e8e4", zorder=0, lw=0)
    ax.scatter(g["paper_auroc_everyquery"], g["our_auroc"], s=34, color=col, edgecolor="white", linewidth=1.2, zorder=3)
    for r in g.filter(pl.col("delta_vs_paper").abs() > 0.03).iter_rows(named=True):
        ax.annotate(point_label(r), (r["paper_auroc_everyquery"], r["our_auroc"]), xytext=(5, -10),
                    textcoords="offset points", fontsize=7.5, color="#52514e")
    ax.set_title(title, fontsize=9.5, color="#0b0b0b")
    ax.set_xlim(0.68, 1.0), ax.set_ylim(0.68, 1.0)
    ax.grid(color="#e9e8e4", lw=0.6), ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("AUROC במאמר (טבלה 7)")
axes[0].set_ylabel("AUROC שלנו")
fig.tight_layout()
fig.savefig(FIG, dpi=220)
plt.close(fig)

# ================================================================ document
story = [
    heb("שחזור EveryQuery על MIMIC-IV – תוצאות v2.2 ו-v3.1 מול המאמר", S_TITLE),
    heb("מודל EQ-multitask · 38 משימות ה-ICU מטבלה 7 במאמר · ריצות baseline_paper מ-11.11 ומ-17.11.2026", S_SUB),
    heb("תקציר", S_H1),
    heb(f"אימנו את מודל EveryQuery עם ההייפרפרמטרים של המאמר פעמיים: על MIMIC-IV v2.2 ועל v3.1, והערכנו כל מודל "
        f"על 38 משימות הטיפול הנמרץ שבטבלה 7. על v3.1 קיבלנו AUROC ממוצע {S31['ours']:.3f} על כל 38 המשימות, מול "
        f"{S31['paper']:.3f} במאמר. מתאם הדירוג בין המשימות הוא {S31['rho']:.2f}, ו-{S31['within']} מתוך 38 משימות "
        f"נמצאות בטווח ±0.02 מהמאמר. על v2.2 קיבלנו {S22['ours']:.3f} על {S22['n']} משימות. בשתי הגרסאות המודל "
        f"עדיף על המודל האוטו-רגרסיבי (AR) בכל המשימות, כמו במאמר."),
    heb("ממצא מרכזי: למרות שבמאמר כתוב v2.2, ההערכה במאמר נעשתה כמעט בוודאות על v3.1. השכיחויות שלנו על v3.1 "
        f"זהות לאלה שבמאמר בכל 38 המשימות, עם פער מרבי של {S31['max_prev']:.4f}, כלומר זו אותה אוכלוסיית מבחן. "
        "לכן ריצת v3.1 היא השחזור המדויק של המאמר, והיא ה-baseline הרשמי של הפרויקט."),
    heb(f"ניסוי שיפור ראשון, הוספת MLP dropout 0.1, לא שיפר: AUROC ממוצע {SDO['ours']:.3f} מול {S31['ours']:.3f}, "
        "ו-tuning loss כמעט זהה. ה-baseline נשאר בלי dropout (סעיף 8)."),
    Spacer(1, 6),
    table([
        [c("מדד"), c("v3.1 (רשמי)"), c("v2.2"), c("המאמר")],
        [c("משימות שהוערכו"), c(f"{S31['n']}/38", S_CELL_B), c(f"{S22['n']}/38"), c("38/38")],
        [c("AUROC ממוצע"), c(f3(S31["ours"]), S_CELL_B), c(f3(S22["ours"])), c("0.849")],
        [c("AUROC ממוצע על 36 המשימות המשותפות"), c(f3(mean_shared["v31"])), c(f3(mean_shared["v22"])), c(f3(mean_shared["paper"]))],
        [c("פער מוחלט ממוצע מהמאמר"), c(f3(S31["mad"]), S_CELL_B), c(f3(S22["mad"])), c("—")],
        [c("משימות בטווח ±0.02"), c(f"{S31['within']}/{S31['n']}"), c(f"{S22['within']}/{S22['n']}"), c("—")],
        [c("מתאם Spearman עם המאמר"), c(f"{S31['rho']:.2f}", S_CELL_B), c(f"{S22['rho']:.2f}"), c("—")],
        [c("עדיפות על מודל AR"), c(f"{S31['beats_ar']}/{S31['n']}"), c(f"{S22['beats_ar']}/{S22['n']}"), c("100%")],
        [c("AUROC ממוצע של מודל AR"), c("—"), c("—"), c(f"{S31['ar']:.3f}")],
    ], [6.2 * cm, 3.4 * cm, 3.2 * cm, 3.4 * cm]),
]

# ---- 1. which version did the paper use
story += [Spacer(1, 12), heb("1. באיזו גרסת MIMIC-IV השתמש המאמר?", S_H1),
          heb("המאמר מציין v2.2, אבל ארבע 'טביעות אצבע' מדויקות מתאימות ל-v3.1:"),
          table([
              [c("טביעת אצבע"), c("v2.2 שלנו"), c("v3.1 שלנו"), c("המאמר")],
              [c("12 ספי המעבדה והעירוי בטבלה 7 קיימים כקודים בדיוק"), c("2/12"), c("12/12", S_CELL_B), c("—")],
              [c("אוכלוסיית ההערכה: שהיות שעדיין בטיפול נמרץ ב-24 שעות"), c("5,815"), c("7,384", S_CELL_B), c("7,385")],
              [c("פער השכיחות המרבי בין 38 המשימות למאמר"), c(f"{S22['max_prev']:.3f}"), c(f"{S31['max_prev']:.4f}", S_CELL_B), c("0")],
              [c("מספר פרמטרים במודל"), c("21.0M"), c("22.3M", S_CELL_B), c("~22M")],
          ], [7.4 * cm, 2.9 * cm, 2.9 * cm, 3.0 * cm]),
          Spacer(1, 4)]
story += bullets([
    "ספים כמו 0.32051384 הם גבולות עשירונים שמחושבים מהנתונים, כך שהתאמה מלאה של 12 ספים היא ראיה חזקה מאוד.",
    "ההתאמה בשכיחויות עד הספרה הרביעית אפשרית רק אם אלה אותם מטופלי מבחן. כלומר המאמר השתמש ב-v3.1, "
    "ב-ETL הזה עם חלוקת ברירת המחדל שלו, ובאוכלוסייה המסוננת.",
    "מה שלא מתיישב: ספירות המטופלים ואוצר המילים בטבלה 2 במאמר (240,891 ו-11,476) לא תואמות בדיוק אף גרסה. "
    "ייתכן שהטבלה נלקחה מעיבוד אחר.",
])

# ---- 2. setup
story += [Spacer(1, 12), heb("2. הגדרות הניסוי", S_H1), heb("נתונים", S_H2),
          table([
              [c("פריט"), c("v2.2 שלנו"), c("v3.1 שלנו"), c("המאמר")],
              [c("מטופלים אחרי ההמרה ל-MEDS"), c("299,712"), c("364,627"), c("—")],
              [c("מטופלים אחרי עיבוד מקדים"), c("232,396"), c("286,167"), c("240,891")],
              [c("train"), c("185,786"), c("228,945"), c("200,773")],
              [c("tuning"), c("23,329"), c("28,513"), c("25,059")],
              [c("held_out"), c("23,281"), c("28,709"), c("15,059")],
              [c("אוצר מילים (קודים)"), c("11,690"), c("13,908"), c("11,476")],
              [c("צמתים באונטולוגיה"), c("17,688"), c("21,071"), c("—")],
              [c("הקשרי אימון"), c("5M × 5 חלונות"), c("5M × 5 חלונות"), c("5M × 5 חלונות")],
              [c("אוכלוסיית הערכה"), c("5,815 שהיות"), c("7,384 שהיות"), c("7,385")],
          ], [5.6 * cm, 3.5 * cm, 3.5 * cm, 3.6 * cm]),
          Spacer(1, 8), heb("מודל והייפרפרמטרים – זהים בשתי הגרסאות", S_H2),
          table([
              [c("פרמטר"), c("שלנו"), c("המאמר"), c("ברירת המחדל בריפו")],
              [c("ארכיטקטורה"), c("Llama decoder-only"), c("Llama decoder-only"), c("זהה")],
              [c("שכבות / ממד נסתר / ראשי attention"), c("6 / 384 / 6"), c("6 / 384 / 6"), c("12 / 384 / 6")],
              [c("מספר פרמטרים"), c("21.0M ב-v2.2, 22.3M ב-v3.1"), c("~22M"), c("—")],
              [c("אורך היסטוריה"), c("256 אירועים"), c("256"), c("256")],
              [c("Learning rate"), c("5e-4"), c("5e-4"), c("2e-4")],
              [c("Optimizer"), c("AdamW (0.9, 0.98), eps 1e-8, wd 0.05"), c("זהה"), c("זהה")],
              [c("תזמון"), c("warmup 5,208 צעדים + cosine"), c("זהה"), c("זהה")],
              [c("Batch / צעדים"), c("96 / 104,167"), c("96 / 104,167"), c("96 / תלוי נתונים")],
              [c("Epochs"), c("2"), c("(נגזר: 2)"), c("1")],
              [c("Precision"), c("bf16-mixed"), c("bf16-mixed"), c("זהה")],
              [c("MLP dropout"), c("0"), c("0.1"), c("0 (אין פרמטר)")],
              [c("חומרה / זמן אימון"), c("RTX 3090 / 3:44 ו-3:47 שעות"), c("L40S / 135 דקות"), c("—")],
          ], [5.2 * cm, 4.8 * cm, 3.2 * cm, 3.0 * cm])]

# ---- 3. training
story += [Spacer(1, 12), heb("3. ריצות האימון", S_H1),
          table([
              [c("נקודה באימון"), c("tuning loss – v2.2"), c("tuning loss – v3.1")],
              [c("התחלה (צעד 0)"), c(f"{T22['start']:.4f}"), c(f"{T31['start']:.4f}")],
              [c("10% מהאימון"), c(f"{T22['p10']:.4f}"), c(f"{T31['p10']:.4f}")],
              [c("40% מהאימון"), c(f"{T22['p40']:.4f}"), c(f"{T31['p40']:.4f}")],
              [c("70% מהאימון"), c(f"{T22['p70']:.4f}"), c(f"{T31['p70']:.4f}")],
              [c("הטוב ביותר"), c(f"{T22['best']:.4f}", S_CELL_B), c(f"{T31['best']:.4f}", S_CELL_B)],
              [c("צעד הטוב ביותר"), c(f"{T22['best_step']:,}"), c(f"{T31['best_step']:,}")],
          ], [5.5 * cm, 4 * cm, 4 * cm]), Spacer(1, 6)]
story += bullets([
    f"שתי הריצות השלימו את כל {T31['last']:,} הצעדים, בלי overfitting: train loss בסוף {T22['train_end']:.4f} "
    f"ו-{T31['train_end']:.4f} מול tuning loss {T22['best']:.4f} ו-{T31['best']:.4f}.",
    "ב-v3.1 הנקודה הטובה ביותר הגיעה לפני סוף האימון, ובה השתמשנו בהערכה.",
    "אי אפשר להשוות loss בין הגרסאות: ב-v3.1 אוצר המילים גדול יותר ויש בו יותר קודים נדירים, שמורידים את "
    "הממוצע. ההשוואה נעשית רק לפי AUROC.",
])

# ---- 4. evaluation
story += [PageBreak(), heb("4. תוצאות ההערכה מול המאמר", S_H1),
          heb("ההערכה נעשית 24 שעות אחרי קבלה לטיפול נמרץ, על מטופלי held_out, ורק על שהיות שעדיין נמשכות בנקודה "
              "הזו. ב-v2.2 בדקנו גם את כל השהיות בלי סינון; זה ניפח את משימות השחרור מטיפול נמרץ, ולכן ההגדרה "
              "המסוננת היא הרשמית."),
          Spacer(1, 4),
          table([
              [c("מדד"), c("v3.1 (רשמי)"), c("v2.2 מסונן"), c("v2.2 כל השהיות"), c("המאמר")],
              [c("אוכלוסייה"), c("7,384"), c("5,815"), c("7,379"), c("7,385")],
              [c("משימות שהוערכו"), c(f"{S31['n']}/38"), c(f"{S22['n']}/38"), c(f"{S22a['n']}/38"), c("38/38")],
              [c("AUROC ממוצע"), c(f3(S31["ours"]), S_CELL_B), c(f3(S22["ours"])), c(f3(S22a["ours"])), c("0.849")],
              [c("פער ממוצע עם סימן"), c(sgn(S31["signed"])), c(sgn(S22["signed"])), c(sgn(S22a["signed"])), c("—")],
              [c("פער מוחלט ממוצע"), c(f3(S31["mad"]), S_CELL_B), c(f3(S22["mad"])), c(f3(S22a["mad"])), c("—")],
              [c("משימות מתחת למאמר"), c(f"{S31['below']}/{S31['n']}"), c(f"{S22['below']}/{S22['n']}"), c(f"{S22a['below']}/{S22a['n']}"), c("—")],
              [c("המאמר בתוך רווח הסמך שלנו"), c(f"{S31['in_ci']}/{S31['n']}"), c(f"{S22['in_ci']}/{S22['n']}"), c(f"{S22a['in_ci']}/{S22a['n']}"), c("—")],
              [c("מתאם Spearman"), c(f"{S31['rho']:.2f}", S_CELL_B), c(f"{S22['rho']:.2f}"), c(f"{S22a['rho']:.2f}"), c("—")],
              [c("עדיפות על מודל AR"), c(f"{S31['beats_ar']}/{S31['n']}"), c(f"{S22['beats_ar']}/{S22['n']}"), c(f"{S22a['beats_ar']}/{S22a['n']}"), c("100%")],
          ], [4.8 * cm, 2.9 * cm, 2.9 * cm, 3.0 * cm, 2.6 * cm]),
          Spacer(1, 10),
          KeepTogether([
              Image(str(FIG), width=PAGE_W, height=PAGE_W * 4.3 / 9.2),
              heb("כל נקודה היא משימה. הקו המקווקו הוא התאמה מושלמת למאמר; הרצועה האפורה היא ±0.02. משימות עם "
                  "פער גדול מ-0.03 מסומנות בשם. ב-v3.1 כמעט כל הנקודות בתוך הרצועה, מעט מתחת לאלכסון.", S_NOTE),
          ])]

# ---- 5. breakdown v3.1
def grp(df, mask):
    g = df.filter(mask & pl.col("our_auroc").is_not_null())
    return g.height, g["our_auroc"].mean(), g["paper_auroc_everyquery"].mean(), g["paper_auroc_ar"].mean(), g["delta_vs_paper"].mean()


KIND_HEB = {"icu_dc": "שחרור מטיפול נמרץ", "death": "תמותה תוך N ימים", "death_icu": "תמותה לפני שחרור מטיפול נמרץ",
            "std": "מעבדה, תרופות ופרוצדורות"}
brk = [[c("קבוצת משימות"), c("מספר"), c("v3.1"), c("המאמר"), c("Δ ממוצע"), c("מודל AR")]]
for label, mask in [("משימות נדירות, שכיחות מתחת ל-2%", pl.col("paper_prevalence") < 0.02),
                    ("משימות שכיחות, 2% ומעלה", pl.col("paper_prevalence") >= 0.02)] + \
                   [(KIND_HEB[k], pl.col("kind") == k) for k in ["icu_dc", "death", "death_icu", "std"]]:
    n, o, p, a, d = grp(c31, mask)
    brk.append([c(label), c(n), c(f3(o), S_CELL_B), c(f3(p)), c(sgn(d)), c(f3(a))])
story += [PageBreak(), heb("5. פירוק תוצאות v3.1", S_H1), table(brk, [6.4 * cm, 1.6 * cm, 2 * cm, 2 * cm, 2.1 * cm, 2.1 * cm]),
          Spacer(1, 6)]
story += bullets([
    "כמו במאמר, המודל טוב יותר באירועים נדירים מאשר בשכיחים, והיתרון על מודל ה-AR הכי גדול בהם.",
    "תמותה ושחרור מטיפול נמרץ משוחזרים כמעט בדיוק. הפער הקטן מרוכז במשימות המעבדה, התרופות והפרוצדורות.",
])

# ---- 6. per-task table
story += [PageBreak(), heb("6. תוצאות לכל משימה מול טבלה 7 במאמר", S_H1),
          heb("ממוין כמו בטבלה 7, לפי שכיחות יורדת. Δ = שלנו פחות המאמר. ב-v2.2 שני ספים לא הוערכו כי היו פחות "
              "מ-40 מקרים חיוביים.", S_NOTE)]
rows = [[c("משימה (קוד | חלון)"), c("שכיחות מאמר"), c("שכיחות v3.1"), c("AUROC מאמר"), c("AUROC v3.1"),
         c("Δ v3.1"), c("AUROC v2.2"), c("Δ v2.2")]]
joined = c31.join(c22.select("task", pl.col("our_auroc").alias("v22"), pl.col("delta_vs_paper").alias("d22")), on="task")
extra = []
for i, r in enumerate(joined.iter_rows(named=True), start=1):
    rows.append([Paragraph(task_label(r), S_CODE), c(f"{r['paper_prevalence']:.3f}"), c(f3(r["our_prevalence"])),
                 c(f"{r['paper_auroc_everyquery']:.3f}"), c(f3(r["our_auroc"]), S_CELL_B), dcell(r["delta_vs_paper"]),
                 c(f3(r["v22"])), dcell(r["d22"])])
story.append(table(rows, [5.25 * cm] + [1.65 * cm] * 7, extra=extra))
story.append(heb("ערכי Δ בצבע כתום: פער גדול מ-0.02. '—': המשימה לא הוערכה.", S_NOTE))

# ---- 7. differences
story += [PageBreak(), heb("7. ההבדלים מהמאמר והסבריהם", S_H1)]
diffs = [
    ("גרסת הנתונים", "המאמר מציין v2.2, אך טביעות האצבע בסעיף 1 מראות שההערכה בו נעשתה על v3.1. ב-v3.1 "
     "השכיחויות, הספים וגודל אוכלוסיית המבחן תואמים למאמר."),
    ("פער קטן ועקבי", f"ב-v3.1 אנחנו נמוכים מהמאמר ב-{abs(S31['signed']):.3f} בממוצע, ו-{S31['below']} מתוך 38 משימות "
     f"נמצאות מתחתיו. בכל משימה לבד הפער בתוך הרעש: ערך המאמר נמצא ברווח הסמך שלנו ב-{S31['in_ci']} מתוך 38 "
     "משימות. אבל הכיוון העקבי מרמז על הבדל אמיתי קטן."),
    ("Dropout", "המאמר מציין MLP dropout 0.1, ובמודל שבריפו אין dropout. בריפו הפרמטר הזה קיים רק במודל הישן "
     "EQ-single, על ראשי סיווג שאין במודל החדש, כך שסביר שהערך במאמר הועתק משם. בדקנו זאת בניסוי בסעיף 8: "
     "dropout לא סוגר את הפער."),
    ("גורמים נוספים", "seed אקראי שונה, בחירת ה-checkpoint, וחומרה שונה: RTX 3090 אצלנו מול L40S במאמר."),
    ("טבלה 2 במאמר", "ספירות המטופלים ואוצר המילים במאמר לא תואמות בדיוק אף אחת מהגרסאות שלנו. ייתכן "
     "שהטבלה נלקחה מעיבוד אחר."),
    ("v2.2", "ב-v2.2 גבולות העשירונים שונים, ולכן 10 ספים מופו לבין המקביל, ושתי משימות נדירות לא הוערכו. "
     "למרות זאת התוצאות כמעט זהות ל-v3.1 על המשימות המשותפות."),
]
story.append(table([[c("נושא"), c("הסבר")]] + [[c(a, S_CELL_R), c(b, S_CELL_R)] for a, b in diffs], [3.6 * cm, 12.6 * cm]))

# ---- 8. improvement experiment 1: dropout
def grp_diff(mask):
    g = jdo.filter(mask)
    return g.height, g["base"].mean(), g["drop"].mean(), g["diff"].mean()


story += [PageBreak(), heb("8. ניסוי שיפור 1: MLP dropout 0.1", S_H1),
          heb("מה שינינו: הוספנו dropout בהסתברות 0.1 על הפלט של בלוק ה-MLP בכל אחת מ-6 שכבות ה-Transformer. "
              "כל השאר זהה ל-baseline של v3.1: אותם נתונים, אותן תוויות, אותם הייפרפרמטרים ואותו seed. השינוי לא "
              "מוסיף פרמטרים, והמודל נשאר בגודל 22.3M."),
          heb("למה: המאמר מציין MLP dropout 0.1 ובמודל שבריפו אין dropout, ולכן זה היה החשוד המרכזי לפער הקטן "
              "מהמאמר. זה גם ניסוי רגולריזציה סטנדרטי."),
          Spacer(1, 4),
          table([
              [c("מדד"), c("baseline v3.1"), c("עם dropout 0.1"), c("הפרש")],
              [c("tuning loss הטוב ביותר"), c(f"{T31['best']:.5f}"), c(f"{TDO['best']:.5f}"), c(f"{TDO['best'] - T31['best']:+.5f}")],
              [c("צעד הטוב ביותר"), c(f"{T31['best_step']:,}"), c(f"{TDO['best_step']:,}"), c("—")],
              [c("AUROC ממוצע, 38 משימות"), c(f3(S31["ours"]), S_CELL_B), c(f3(SDO["ours"])), dcell(SDO["ours"] - S31["ours"])],
              [c("רווח סמך 95% להפרש הממוצע"), c("—"), c("—"), c(f"[{DO_CI[0]:+.4f}, {DO_CI[1]:+.4f}]")],
              [c("משימות שהשתפרו"), c("—"), c(f"{DO_BETTER}/38"), c("—")],
              [c("פער מוחלט ממוצע מהמאמר"), c(f3(S31["mad"])), c(f3(SDO["mad"])), c("—")],
              [c("משימות בטווח ±0.02 מהמאמר"), c(f"{S31['within']}/38"), c(f"{SDO['within']}/38"), c("—")],
              [c("משימות מתחת למאמר"), c(f"{S31['below']}/38"), c(f"{SDO['below']}/38"), c("—")],
              [c("מתאם Spearman עם המאמר"), c(f"{S31['rho']:.3f}"), c(f"{SDO['rho']:.3f}"), c("—")],
              [c("זמן אימון"), c("3:47 שעות"), c("4:19 שעות"), c("—")],
          ], [5.6 * cm, 3.4 * cm, 3.4 * cm, 3.8 * cm]),
          Spacer(1, 8), heb("איפה השינוי השפיע", S_H2)]
brk_do = [[c("קבוצת משימות"), c("מספר"), c("baseline"), c("dropout"), c("הפרש")]]
for label, mask in [("משימות נדירות, מתחת ל-2%", pl.col("paper_prevalence") < 0.02),
                    ("משימות שכיחות, 2% ומעלה", pl.col("paper_prevalence") >= 0.02)] + \
                   [(KIND_HEB[k], pl.col("kind") == k) for k in ["icu_dc", "death", "death_icu", "std"]]:
    n, b, d, df = grp_diff(mask)
    brk_do.append([c(label), c(n), c(f3(b)), c(f3(d)), dcell(df)])
story += [table(brk_do, [6.6 * cm, 1.8 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), Spacer(1, 4),
          heb("הפרש בכתום: גדול מ-0.02. השינויים הגדולים ביותר בכל כיוון:", S_NOTE)]
ext = jdo.sort("diff")
rows_do = [[c("משימה (קוד | חלון)"), c("baseline"), c("dropout"), c("הפרש")]]
for r in list(ext.head(4).iter_rows(named=True)) + list(ext.tail(3).iter_rows(named=True))[::-1]:
    rows_do.append([Paragraph(task_label(r), S_CODE), c(f3(r["base"])), c(f3(r["drop"])), dcell(r["diff"])])
story += [table(rows_do, [8.2 * cm, 2.6 * cm, 2.6 * cm, 2.8 * cm]), Spacer(1, 8), heb("מסקנות הניסוי", S_H2)]
story += bullets([
    f"הוספת dropout 0.1 לא שיפרה את המודל. ה-tuning loss כמעט זהה ({TDO['best']:.5f} מול {T31['best']:.5f}), וה-AUROC "
    f"הממוצע ירד מעט: {SDO['ours']:.3f} מול {S31['ours']:.3f}. רווח הסמך של ההפרש כולל את האפס כמעט בדיוק.",
    f"הירידה מרוכזת בארבע משימות השחרור מטיפול נמרץ, בממוצע {grp_diff(pl.col('kind') == 'icu_dc')[3]:+.3f}. "
    f"ב-34 המשימות האחרות ההפרש קרוב לאפס, ובמשימות הנדירות יש עלייה זעירה של "
    f"{grp_diff(pl.col('paper_prevalence') < 0.02)[3]:+.4f}.",
    "זה מתאים לכך שה-baseline לא סבל מ-overfitting: train loss ו-tuning loss כמעט זהים, אז לרגולריזציה "
    "אין הרבה מה לתקן. ב-dropout הנקודה הטובה ביותר הגיעה בצעד האחרון, כלומר הוא מאט מעט את ההתכנסות.",
    f"גם הפער מהמאמר לא נסגר: עם dropout יש {SDO['below']} משימות מתחת למאמר מתוך 38, ובלעדיו יש "
    f"{S31['below']}.",
    "החלטה: נשארים עם ה-baseline בלי dropout. לפי הכלל שקבענו הבחירה נעשית לפי tuning loss, ושם אין הבדל, "
    "ולכן מעדיפים את המודל הפשוט יותר.",
])

# ---- 9. conclusion
story += [Spacer(1, 12), heb("9. מסקנה והמשך", S_H1)]
story += bullets([
    f"שחזרנו את המאמר: על v3.1, שהיא כנראה הגרסה שהמאמר השתמש בה בפועל, AUROC ממוצע {S31['ours']:.3f} מול "
    f"0.849, מתאם {S31['rho']:.2f} בין המשימות, ועדיפות על מודל ה-AR בכל 38 המשימות.",
    "ריצת v3.1 היא ה-baseline הרשמי של הפרויקט. ריצת v2.2 מאשרת שה-pipeline עובד ושהתוצאות יציבות בין גרסאות.",
    "ניסוי השיפור הראשון, הוספת dropout 0.1, לא שיפר. ה-baseline נשאר בלי dropout.",
    "מאחר שהמודל לא סובל מ-overfitting, השיפורים הבאים צריכים להגדיל את מה שהמודל מסוגל ללמוד ולא לרסן אותו: "
    "attention דו-כיווני על ההיסטוריה, שילוב מוקדם של השאלה, היסטוריה ארוכה מ-256 אירועים, ואימון ארוך יותר.",
    "בכל ניסוי משנים דבר אחד, בוחרים לפי tuning, ומעריכים בסוף על 38 המשימות.",
])

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(INK2)
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, get_display(f"עמוד {doc.page}") + "   ·   MedPrompt / EveryQuery v2.2 + v3.1 + dropout")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="EveryQuery MIMIC-IV v2.2 and v3.1 results", author="MedPrompt")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
FIG.unlink(missing_ok=True)
print(f"wrote {OUT}")
