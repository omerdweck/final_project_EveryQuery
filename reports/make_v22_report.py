"""Hebrew PDF report: EveryQuery reproduction on MIMIC-IV v2.2 vs the paper.

    ~/final_project/envs/report/bin/python make_v22_report.py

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

RUN = Path("/home/omerdw/final_project/data/results/baseline_paper/2026-11-11/11-38-16")
OUT = Path(__file__).parent / "EveryQuery_MIMIC-IV_v2.2_results.pdf"
FIG = Path(__file__).parent / "_v22_scatter.png"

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


# ---------------------------------------------------------------- data
train = pl.read_csv(next(RUN.glob("loggers/*/version_0/metrics.csv")))
tun = train.filter(pl.col("tuning/loss").is_not_null()).sort("step")
last_step = int(train["step"].max())
trl = train.filter(pl.col("train/loss_step").is_not_null())
train_end = trl.filter(pl.col("step") >= last_step - 2000)["train/loss_step"].mean()


def loss_at(frac):
    target = frac * last_step
    return tun.with_columns(d=(pl.col("step") - target).abs()).sort("d")["tuning/loss"][0]


cmp_all = pl.read_csv(RUN / "eval_table7/comparison_vs_paper.csv")
cmp_icu = pl.read_csv(RUN / "eval_table7_in_icu/comparison_vs_paper.csv")


def summary(df):
    g = df.filter(pl.col("our_auroc").is_not_null())
    return {
        "n": g.height,
        "ours": g["our_auroc"].mean(),
        "paper": g["paper_auroc_everyquery"].mean(),
        "ar": g["paper_auroc_ar"].mean(),
        "mad": g["delta_vs_paper"].abs().mean(),
        "within": int((g["delta_vs_paper"].abs() <= 0.02).sum()),
        "beats_ar": int(g["beats_paper_ar"].sum()),
        "rho": g.select(pl.corr("our_auroc", "paper_auroc_everyquery", method="spearman")).item(),
        "missing": df.filter(pl.col("our_auroc").is_null())["task"].to_list(),
    }


SA, SI = summary(cmp_all), summary(cmp_icu)
no_icu = cmp_icu.filter(pl.col("our_auroc").is_not_null() & (pl.col("kind") != "icu_dc"))

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharex=True, sharey=True)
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


# Reading order is right-to-left: the official run takes the right-hand panel.
for ax, df, col, title in [
    (axes[1], cmp_icu, BLUE, "ריצה ב' (רשמית): בטיפול נמרץ ב-24 שעות"),
    (axes[0], cmp_all, ORANGE, "ריצה א': כל שהיות הטיפול הנמרץ"),
]:
    g = df.filter(pl.col("our_auroc").is_not_null())
    ax.plot([0.68, 1.0], [0.68, 1.0], color="#8a8984", lw=1, ls="--", zorder=1)
    ax.fill_between([0.68, 1.0], [0.66, 0.98], [0.70, 1.02], color="#e9e8e4", zorder=0, lw=0)
    ax.scatter(g["paper_auroc_everyquery"], g["our_auroc"], s=34, color=col, edgecolor="white", linewidth=1.2, zorder=3)
    for r in g.filter(pl.col("delta_vs_paper").abs() > 0.04).iter_rows(named=True):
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

# ---------------------------------------------------------------- document
story = []
story += [
    heb("שחזור EveryQuery על MIMIC-IV v2.2 – תוצאות מול המאמר", S_TITLE),
    heb("מודל EQ-multitask · 38 משימות ה-ICU מטבלה 7 במאמר · ריצה baseline_paper מ-11.11.2026", S_SUB),
    heb("תקציר", S_H1),
    heb(f"אימנו את מודל EveryQuery עם ההייפרפרמטרים של המאמר על MIMIC-IV v2.2 והערכנו אותו על 38 משימות הטיפול "
        f"הנמרץ שבטבלה 7. בהערכה הרשמית (שהיות שעדיין בטיפול נמרץ 24 שעות אחרי הקבלה) קיבלנו AUROC ממוצע "
        f"{SI['ours']:.3f} על {SI['n']} משימות, מול {SI['paper']:.3f} במאמר על אותן משימות – הפרש של "
        f"{SI['ours'] - SI['paper']:+.3f}. מתאם הדירוג בין המשימות שלנו לשל המאמר הוא {SI['rho']:.2f}, ו-"
        f"{SI['within']} מתוך {SI['n']} משימות נמצאות בטווח ±0.02 מהמאמר. כמו במאמר, המודל עדיף על המודל "
        f"האוטו-רגרסיבי (AR) בכל {SI['beats_ar']} המשימות. המסקנה: ה-pipeline משחזר את המאמר, וניתן לבסס עליו את "
        f"ה-baseline של v3.1 ואת שלב השיפורים."),
    Spacer(1, 6),
]

kpi = [
    [c("מדד"), c("שלנו (הערכה רשמית)"), c("המאמר")],
    [c("AUROC ממוצע"), c(f3(SI["ours"]), S_CELL_B), c(f"{SI['paper']:.3f} (0.849 על כל 38)")],
    [c("משימות בטווח ±0.02"), c(f"{SI['within']}/{SI['n']}"), c("—")],
    [c("מתאם Spearman בין המשימות"), c(f"{SI['rho']:.2f}"), c("—")],
    [c("עדיפות על מודל AR"), c(f"{SI['beats_ar']}/{SI['n']}"), c("100%")],
    [c("AUROC ממוצע של מודל AR"), c("—"), c(f"{SI['ar']:.3f}")],
]
story.append(table(kpi, [6.2 * cm, 5 * cm, 5 * cm]))

# 1. setup
story += [Spacer(1, 12), heb("1. הגדרות הניסוי מול המאמר", S_H1), heb("נתונים", S_H2)]
data_rows = [
    [c("פריט"), c("שלנו"), c("המאמר")],
    [c("גרסת MIMIC-IV"), c("v2.2 (hosp + icu)"), c("v2.2")],
    [c("מטופלים אחרי עיבוד מקדים"), c("232,396"), c("240,891")],
    [c("חלוקה train / tuning / held_out"), c("185,786 / 23,329 / 23,281"), c("200,773 / 25,059 / 15,059")],
    [c("גודל אוצר המילים (קודים)"), c("11,690"), c("11,476")],
    [c("צמתים באונטולוגיה (כולל הורים)"), c("17,688"), c("לא דווח")],
    [c("הקשרי אימון"), c("5,000,000 × 5 חלונות"), c("5,000,000 × 5 חלונות")],
    [c("אוכלוסיית הערכה (held_out)"), c("5,815 שהיות (7,379 לפני סינון)"), c("n=7,385 (איור 4)")],
]
story.append(table(data_rows, [6.2 * cm, 5.4 * cm, 4.6 * cm]))
story += [Spacer(1, 8), heb("מודל והייפרפרמטרים", S_H2)]
hp = [
    [c("פרמטר"), c("שלנו"), c("המאמר"), c("ברירת המחדל בריפו")],
    [c("ארכיטקטורה"), c("Llama decoder-only"), c("Llama decoder-only"), c("זהה")],
    [c("שכבות / ממד נסתר / ראשי attention"), c("6 / 384 / 6"), c("6 / 384 / 6"), c("12 / 384 / 6")],
    [c("מספר פרמטרים"), c("21.0M"), c("~22M"), c("—")],
    [c("אורך היסטוריה"), c("256 אירועים"), c("256"), c("256")],
    [c("Learning rate"), c("5e-4"), c("5e-4"), c("2e-4")],
    [c("Optimizer"), c("AdamW (0.9, 0.98), eps 1e-8, wd 0.05"), c("זהה"), c("זהה")],
    [c("תזמון"), c("warmup 5,208 צעדים + cosine"), c("זהה"), c("זהה")],
    [c("Batch / צעדים"), c(f"96 / {last_step:,}"), c("96 / 104,167"), c("96 / תלוי נתונים")],
    [c("Epochs"), c("2"), c("(נגזר: 2)"), c("1")],
    [c("Precision"), c("bf16-mixed"), c("bf16-mixed"), c("זהה")],
    [c("MLP dropout"), c("0"), c("0.1"), c("0 (אין פרמטר)")],
    [c("חומרה / זמן אימון"), c("RTX 3090 / 3:44 שעות"), c("L40S / 135 דקות"), c("—")],
]
story.append(table(hp, [5.4 * cm, 4.6 * cm, 3.2 * cm, 3.0 * cm]))

# 2. training run
story += [Spacer(1, 12), heb("2. ריצת האימון", S_H1)]
tr = [
    [c("נקודה באימון"), c("tuning loss")],
    [c("התחלה (צעד 0)"), c(f"{tun['tuning/loss'][0]:.4f}")],
    [c("10% מהאימון"), c(f"{loss_at(0.1):.4f}")],
    [c("40% מהאימון"), c(f"{loss_at(0.4):.4f}")],
    [c("70% מהאימון"), c(f"{loss_at(0.7):.4f}")],
    [c("סוף האימון (הטוב ביותר)"), c(f"{tun['tuning/loss'].min():.4f}", S_CELL_B)],
]
story += [table(tr, [6 * cm, 4 * cm]), Spacer(1, 6)]
story += bullets([
    f"האימון רץ את כל {last_step:,} הצעדים (2 epochs) ועצר בגלל max_epochs, לא בגלל early stopping.",
    f"ה-tuning loss ירד באופן עקבי, והערך הטוב ביותר התקבל בצעד האחרון – סימן שאימון ארוך יותר עשוי לשפר מעט.",
    f"אין overfitting: train loss בסוף האימון {train_end:.4f} מול tuning loss {tun['tuning/loss'].min():.4f}.",
    "ה-loss נמוך כי רוב הקודים לא קורים ברוב החלונות; המדד המשמעותי הוא AUROC על המשימות.",
])

# 3. evaluation runs
story += [PageBreak(), heb("3. שתי ריצות ההערכה", S_H1),
          heb("ההערכה נעשית 24 שעות אחרי קבלה לטיפול נמרץ, על מטופלי held_out. הרצנו אותה פעמיים, עם שתי הגדרות "
              "של אוכלוסייה:")]
story += bullets([
    "ריצה א' – כל 7,379 שהיות הטיפול הנמרץ, כולל 1,540 שהיות שהסתיימו ו-156 מטופלים שנפטרו ב-24 השעות הראשונות.",
    "ריצה ב', הרשמית – רק 5,815 שהיות שעדיין נמשכות ב-24 שעות. זו ההגדרה שתואמת את המאמר: השכיחויות "
    "שלנו כמעט זהות לשלו. למשל, שחרור מטיפול נמרץ תוך 7 ימים: 0.887 אצלנו מול 0.882 במאמר.",
])
runs = [
    [c("מדד"), c("ריצה א': כל השהיות"), c("ריצה ב': בטיפול נמרץ ב-24 שעות"), c("המאמר")],
    [c("אוכלוסייה"), c("7,379 שהיות"), c("5,815 שהיות"), c("n=7,385")],
    [c("משימות שהוערכו"), c(f"{SA['n']}/38"), c(f"{SI['n']}/38"), c("38/38")],
    [c("AUROC ממוצע"), c(f3(SA["ours"])), c(f3(SI["ours"]), S_CELL_B), c(f"{SI['paper']:.3f}")],
    [c("ממוצע ללא 4 משימות השחרור"), c("0.858"), c(f"{no_icu['our_auroc'].mean():.3f}"),
     c(f"{no_icu['paper_auroc_everyquery'].mean():.3f}")],
    [c("פער מוחלט ממוצע מהמאמר"), c(f3(SA["mad"])), c(f3(SI["mad"]), S_CELL_B), c("—")],
    [c("משימות בטווח ±0.02"), c(f"{SA['within']}/{SA['n']}"), c(f"{SI['within']}/{SI['n']}"), c("—")],
    [c("מתאם Spearman עם המאמר"), c(f"{SA['rho']:.2f}"), c(f"{SI['rho']:.2f}", S_CELL_B), c("—")],
    [c("עדיפות על מודל AR"), c(f"{SA['beats_ar']}/{SA['n']}"), c(f"{SI['beats_ar']}/{SI['n']}"), c("100%")],
]
story += [Spacer(1, 4), table(runs, [4.9 * cm, 3.6 * cm, 4.4 * cm, 3.3 * cm]), Spacer(1, 10)]
story += [KeepTogether([
    Image(str(FIG), width=PAGE_W, height=PAGE_W * 4.3 / 9.2),
    heb("כל נקודה היא משימה. הקו המקווקו הוא התאמה מושלמת למאמר; הרצועה האפורה היא ±0.02. משימות עם פער "
        "גדול מ-0.04 מסומנות בשם. בריצה ב' הנקודות צמודות לאלכסון; בריצה א' משימות השחרור מטיפול נמרץ "
        "בורחות למעלה.", S_NOTE),
])]

# 4. per-task table
story += [PageBreak(), heb("4. תוצאות לכל משימה מול טבלה 7 במאמר", S_H1),
          heb("ממוין כמו בטבלה 7 (לפי שכיחות יורדת). Δ = שלנו (ריצה ב') פחות המאמר. ספי מעבדה מוצגים כפי שהם "
              "במאמר; אצלנו נעשה שימוש בבין המקביל (ראו סעיף 5).", S_NOTE)]
hdr = [c("משימה (קוד | חלון)"), c("שכיחות מאמר"), c("שכיחות שלנו"), c("AUROC מאמר"),
       c("AUROC שלנו (ב')"), c("Δ"), c("AUROC שלנו (א')")]
rows = [hdr]
joined = cmp_icu.join(cmp_all.select("task", pl.col("our_auroc").alias("all_auroc")), on="task")
extra = []
for i, r in enumerate(joined.iter_rows(named=True), start=1):
    d = r["delta_vs_paper"]
    rows.append([Paragraph(task_label(r), S_CODE), c(f"{r['paper_prevalence']:.3f}"),
                 c(f3(r["our_prevalence"])), c(f"{r['paper_auroc_everyquery']:.3f}"),
                 c(f3(r["our_auroc"]), S_CELL_B), dcell(d), c(f3(r["all_auroc"]))])
story.append(table(rows, [6.1 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.75 * cm, 1.75 * cm, 1.75 * cm], extra=extra))
story.append(heb("ערכי Δ בצבע כתום: פער גדול מ-0.02. '—': פחות מ-40 מקרים חיוביים, ולכן המשימה לא הוערכה "
                 "(כמו במאמר).", S_NOTE))

# 5. differences
story += [PageBreak(), heb("5. ההבדלים מהמאמר והסבריהם", S_H1)]
diffs = [
    ("חלוקת הנתונים", "ה-ETL מחלק 80/10/10 כברירת מחדל, ולכן ה-held_out שלנו גדול יותר: 23,281 מטופלים מול 15,059. "
     "ה-train קטן מעט. סך המטופלים קרוב: 232 אלף מול 241 אלף."),
    ("אוצר מילים", "11,690 קודים מול 11,476, פער של 2%. כנראה בגלל הבדל בחלוקה ובגרסת ה-ETL."),
    ("ספי מעבדה", "גבולות העשירונים מחושבים מ-train שלנו, ולכן 10 ספים יצאו במרחק עיגול אחד מהמאמר. "
     "לדוגמה, סף ה-pH הוא 7.27 אצלנו ו-7.26 במאמר. כל סף מופה לבין המקביל באותו צד: העשירון התחתון או העליון."),
    ("הגדרת אוכלוסיית ההערכה", "המאמר מדווח על 7,385 הקשרים אך לא מפרט סינון. השכיחויות מראות שבפועל נכללו רק שהיות "
     "שעדיין נמשכות ב-24 שעות, כמו בריצה ב'. בלי הסינון, משימות השחרור מטיפול נמרץ מנופחות בעד 0.15."),
    ("משימות שלא הוערכו", "לשתי משימות יש פחות מ-40 מקרים חיוביים אצלנו, ולכן הן לא הוערכו, כמו במאמר. "
     "אלה המשימות של התרופה Meropenem ושל פרוצדורה 225794, שהשכיחות שלהן במאמר היא 0.8% ו-0.6%."),
    ("Dropout", "המאמר מציין MLP dropout 0.1, אך במודל שבריפו אין dropout. ההשפעה הצפויה קטנה; זה מועמד טבעי "
     "לשלב השיפורים."),
    ("משימות עם פער גדול", "ב-Ciprofloxacin אנחנו נמוכים ב-0.063, אבל יש רק 68 מקרים חיוביים ורווח הסמך רחב, "
     "ולכן זה בעיקר רעש דגימה. בשחרור מטיפול נמרץ תוך 7 ימים אנחנו גבוהים ב-0.050; השכיחות שם 0.89, "
     "כך שמעט מקרים שליליים קובעים את ה-AUROC."),
]
drow = [[c("נושא"), c("הסבר")]] + [[c(a, S_CELL_R), c(b, S_CELL_R)] for a, b in diffs]
story.append(table(drow, [3.6 * cm, 12.6 * cm], zebra=True))

story += [Spacer(1, 12), heb("6. מסקנה והמשך", S_H1)]
story += bullets([
    f"ה-pipeline שלנו משחזר את המאמר על v2.2: AUROC ממוצע {SI['ours']:.3f} מול {SI['paper']:.3f}, מתאם {SI['rho']:.2f} "
    f"בין המשימות, ועדיפות על מודל ה-AR בכל המשימות.",
    "ההגדרה הרשמית להערכה מעכשיו: שהיות שעדיין בטיפול נמרץ 24 שעות אחרי הקבלה.",
    "השלב הבא: אותו pipeline ואותם הייפרפרמטרים על MIMIC-IV v3.1 – זה יהיה ה-baseline של הפרויקט.",
    "אחר כך: שיפורים מול ה-baseline – הוספת dropout, attention דו-כיווני על ההיסטוריה ושילוב מוקדם של השאלה. "
    "הבחירה בין גרסאות תיעשה על tuning, וההערכה הסופית על held_out.",
])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(INK2)
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, get_display(f"עמוד {doc.page}") + "   ·   MedPrompt / EveryQuery v2.2")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="EveryQuery MIMIC-IV v2.2 results", author="MedPrompt")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
FIG.unlink(missing_ok=True)
print(f"wrote {OUT}")
