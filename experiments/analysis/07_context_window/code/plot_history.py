"""Gain of the 1024 window over 256 by patient history length (results/history.csv -> results/gain_by_history.png)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
R = Path(__file__).resolve().parents[1] / "results"
h = pl.read_csv(R / "history.csv").filter(pl.col("events") != "all")
fig, ax = plt.subplots(1, 2, figsize=(10, 4), facecolor="#fcfcfb")
for a, m in zip(ax, ("auroc", "auprc")):
    t = h.filter(pl.col("metric") == m); d = t["d"].to_numpy()
    a.set_facecolor("#fcfcfb"); a.axhline(0, color="#8a8984", lw=1)
    a.errorbar(range(len(d)), d, yerr=[d - t["lo"].to_numpy(), t["hi"].to_numpy() - d], fmt="o", ms=8, lw=2, color="#2a78d6")
    for i, v in enumerate(d):
        a.annotate(f"{v:+.3f}", (i, v), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
    a.set_xticks(range(len(d)), [f"{e}\n({s:.0%})" for e, s in zip(t["events"], t["row_share"])], fontsize=9)
    a.set_xlim(-.4, len(d) - .35); a.set_title(f"{m.upper()}: window 1024 minus 256", loc="left", fontsize=11)
    a.set_xlabel("Events in the patient's history (share of examples)")
    a.grid(axis="y", color="#e6e5e0", lw=.7); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False)
fig.text(.01, .01, "Mean of up to 40 diagnoses, 30 days. Bars: 95% CI, patient bootstrap. <=256 is the control: both models see the same events.", fontsize=8, color="#52514e")
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(R / "gain_by_history.png", dpi=150)
