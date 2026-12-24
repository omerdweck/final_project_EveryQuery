"""Figures for the rarity report (static PNGs, read from the tables the other scripts write).

    python figures.py [--split tuning|held_out]

fig1  metrics vs train subjects with the code (binned, mean and code-clustered 95% CI), one line per horizon
fig2  patient diversity: AUROC and precision-at-the-top gain per 10x more training patients (runs 07-09)
fig3  Method A: ΔAUROC of anchored ('target') vs un-anchored ('control') codes of the same band, per run
fig4  precision@5% vs train subjects with the code, raw and as a share of the best value the prevalence allows
Palette: the dataviz skill's validated default categorical order (blue, orange, aqua, yellow, magenta).
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from rarity_common import RES, boot_ci  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
EDGES = np.array([10, 100, 250, 500, 1000, 2289, 5000, 11447, 22894, 50000, 250000])


def style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def binned(e: pl.DataFrame, col: str):
    x, y, lo, hi = [], [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
        g = e.filter((pl.col("code_n_subjects") > a) & (pl.col("code_n_subjects") <= b) & pl.col(col).is_finite())
        if g.height < 20:
            continue
        v = g[col].to_numpy()
        l_, h_ = boot_ci(v, g["vocab_index"].to_numpy(), n=200)
        x.append(np.sqrt(a * b)); y.append(v.mean()); lo.append(l_); hi.append(h_)
    return map(np.asarray, (x, y, lo, hi))


def fig1(split: str) -> None:
    e = pl.read_parquet(RES / f"task_table.{split}.parquet").filter(pl.col("evaluable") & pl.col("auroc").is_not_nan())
    panels = [("auroc", "AUROC", "Ranking: AUROC"),
              ("recall_top5", "share of cases in top 5%", "Finding the cases: recall@5%"),
              ("auprc_vs_binormal", "log(AUPRC / AUPRC implied by AUROC)", "Top of the list: AUPRC vs its ROC")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, yl, title) in zip(axes, panels, strict=True):
        for i, h in enumerate(sorted(e["horizon_days"].unique())):
            x, y, lo, hi = binned(e.filter(pl.col("horizon_days") == h), col)
            ax.fill_between(x, lo, hi, color=CAT[i], alpha=0.15, lw=0)
            ax.plot(x, y, color=CAT[i], lw=2, marker="o", ms=4, label=f"{int(h)} d")
        for v, lab in ((0.01, "1%"), (0.05, "5%"), (0.10, "10%")):
            ax.axvline(v * 228_945, color=MUTED, lw=0.8, ls=":")
            ax.text(v * 228_945 * 1.08, 0.02, lab, transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7, ha="left", va="bottom")
        ax.set_xscale("log")
        style(ax, title, yl, "train subjects with the code (log)")
    axes[0].legend(title="horizon", frameon=False, fontsize=8, title_fontsize=8)
    fig.suptitle(f"Arm 0 baseline by code rarity ({split} panel; mean, code-clustered 95% CI; dotted = patient prevalence)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(RES / "figures" / f"fig1_metrics_vs_rarity_{split}.png", dpi=140)
    plt.close(fig)


def fig2(split: str) -> None:
    md = (RES / f"sensitivity_{split}.md").read_text().splitlines()
    i = md.index("### By train subjects (finer)")
    rows = []
    for r in md[i + 4:]:
        if not r.startswith("|"):
            break
        rows.append(r)
    lab, s_auc, s_avb = [], [], []
    parse = lambda c: [float(t) for t in c.replace("[", " ").replace("]", " ").replace(",", " ").split()]  # noqa: E731
    for r in rows:
        c = [t.strip() for t in r.strip("|").split("|")]
        lab.append(c[0].split(": ")[1]); s_auc.append(parse(c[2])); s_avb.append(parse(c[3]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, vals, title, yl in ((axes[0], s_auc, "AUROC gain per 10× more patients", "Δ AUROC"),
                                (axes[1], s_avb, "Top-of-list gain per 10× more patients", "Δ log(AUPRC / binormal)")):
        v = np.array(vals)
        x = np.arange(len(lab))
        ax.bar(x, v[:, 0], width=0.6, color=CAT[0])
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, lw=1, capsize=3)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, lab, rotation=30, ha="right")
        style(ax, title, yl, "train subjects with the code")
    fig.suptitle(f"Runs 07–09 vs Arm 0: same 5M contexts, 10–100% of patients ({split} panel, 95% CI)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(RES / "figures" / f"fig2_patient_diversity_{split}.png", dpi=140)
    plt.close(fig)


def fig3(split: str) -> None:
    md = (RES / f"sensitivity_{split}.md").read_text().splitlines()
    i = next(k for k, r in enumerate(md) if r.startswith("| run | group"))
    rows = {}
    for r in md[i + 2:]:
        if not r.startswith("|"):
            break
        c = [t.strip() for t in r.strip("|").split("|")]
        nums = [float(t) for t in c[4].replace("[", " ").replace("]", " ").replace(",", " ").split()]
        rows[(c[0], c[1])] = nums
    runs = ["02_a_r0.3", "03_a_r0.2", "04_a_r0.1", "06_a_subject_matched", "00_baseline_lseed2", "00_baseline_seed2"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (grp, name) in enumerate((("target", "anchored codes (target)"), ("control", "same band, not anchored"))):
        y = np.arange(len(runs)) + (j - 0.5) * 0.25
        v = np.array([rows[(r, grp)] for r in runs])
        ax.errorbar(v[:, 0], y, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=CAT[j], ms=6,
                    lw=1.5, capsize=2, label=name)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(np.arange(len(runs)), runs)
    ax.invert_yaxis()
    style(ax, "Method A: anchored codes gain nothing over un-anchored ones", "", "Δ AUROC vs Arm 0 (95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RES / "figures" / f"fig3_method_a_target_vs_control_{split}.png", dpi=140)
    plt.close(fig)


def fig4(split: str) -> None:
    """precision@5%: share of the top 5% of scores that are true cases.  With prevalence p < 5% there are not
    enough cases to fill the top 5%, so a perfect model only reaches p / 5%; the right panel divides by that."""
    e = pl.read_parquet(RES / f"task_table.{split}.parquet").filter(pl.col("evaluable") & pl.col("auroc").is_not_nan())
    e = e.with_columns((pl.col("prec_top5") / (pl.col("prevalence") / 0.05).clip(upper_bound=1.0)).alias("prec5_of_max"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, title, yl in ((axes[0], "prec_top5", "Precision@5% (log scale)", "true cases among the top 5% of scores"),
                               (axes[1], "prec5_of_max", "Precision@5% relative to a perfect model", "share of the best possible precision@5%")):
        for i, h in enumerate(sorted(e["horizon_days"].unique())):
            x, y, lo, hi = binned(e.filter(pl.col("horizon_days") == h), col)
            ax.fill_between(x, lo, hi, color=CAT[i], alpha=0.15, lw=0)
            ax.plot(x, y, color=CAT[i], lw=2, marker="o", ms=4, label=f"{int(h)} d")
        for v, lab in ((0.01, "1%"), (0.05, "5%"), (0.10, "10%")):
            ax.axvline(v * 228_945, color=MUTED, lw=0.8, ls=":")
            ax.text(v * 228_945 * 1.08, 0.02, lab, transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7, ha="left", va="bottom")
        ax.set_xscale("log")
        style(ax, title, yl, "train subjects with the code (log)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(top=1)
    axes[1].set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].legend(title="horizon", frameon=False, fontsize=8, title_fontsize=8, loc="upper left")
    fig.suptitle(f"Arm 0 baseline by code rarity ({split} panel; mean, code-clustered 95% CI; dotted = patient prevalence)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(RES / "figures" / f"fig4_precision_at_5_{split}.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tuning", choices=["tuning", "held_out"])
    a = ap.parse_args()
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    fig1(a.split)
    fig2(a.split)
    fig3(a.split)
    fig4(a.split)
    print("figures ->", RES / "figures")


if __name__ == "__main__":
    main()
