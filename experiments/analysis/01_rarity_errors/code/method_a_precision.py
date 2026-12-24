"""precision@5% of every Method A run vs the Reference with the same training budget, by code rarity.

    python method_a_precision.py [--split held_out|tuning]   # -> results/method_a_precision_<split>.{csv,md}, figures/fig5_*

Tasks: (code, horizon) evaluable (>= 10 positives and negatives) in the Reference; all runs score the same panel.
Per rarity bin: relative change = mean prec@5% of the run / mean prec@5% of the Reference - 1, with a bootstrap 95%
CI that resamples codes.  The CI covers which codes are in the bin, NOT training noise; for that, compare with the
extra Reference seeds (same budget, no anchoring).
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from figures import EDGES, GRID, INK, MUTED, style  # noqa: E402
from rarity_common import KEYS, N_TRAIN_SUBJECTS, PANEL_FILE, PBIN_LABELS, RES, SAMP, evaluable, pbin_expr  # noqa: E402

# realized share of anchored prompts (%), ascending; from sampling/grid/message_to_liat.md
CONFIGS = {"m2_r1": 2, "m5_r1": 8, "m2_r5": 11, "m2_r10": 18, "m10_r1": 18, "m5_r5": 43, "m10_r2": 46, "m10_r3": 66, "m5_r10": 72}
REFS = {"1M": ("grid/REF_N1M", ["grid/REF_N1M_s2"]),
        "5M": ("00_baseline", ["00_baseline_lseed2", "00_baseline_seed2", "00_baseline_seed3"]),
        "10M": ("grid/REF_N10M", ["grid/REF_N10M_s2"])}
BATCH1 = ["01_method_a", "02_a_r0.3", "03_a_r0.2", "04_a_r0.1", "05_a_r0.3_pc3", "06_a_subject_matched"]


def load(run: str, split: str) -> pl.DataFrame:
    return pl.read_parquet(SAMP / run / "results" / PANEL_FILE[split]).select(*KEYS, "n", "n_pos", "prec_top5", "code_n_subjects")


def pair(ref: pl.DataFrame, run: str, split: str) -> pl.DataFrame:
    x = load(run, split)
    j = ref.join(x.select(*KEYS, "n_pos", pl.col("prec_top5").alias("run_p5")), on=KEYS, how="inner", suffix="_run")
    assert j.height == ref.height and (j["n_pos"] == j["n_pos_run"]).all(), f"{run}: not the same panel"
    assert j["run_p5"].is_finite().all(), run
    return j


def rel_ci(g: pl.DataFrame, n: int = 1000) -> tuple[float, float, float]:
    c = g.group_by("vocab_index").agg(pl.col("run_p5").sum(), pl.col("prec_top5").sum()).sort("vocab_index")
    a, b = c["run_p5"].to_numpy(), c["prec_top5"].to_numpy()
    idx = np.random.default_rng(0).integers(0, a.size, (n, a.size))
    r = a[idx].sum(1) / b[idx].sum(1) - 1
    return float(a.sum() / b.sum() - 1), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def curve(j: pl.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
        g = j.filter((pl.col("code_n_subjects") > a) & (pl.col("code_n_subjects") <= b))
        x.append(np.sqrt(a * b))
        y.append(g[col].mean())
    return np.array(x), np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="held_out", choices=list(PANEL_FILE))
    split = ap.parse_args().split
    cmap = plt.get_cmap("plasma")
    colors = {c: cmap(0.88 - 0.8 * i / (len(CONFIGS) - 1)) for i, c in enumerate(CONFIGS)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True, sharey="row")
    rows = []
    for k, (n, (ref_name, seeds)) in enumerate(REFS.items()):
        ref = (load(ref_name, split).filter(evaluable() & pl.col("prec_top5").is_finite())
               .with_columns((pl.col("code_n_subjects") / N_TRAIN_SUBJECTS).alias("pp")).with_columns(pbin_expr().alias("pbin")))
        top, bot = axes[0, k], axes[1, k]
        x, base = curve(ref, "prec_top5")
        runs = [("seed", s, s) for s in seeds] + [("grid", c, f"grid/A_N{n}_{c}") for c in CONFIGS]
        runs += [("batch1", b, b) for b in BATCH1] if n == "5M" else []
        for kind, label, run in runs:
            j = pair(ref, run, split)
            for b in PBIN_LABELS:
                g = j.filter(pl.col("pbin") == b)
                d, lo, hi = rel_ci(g)
                rows.append({"N": n, "kind": kind, "run": label, "pbin": b, "tasks": g.height, "ref_prec5": g["prec_top5"].mean(),
                             "run_prec5": g["run_p5"].mean(), "rel_change": d, "lo": lo, "hi": hi})
            if kind == "batch1":
                continue
            _, y = curve(j, "run_p5")
            st = (dict(color="#9a9a9a", lw=1.6, ls="--", label="Reference, other seeds (noise)" if run == seeds[0] else None) if kind == "seed"
                  else dict(color=colors[label], lw=1.6, marker="o", ms=3,
                            label=f"×{label.split('_')[0][1:]}, r={label.split('_r')[1]}% ({CONFIGS[label]}% anchored)"))
            top.plot(x, y, **st)
            bot.plot(x, y / base - 1, **st)
        top.plot(x, base, color=INK, lw=2.2, label="Reference (baseline)")
        bot.axhline(0, color=INK, lw=2.2)
        for ax in (top, bot):
            for v, lab in ((0.01, "1%"), (0.05, "5%"), (0.10, "10%")):
                ax.axvline(v * N_TRAIN_SUBJECTS, color=MUTED, lw=0.8, ls=":")
                ax.text(v * N_TRAIN_SUBJECTS * 1.08, 0.02, lab, transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7)
        top.set_xscale("log")
        top.set_yscale("log")
        style(top, f"N = {n}: precision@5%", "precision@5% (log)" if k == 0 else "")
        style(bot, f"N = {n}: change vs Reference", "relative change in precision@5%" if k == 0 else "", "train subjects with the code (log)")
    axes[0, 0].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    axes[1, 0].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{100 * v:+.0f}%" if abs(v) > 1e-9 else "0%"))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Method A vs the baseline of the same budget ({split} panel; mean over codes and 5 horizons; dotted = patient prevalence)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(h[::-1][:1] + h[:-1], lab[::-1][:1] + lab[:-1], loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(RES / "figures" / f"fig5_method_a_precision_at_5_{split}.png", dpi=140)
    plt.close(fig)

    t = pl.DataFrame(rows)
    t.write_csv(RES / f"method_a_precision_{split}.csv")
    md = [f"# Method A: precision@5% vs the Reference of the same N ({split} panel)", "",
          "Relative change of the mean, [95% CI over codes; does not include training noise, see the seed rows].", "",
          "| N | run | " + " | ".join(PBIN_LABELS) + " |", "|---|---|" + "---|" * len(PBIN_LABELS)]
    for (n, kind, run), g in t.group_by(["N", "kind", "run"], maintain_order=True):
        md.append(f"| {n} | {run}{' (seed)' if kind == 'seed' else ''} | " + " | ".join(
            f"{100 * r['rel_change']:+.1f}% [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]" for r in g.iter_rows(named=True)) + " |")
    (RES / f"method_a_precision_{split}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(t.group_by("N", "pbin", maintain_order=True).agg(pl.col("ref_prec5").first()))


if __name__ == "__main__":
    main()
