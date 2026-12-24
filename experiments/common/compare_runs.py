"""Compare every experiment that has a ``results/summary.json``.

    python compare_runs.py            # scans experiments/*/*/results/summary.json

Writes ``experiments/comparison/comparison.md``, ``comparison.csv`` and figures: training curves of
all runs on shared axes, and the headline metrics side by side.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_training import plot  # noqa: E402

EXP = Path(__file__).resolve().parents[1]


def row(s: dict) -> dict:
    tr, t7, p = s.get("training", {}), s.get("table7", {}), s.get("panel", {})
    bands = {r["band"]: r for r in p.get("by_band", [])}
    did = p.get("did_target_minus_control", {})
    out = {
        "id": s["id"], "kind": s["kind"], "title": s["title"],
        "steps": tr.get("total_steps"), "best_tuning_loss": tr.get("best_tuning_loss"), "best_step": tr.get("best_step"),
        "table7_mean_auroc": t7.get("mean_auroc"), "table7_delta_vs_baseline": t7.get("mean_delta"),
        "did_target_minus_control": did.get("did"),
        "did_ci_lo": (did.get("ci95") or [None, None])[0], "did_ci_hi": (did.get("ci95") or [None, None])[1],
    }
    for b in ("100-500", "500-2k", "2k-10k", ">=10k"):
        out[f"panel_auroc_{b}"] = bands.get(b, {}).get("auroc")
        out[f"panel_dauroc_{b}"] = bands.get(b, {}).get("d_auroc")
    return out


def main() -> None:
    sums = [json.loads(fp.read_text()) for fp in sorted(EXP.glob("*/*/results/summary.json"))]
    if not sums:
        print("no summaries yet")
        return
    out = EXP / "comparison"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame([row(s) for s in sums])
    df.write_csv(out / "comparison.csv")
    runs = {s["id"]: Path(s["run_dir"]) for s in sums if s.get("run_dir") and Path(s["run_dir"]).exists()}
    if runs:
        plot(runs, out / "figures")

    cols = ["table7_mean_auroc", "panel_auroc_100-500", "panel_auroc_500-2k", "panel_auroc_2k-10k", "panel_auroc_>=10k"]
    fig, axes = plt.subplots(1, len(cols), figsize=(18, 3.6))
    for ax, c in zip(axes, cols, strict=True):
        v = df[c].to_list()
        ax.bar(range(df.height), [np.nan if x is None else x for x in v], color="#2a6fdb")
        ax.set_xticks(range(df.height), df["id"].to_list(), rotation=30, ha="right", fontsize=7)
        vals = [x for x in v if x is not None]
        if vals:
            ax.set_ylim(min(vals) - 0.02, max(vals) + 0.01)
        ax.set_title(c, fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "headline_metrics.png", dpi=130); plt.close(fig)

    def f(x, nd=4):
        return "–" if x is None else f"{x:.{nd}f}"

    md = ["# Comparison of experiments", "",
          "> **הערה:** ריצות 01–09 הן ריצות בדיקה מלפני התוכנית המקורית (2–8.12.2026), ואינן חלק מהגריד של 27 הקונפיגורציות.", "",
          "| run | kind | best tuning loss | Table 7 AUROC | Δ vs baseline | panel AUROC 100–500 | 500–2k | 2k–10k | ≥10k | target−control ΔAUROC (95% CI) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.iter_rows(named=True):
        ci = f"{f(r['did_target_minus_control'])} ({f(r['did_ci_lo'])}, {f(r['did_ci_hi'])})" if r["did_target_minus_control"] is not None else "–"
        md.append(f"| {r['id']} | {r['kind']} | {f(r['best_tuning_loss'], 5)} | {f(r['table7_mean_auroc'])} | {f(r['table7_delta_vs_baseline'])} | "
                  f"{f(r['panel_auroc_100-500'])} | {f(r['panel_auroc_500-2k'])} | {f(r['panel_auroc_2k-10k'])} | {f(r['panel_auroc_>=10k'])} | {ci} |")
    md += ["", "![training curves](figures/training_curves.png)", "", "![headline](figures/headline_metrics.png)", "",
           "Each run's own report: `experiments/<kind>/<id>/results/summary.md`."]
    (out / "comparison.md").write_text("\n".join(md))
    print(f"wrote {out / 'comparison.md'}")


if __name__ == "__main__":
    main()
