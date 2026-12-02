"""Build the results summary of one experiment: ``results/summary.md``, ``summary.json`` and figures.

    python summarize_run.py experiments/sampling/01_rare_event_anchoring

Reads the experiment's ``run.yaml`` and whatever result files exist under ``results/`` (missing
sections are reported as pending, so it can run at any stage), compares against the baseline
experiment named in ``run.yaml``, and writes:

    results/summary.md          human-readable report (config, training, sampling, Table 7, panel)
    results/summary.json        the key numbers, read by compare_runs.py
    results/figures/*.png       training curves, panel AUROC by prevalence band / group / step,
                                Table 7 per-task differences
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_training import curves, plot  # noqa: E402
from runcfg import load_run  # noqa: E402

BANDS = [(100, 500, "100-500"), (500, 2000, "500-2k"), (2000, 10_000, "2k-10k"), (10_000, 10**9, ">=10k")]
BAND_ORDER = {"<100": 0, **{name: i + 1 for i, (_, _, name) in enumerate(BANDS)}}
MIN_POS = 10  # tasks need >= this many positives (and negatives) to enter panel averages


def _band(n):
    for lo, hi, name in BANDS:
        if lo <= n < hi:
            return name
    return "<100"


def training_section(run_dir: Path) -> dict:
    c = curves(run_dir)
    out: dict = {}
    if "tuning" in c:
        s, v = c["tuning"]["step"].to_numpy(), c["tuning"]["v"].to_numpy()
        b = int(np.argmin(v))
        out.update(best_tuning_loss=float(v[b]), best_step=int(s[b]), final_tuning_loss=float(v[-1]))
    if "train" in c:
        out["total_steps"] = int(c["train"]["step"].max())
    log = run_dir / "train.log"
    if log.exists():
        ts = re.findall(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", log.read_text(), flags=re.M)
        if len(ts) >= 2:
            fmt = "%Y-%m-%d %H:%M:%S"
            dt = datetime.strptime(ts[-1], fmt) - datetime.strptime(ts[0], fmt)
            out["wall_hours"] = round(dt.total_seconds() / 3600, 2)
    cfg_fp = run_dir / "resolved_config.yaml"
    if cfg_fp.exists():
        cfg = yaml.safe_load(cfg_fp.read_text())
        m, o, t = cfg["lightning_module"]["model"], cfg["lightning_module"]["optimizer"], cfg["trainer"]
        out["hparams"] = {
            "layers": m["config_overrides"]["num_hidden_layers"], "hidden": m["config_overrides"]["hidden_size"],
            "heads": m["config_overrides"]["num_attention_heads"], "lr": o["lr"], "weight_decay": o["weight_decay"],
            "batch_size": cfg["datamodule"]["batch_size"], "max_epochs": t["max_epochs"], "precision": t["precision"],
            "seed": cfg.get("seed"), "mlp_dropout": m.get("mlp_dropout", 0.0),
            "task_labels_dir": cfg["datamodule"]["config"]["task_labels_dir"],
        }
    return out


def table7_section(run_dir: Path, base_dir: Path | None) -> tuple[dict, pl.DataFrame | None]:
    fp = next(iter(sorted(run_dir.glob("eval_table7*/comparison_vs_paper.csv"))), None)
    if fp is None:
        return {}, None
    d = pl.read_csv(fp).select("task", "our_auroc", "our_ci_lo", "our_ci_hi", "paper_auroc_everyquery", "n_positive")
    out = {"cohort_dir": fp.parent.name, "mean_auroc": float(d["our_auroc"].mean()),
           "paper_mean_auroc": float(d["paper_auroc_everyquery"].mean()), "n_tasks": d.height}
    if base_dir is not None:
        bfp = base_dir / fp.parent.name / "comparison_vs_paper.csv"
        if bfp.exists():
            b = pl.read_csv(bfp).select("task", pl.col("our_auroc").alias("base_auroc"))
            d = d.join(b, on="task", how="left").with_columns((pl.col("our_auroc") - pl.col("base_auroc")).alias("delta"))
            out.update(baseline_mean_auroc=float(d["base_auroc"].mean()), mean_delta=float(d["delta"].mean()),
                       n_better=int((d["delta"] > 0).sum()), n_worse=int((d["delta"] < 0).sum()))
    return out, d


def panel_table(df: pl.DataFrame, base: pl.DataFrame | None, groups: pl.DataFrame | None) -> pl.DataFrame:
    keep = ["horizon_days", "vocab_index", "code", "code_n_subjects", "n_pos", "n", "auroc", "auprc", "prec_top1",
            "prec_top5", "brier"] + (["brier_corrected"] if "brier_corrected" in df.columns else [])
    d = df.select(keep)
    if base is not None:
        d = d.join(base.select("horizon_days", "vocab_index", *[pl.col(c).alias(f"base_{c}") for c in
                                                                ("auroc", "auprc", "prec_top5", "brier")]),
                   on=["horizon_days", "vocab_index"], how="left")
    if groups is not None:
        d = d.join(groups.select("code", "group"), on="code", how="left")
    d = d.with_columns(pl.col("group").fill_null("other") if "group" in d.columns else pl.lit("other").alias("group"))
    return d.with_columns(
        pl.col("code_n_subjects").map_elements(_band, return_dtype=pl.Utf8).alias("band"),
        ((pl.col("n_pos") >= MIN_POS) & (pl.col("n") - pl.col("n_pos") >= MIN_POS)).alias("evaluable"),
    )


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean(a) - mean(b) with a percentile bootstrap CI over codes."""
    rng = np.random.default_rng(seed)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(a.mean() - b.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def panel_section(t: pl.DataFrame) -> dict:
    e = t.filter(pl.col("evaluable"))
    out: dict = {"n_evaluable_tasks": e.height}
    agg = [pl.len().alias("tasks"), pl.col("auroc").mean().alias("auroc"), pl.col("prec_top5").mean().alias("prec_top5")]
    if "base_auroc" in e.columns:
        e = e.with_columns((pl.col("auroc") - pl.col("base_auroc")).alias("d_auroc"),
                           (pl.col("prec_top5") - pl.col("base_prec_top5")).alias("d_prec_top5"))
        agg += [pl.col("base_auroc").mean().alias("base_auroc"), pl.col("d_auroc").mean().alias("d_auroc"),
                pl.col("d_prec_top5").mean().alias("d_prec_top5")]
    border = pl.col("band").replace_strict(BAND_ORDER, return_dtype=pl.Int32)
    by_band = e.group_by("band").agg(agg).sort(border)
    out["by_band"] = by_band.to_dicts()
    out["by_band_horizon"] = e.group_by("band", "horizon_days").agg(agg).sort(border, "horizon_days").to_dicts()
    if "d_auroc" in e.columns and (e["group"] == "target").any():
        out["by_group"] = e.group_by("group", "band").agg(agg).sort("group", border).to_dicts()
        tgt = e.filter(pl.col("group") == "target")["d_auroc"].to_numpy()
        ctl = e.filter(pl.col("group") == "control")["d_auroc"].to_numpy()
        did, lo, hi = bootstrap_diff(tgt, ctl)
        out["did_target_minus_control"] = {"d_auroc_target": float(tgt.mean()), "d_auroc_control": float(ctl.mean()),
                                           "did": did, "ci95": [lo, hi], "n_target_tasks": len(tgt),
                                           "n_control_tasks": len(ctl)}
        com = e.filter(pl.col("band") == ">=10k")["d_auroc"].to_numpy()
        out["common_codes_d_auroc"] = float(com.mean()) if len(com) else None
    return out


def fig_panel(t: pl.DataFrame, fig_dir: Path) -> list[str]:
    figs = []
    e = t.filter(pl.col("evaluable"))
    if "base_auroc" not in e.columns:
        return figs
    e = e.with_columns((pl.col("auroc") - pl.col("base_auroc")).alias("d"))
    order = [b for _, _, b in BANDS]
    groups = [g for g in ("target", "control", "other") if (e["group"] == g).any()]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / len(groups)
    for gi, g in enumerate(groups):
        m, lo, hi = [], [], []
        for b in order:
            x = e.filter((pl.col("group") == g) & (pl.col("band") == b))["d"].to_numpy()
            if len(x):
                bs = [np.random.default_rng(i).choice(x, len(x)).mean() for i in range(300)]
                m.append(x.mean()); lo.append(x.mean() - np.quantile(bs, 0.025)); hi.append(np.quantile(bs, 0.975) - x.mean())
            else:
                m.append(np.nan); lo.append(0); hi.append(0)
        ax.bar(np.arange(len(order)) + gi * w, m, w, yerr=[lo, hi], capsize=3, label=g)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(order)) + w * (len(groups) - 1) / 2, order)
    ax.set(xlabel="code prevalence band (train subjects)", ylabel="mean ΔAUROC vs baseline",
           title="All-vocabulary panel: AUROC change by prevalence band (95% CI over tasks)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fp = fig_dir / "panel_delta_auroc_by_band.png"; fig.savefig(fp, dpi=130); plt.close(fig)
    figs.append(fp.name)

    fig, axes = plt.subplots(1, len(order), figsize=(16, 3.8), sharey=True)
    for ax, b in zip(axes, order, strict=True):
        for g in groups:
            x = e.filter((pl.col("group") == g) & (pl.col("band") == b)).group_by("horizon_days").agg(pl.col("d").mean()).sort("horizon_days")
            if x.height:
                ax.plot(x["horizon_days"], x["d"], "o-", label=g)
        ax.axhline(0, color="k", lw=0.8); ax.set_xscale("log"); ax.set_title(f"band {b}"); ax.set_xlabel("horizon (days)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean ΔAUROC")
    handles = {lab: h for ax in axes for h, lab in zip(*ax.get_legend_handles_labels(), strict=True)}
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="upper right", fontsize=8)
    fig.tight_layout(); fp = fig_dir / "panel_delta_auroc_by_horizon.png"; fig.savefig(fp, dpi=130); plt.close(fig)
    figs.append(fp.name)
    return figs


def fig_steps(results: Path, groups: pl.DataFrame | None, fig_dir: Path) -> tuple[list[str], list[dict]]:
    fps = sorted(results.glob("panel_steps/*.parquet"), key=lambda p: int(re.search(r"step=(\d+)", p.name).group(1)))
    if not fps:
        return [], []
    rows = []
    for fp in fps:
        step = int(re.search(r"step=(\d+)", fp.name).group(1))
        t = panel_table(pl.read_parquet(fp), None, groups).filter(pl.col("evaluable"))
        for (g, b), x in t.group_by("group", "band"):
            rows.append({"step": step, "group": g, "band": b, "auroc": float(x["auroc"].mean())})
    df = pl.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (g, b), x in df.sort("step").group_by("group", "band", maintain_order=True):
        if b == "<100":
            continue
        ax.plot(x["step"], x["auroc"], "o-" if g == "target" else "s--", ms=3, label=f"{g} {b}")
    ax.set(xlabel="optimizer step", ylabel="mean panel AUROC (subset)", title="Panel AUROC along training")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fp = fig_dir / "panel_auroc_by_step.png"; fig.savefig(fp, dpi=130); plt.close(fig)
    return [fp.name], df.to_dicts()


def fig_table7(d: pl.DataFrame, fig_dir: Path) -> list[str]:
    if d is None or "delta" not in d.columns:
        return []
    d = d.sort("delta")
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(d["task"], d["delta"], color=["#d1495b" if x < 0 else "#2a6fdb" for x in d["delta"]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="ΔAUROC vs baseline", title="Table 7 tasks (ICU 24h): change vs baseline")
    ax.tick_params(axis="y", labelsize=6); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fp = fig_dir / "table7_delta_auroc.png"; fig.savefig(fp, dpi=130); plt.close(fig)
    return [fp.name]


def fmt(x, nd=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> None:
    exp = Path(sys.argv[1]).resolve()
    run = load_run(exp)
    res = exp / "results"
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    base = load_run(exp.parent / run["baseline"]) if run.get("baseline") else None
    run_dir = run.get("run_dir_resolved")
    base_run_dir = base.get("run_dir_resolved") if base else None
    S: dict = {"id": run["id"], "title": run["title"], "kind": run["kind"], "run_dir": str(run_dir) if run_dir else None,
               "baseline": run.get("baseline"), "generated": datetime.now().isoformat(timespec="seconds")}
    md = [f"# {run['title']}", "", f"`{run['id']}` · generated {S['generated']}", "", run.get("description", "").strip(), ""]
    figs: list[str] = []

    groups = pl.read_parquet(res / "anchor_code_groups.parquet") if (res / "anchor_code_groups.parquet").exists() else None

    # Training
    md += ["## Training", ""]
    if run_dir and Path(run_dir).exists():
        S["training"] = training_section(Path(run_dir))
        runs = {run["id"]: Path(run_dir)}
        if base_run_dir:
            runs = {run["baseline"]: Path(base_run_dir), **runs}
            S["training"]["baseline"] = {k: v for k, v in training_section(Path(base_run_dir)).items() if k != "hparams"}
        plot(runs, fig_dir)
        figs.append("training_curves.png")
        tr = S["training"]
        md += [f"- steps: {tr.get('total_steps')} · wall time: {tr.get('wall_hours')} h",
               f"- best tuning loss {fmt(tr.get('best_tuning_loss'), 5)} at step {tr.get('best_step')} (final {fmt(tr.get('final_tuning_loss'), 5)})"]
        if "baseline" in tr:
            md.append(f"- baseline: best tuning loss {fmt(tr['baseline'].get('best_tuning_loss'), 5)} at step {tr['baseline'].get('best_step')}")
        if "hparams" in tr:
            md.append(f"- hyper-parameters: `{json.dumps(tr['hparams'])}`")
        md += ["", "Tuning loss is measured on the natural tuning split; a re-sampled model's loss there also reflects its "
               "shifted priors, so compare curve *shapes* rather than absolute levels across sampling methods.", "",
               "![training](figures/training_curves.png)", ""]
    else:
        md += ["_pending: no training run yet_", ""]

    # Sampling diagnostics
    md += ["## Realized training distribution", ""]
    rs = res / "realized_train.summary.json"
    if rs.exists():
        S["realized"] = json.loads(rs.read_text())
        brs = exp.parent / run["baseline"] / "results" / "realized_train.summary.json" if base else None
        b_real = json.loads(brs.read_text()) if brs is not None and brs.exists() else None
        md += ["| prevalence band | ≤7d windows | 7–90d | >90d | to end of record | baseline ≤7d | baseline 7–90d |", "|---|---|---|---|---|---|---|"]
        for band, v in S["realized"]["median_pos_windows_by_band"].items():
            bv = (b_real or {}).get("median_pos_windows_by_band", {}).get(band, {})
            md.append(f"| {band} | {v['finite_le7d']:.0f} | {v['finite_7_90d']:.0f} | {v['finite_gt90d']:.0f} | {v['event_end']:.0f} | "
                      f"{fmt(bv.get('finite_le7d'), 0)} | {fmt(bv.get('finite_7_90d'), 0)} |")
        md += ["", "(median positive windows per code, all codes of the band)", ""]
        ex = S["realized"]["exposure_contexts_per_subject"]
        md.append(f"- contexts per subject: mean {ex['mean']:.1f}, p99 {ex['p99']:.0f}, max {ex['max']}")
        bm = (b_real or {}).get("mean_positives_per_window")
        md.append(f"- positive codes per window (case-mix density): {S['realized']['mean_positives_per_window']:.1f}"
                  + (f" (baseline {bm:.1f})" if bm else ""))
        if "anchor_check" in S["realized"]:
            ac = S["realized"]["anchor_check"]
            md.append(f"- anchor check: {ac['frac_inside_anchor_window']:.1%} of anchors inside their window; "
                      f"positive label given inside = {ac['frac_positive_given_inside']:.3f}")
        md.append("")
    else:
        md += ["_pending_", ""]
    sr = res / "sampling_report.json"
    if sr.exists():
        S["sampling_report"] = rep = json.loads(sr.read_text())
        md += ["### Sampling strategies", "", f"- strategies: `{json.dumps(rep.get('strategies'))}`",
               f"- distinct subjects: {rep.get('distinct_subjects'):,}; contexts per subject: {rep.get('contexts_per_subject')}", ""]
    an = res / "anchoring_summary.json"
    a = (S.get("sampling_report") or {}).get("anchoring") or (json.loads(an.read_text()) if an.exists() else None)
    if a:
        S["anchoring"] = a
        md += ["### Anchoring", "",
               f"- {a.get('n_anchored_ok', 0):,} anchored contexts ({a.get('realized_anchor_rate', 0):.1%}); "
               f"{a['n_target_codes']} target codes, {a['n_control_codes']} control codes; "
               f"fallbacks {a.get('n_fallback_to_reference', 0):,}; targets at cap {a['n_targets_at_cap']}",
               f"- lookback from prediction time to the anchor event (days): " + ", ".join(f"q{float(k):.0%} {v:.1f}" for k, v in (a.get('lookback_days_quantiles') or {}).items()),
               f"- anchored contexts per (subject, code): {a.get('anchors_per_subject_code')}", ""]

    # Table 7
    md += ["## Table 7 (38 ICU tasks)", ""]
    t7, t7df = table7_section(Path(run_dir), Path(base_run_dir) if base_run_dir else None) if run_dir else ({}, None)
    if t7:
        S["table7"] = t7
        md += [f"- mean AUROC {t7['mean_auroc']:.4f} (baseline {fmt(t7.get('baseline_mean_auroc'))}, paper {t7['paper_mean_auroc']:.4f}); "
               f"Δ = {fmt(t7.get('mean_delta'))}; better on {t7.get('n_better', '–')}, worse on {t7.get('n_worse', '–')} tasks", ""]
        f7 = fig_table7(t7df, fig_dir)
        figs += f7
        if t7df is not None:
            t7df.write_csv(res / "table7_tasks.csv")
        if f7:
            md += ["![table7](figures/table7_delta_auroc.png)", ""]
    else:
        md += ["_pending_", ""]

    # Panel
    md += ["## All-vocabulary panel (held-out, natural distribution)", ""]
    pfp = res / "panel_metrics.parquet"
    bfp = exp.parent / run["baseline"] / "results" / "panel_metrics.parquet" if base else None
    if pfp.exists():
        t = panel_table(pl.read_parquet(pfp), pl.read_parquet(bfp) if bfp is not None and bfp.exists() else None, groups)
        S["panel"] = p = panel_section(t)
        md += [f"Tasks = (code, horizon) with ≥{MIN_POS} positives and negatives: {p['n_evaluable_tasks']:,}.", "",
               "| band | tasks | AUROC | baseline | ΔAUROC | Δprec@5% |", "|---|---|---|---|---|---|"]
        for r in p["by_band"]:
            md.append(f"| {r['band']} | {r['tasks']} | {fmt(r['auroc'])} | {fmt(r.get('base_auroc'))} | {fmt(r.get('d_auroc'))} | {fmt(r.get('d_prec_top5'))} |")
        if "did_target_minus_control" in p:
            d = p["did_target_minus_control"]
            md += ["", f"**Target vs control (H1):** ΔAUROC target {d['d_auroc_target']:+.4f}, control {d['d_auroc_control']:+.4f}; "
                   f"difference {d['did']:+.4f} (95% CI {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}); "
                   f"common codes (≥10k) ΔAUROC {fmt(p.get('common_codes_d_auroc'))}."]
        md.append("")
        f = fig_panel(t, fig_dir)
        figs += f
        md += [f"![{x}](figures/{x})" for x in f] + [""]
        t.write_parquet(res / "panel_tasks_joined.parquet")
    else:
        md += ["_pending_", ""]
    f, steps = fig_steps(res, groups, fig_dir)
    if f:
        S["panel_by_step"] = steps
        figs += f
        md += ["### Along training", "", "![steps](figures/panel_auroc_by_step.png)", ""]

    S["figures"] = figs
    (res / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    (res / "summary.md").write_text("\n".join(md))
    print(f"wrote {res / 'summary.md'}")


if __name__ == "__main__":
    main()
