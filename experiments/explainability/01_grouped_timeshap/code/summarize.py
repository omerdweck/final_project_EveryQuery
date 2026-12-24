"""Cohort-level summary of a grouped-TimeSHAP run: what drives each of the 20 panel codes.

Reads results/attr/<name> (and <name>_s2 for model-seed agreement) plus results/validation/, and writes
results/summary.json, results/summary.md, results/summary/*.csv and results/figures/*.png.

Every number is for the context's primary code (the code it was sampled for), on its own
explanation; "positive" = the code occurred within the 30-day horizon.

    python code/summarize.py [--name main]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

import players as pls

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"

# reference palette (dataviz skill, light mode)
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SEQ = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]  # recent (dark) -> old (light)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#b0b0b0"

TIME_BUCKETS = [("0h (last hour)", 0, 0), ("1-6h", 1, 6), ("7-24h", 7, 24), ("1-3 days", 25, 72),
                ("3-30 days", 73, 720), (">30 days", 721, 10**9)]
GROUPS = [("rare", "weak"), ("rare", "strong"), ("common", "weak"), ("common", "strong")]
MAIN_CATS = ["LAB", "MEDICATION", "INFUSION", "DIAGNOSIS", "ADT", "DEMOGRAPHICS"]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def load(name: str):
    d = RES / "attr" / name
    cfg = json.loads((d / "config.json").read_text())
    ctx = pl.read_parquet(d / "contexts_*.parquet")
    codes = cfg["target_codes"]
    tgt = pl.read_parquet(RES / "target_codes.parquet")
    pos = {c: i for i, c in enumerate(codes)}
    ctx = ctx.with_columns(
        pl.struct("labels", "primary_vocab_index").map_elements(
            lambda s: bool(s["labels"][pos[s["primary_vocab_index"]]]), return_dtype=pl.Boolean).alias("y"),
        pl.struct("f_full", "primary_vocab_index").map_elements(
            lambda s: float(s["f_full"][pos[s["primary_vocab_index"]]]), return_dtype=pl.Float64).alias("logit_full"),
        pl.struct("f_empty", "primary_vocab_index").map_elements(
            lambda s: float(s["f_empty"][pos[s["primary_vocab_index"]]]), return_dtype=pl.Float64).alias("logit_empty"),
    ).select("context_id", pl.col("primary_vocab_index").alias("code_vocab_index"), "y", "logit_full", "logit_empty")
    ctx = ctx.join(tgt.select(pl.col("vocab_index").alias("code_vocab_index"), "code", "group", "strength", "auroc"),
                   on="code_vocab_index")
    attr = (pl.scan_parquet(d / "attributions_*.parquet")
            .join(ctx.lazy().select("context_id", "code_vocab_index"), on=["context_id", "code_vocab_index"])
            .collect())
    return cfg, ctx, attr


def bucket(h: pl.Expr) -> pl.Expr:
    e = pl.when(h.is_null()).then(pl.lit("demographics"))
    for name, lo, hi in TIME_BUCKETS:
        e = e.when(h.is_between(lo, hi)).then(pl.lit(name))
    return e.otherwise(pl.lit("demographics"))


def category(name: pl.Expr) -> pl.Expr:
    first = name.str.split("//").list.first()
    return (pl.when(name.str.starts_with("ADT")).then(pl.lit("ADT"))
            .when(first.is_in(MAIN_CATS)).then(first).otherwise(pl.lit("other (vitals, OMR, ...)")))


def time_profile(attr, ctx):
    ev = (attr.filter(pl.col("level") == "event")
          .with_columns(pl.when(pl.col("kind") == "static").then(None).otherwise(pl.col("hours_before_last"))
                        .alias("h"))
          .with_columns(bucket(pl.col("h")).alias("bucket"), pl.col("phi").abs().alias("a"))
          .join(ctx.select("context_id", "group", "strength", "y"), on="context_id"))
    per_ctx = ev.group_by("context_id", "group", "strength", "y", "bucket").agg(pl.col("a").sum())
    tot = per_ctx.group_by("context_id").agg(pl.col("a").sum().alias("tot"))
    sh = per_ctx.join(tot, on="context_id").with_columns((pl.col("a") / pl.col("tot")).alias("share"))
    # mean over contexts of each bucket's share (0 when absent)
    full = (sh.select("context_id", "group", "strength", "y").unique()
            .join(pl.DataFrame({"bucket": [b[0] for b in TIME_BUCKETS] + ["demographics"]}), how="cross")
            .join(sh.select("context_id", "bucket", "share"), on=["context_id", "bucket"], how="left")
            .fill_null(0.0))
    tok = (ev.group_by("context_id", "bucket").agg(pl.col("n_tokens").sum())
           .with_columns((pl.col("n_tokens") / pl.col("n_tokens").sum().over("context_id")).alias("tok")))
    full = (full.join(tok.select("context_id", "bucket", "tok"), on=["context_id", "bucket"], how="left")
            .fill_null(0.0))
    return full.group_by("group", "strength", "bucket").agg(pl.col("share").mean(), pl.col("tok").mean().alias("token_share"),
                                                            pl.len().alias("n"))


def category_share(attr, ctx):
    ft = (attr.filter(pl.col("level") == "feature")
          .with_columns(category(pl.col("player_name")).alias("cat"), pl.col("phi").abs().alias("a"))
          .join(ctx.select("context_id", "group", "strength"), on="context_id"))
    per = ft.group_by("context_id", "group", "strength", "cat").agg(pl.col("a").sum())
    tot = per.group_by("context_id").agg(pl.col("a").sum().alias("tot"))
    sh = per.join(tot, on="context_id").with_columns((pl.col("a") / pl.col("tot")).alias("share"))
    cats = sh["cat"].unique().to_list()
    full = (sh.select("context_id", "group", "strength").unique()
            .join(pl.DataFrame({"cat": cats}), how="cross")
            .join(sh.select("context_id", "cat", "share"), on=["context_id", "cat"], how="left").fill_null(0.0))
    tok = (ft.group_by("context_id", "cat").agg(pl.col("n_tokens").sum())
           .with_columns((pl.col("n_tokens") / pl.col("n_tokens").sum().over("context_id")).alias("tok")))
    tokfull = (full.select("context_id", "cat").join(tok.select("context_id", "cat", "tok"), on=["context_id", "cat"],
                                                    how="left").fill_null(0.0))
    full = full.join(tokfull, on=["context_id", "cat"])
    return full.group_by("group", "strength", "cat").agg(pl.col("share").mean(), pl.col("tok").mean().alias("token_share"))


def top_features(attr, ctx, k=3):
    ft = (attr.filter(pl.col("level") == "feature")
          .join(ctx.filter(pl.col("y")).select("context_id", "code", "group", "strength"), on="context_id"))
    n = ft.group_by("code").agg(pl.col("context_id").n_unique().alias("n_ctx"))
    g = (ft.group_by("code", "group", "strength", "player_name")
         .agg(pl.col("phi").abs().sum().alias("sum_abs"), pl.col("phi").sum().alias("sum_phi"),
              pl.len().alias("n_present"))
         .join(n, on="code")
         .with_columns((pl.col("sum_abs") / pl.col("n_ctx")).alias("mean_abs_phi"),
                       (pl.col("sum_phi") / pl.col("n_ctx")).alias("mean_phi"),
                       (pl.col("n_present") / pl.col("n_ctx")).alias("present_in"))
         .sort("code", "mean_abs_phi", descending=[False, True]))
    return g.group_by("code", maintain_order=True).head(k).drop("sum_abs", "sum_phi")


def self_reference(attr, ctx):
    """Among positives: is the target's own clinical group in the history, and is it the top driver?"""
    pos = ctx.filter(pl.col("y")).with_columns(
        pl.col("code").map_elements(lambda c: pls.feature_key(c, "fine"), return_dtype=pl.String).alias("own"))
    ft = attr.filter(pl.col("level") == "feature").join(pos.select("context_id", "own"), on="context_id")
    ranked = ft.with_columns(pl.col("phi").abs().rank("ordinal", descending=True).over("context_id").alias("rank"))
    own = ranked.filter(pl.col("player_name") == pl.col("own")).select("context_id", "rank", "phi")
    r = pos.select("context_id", "code", "group", "strength").join(own, on="context_id", how="left")
    return (r.group_by("group", "strength").agg(
        pl.len().alias("n_pos"),
        pl.col("rank").is_not_null().mean().alias("own_group_in_history"),
        (pl.col("rank") == 1).fill_null(False).mean().alias("own_group_is_top1"),
        pl.col("phi").filter(pl.col("rank").is_not_null()).mean().alias("own_group_mean_phi"))
        .sort("group", "strength"), r)


def seed_agreement(name, ctx):
    other = RES / "attr" / f"{name}_s2"
    if not other.exists():
        return None
    keys = ctx.select("context_id", "code_vocab_index")
    out = {}
    for lvl in ("event", "feature"):
        def ld(n):
            return (pl.scan_parquet(RES / "attr" / n / "attributions_*.parquet")
                    .filter(pl.col("level") == lvl).select("context_id", "code_vocab_index", "player_name", "phi")
                    .join(keys.lazy(), on=["context_id", "code_vocab_index"]).collect())
        j = ld(name).join(ld(f"{name}_s2"), on=["context_id", "code_vocab_index", "player_name"], suffix="_s2")
        r, t = [], []
        for _, g in j.group_by("context_id"):
            if g.height < 6:
                continue
            a, b = g["phi"].to_numpy(), g["phi_s2"].to_numpy()
            r.append(spearmanr(a, b).statistic)
            t.append(len(set(np.argsort(-np.abs(a))[:5]) & set(np.argsort(-np.abs(b))[:5])) / 5)
        out[lvl] = {"spearman": float(np.nanmean(r)), "top5_overlap": float(np.mean(t)), "n_contexts": len(r)}
    return out


def validation(name):
    v = RES / "validation"
    out = {}
    p = v / f"{name}_deletion.parquet"
    if p.exists():
        d = pl.read_parquet(p).with_columns(
            pl.when(pl.col("order") == "attribution").then(pl.lit("attribution")).otherwise(pl.lit("random")).alias("k"))
        s = (d.group_by("context_id", "k").agg(pl.col("auc_drop").mean())
             .pivot(on="k", index="context_id", values="auc_drop"))
        out["deletion"] = {"n_contexts": s.height, "auc_drop_attribution": float(s["attribution"].mean()),
                           "auc_drop_random": float(s["random"].mean()),
                           "share_better_than_random": float((s["attribution"] > s["random"]).mean())}
        # mean curve on a common grid (fraction of players removed)
        grid = np.linspace(0, 1, 11)
        curves = {}
        for k in ("attribution", "random"):
            cs = [np.interp(grid, np.linspace(0, 1, len(c)), np.array(c[0]) - np.array(c))
                  for c in d.filter(pl.col("k") == k)["curve"].to_list()]
            curves[k] = np.mean(cs, axis=0).tolist()
        out["deletion"]["curve_grid"] = grid.tolist()
        out["deletion"]["curves"] = curves
    p = v / f"{name}_randomize.detail.parquet"
    if p.exists():
        d = pl.read_parquet(p)
        s = d.group_by("stage", maintain_order=True).agg(
            pl.col("spearman").fill_nan(None).mean(), pl.col("top5_overlap").mean(), pl.len().alias("n"))
        out["randomization"] = s.to_dicts()
    return out


def fig_time(tp, path):
    names = [b[0] for b in TIME_BUCKETS] + ["demographics"]
    colors = SEQ + [NEUTRAL]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    labels = []
    for i, (g, s) in enumerate(GROUPS):
        left = 0.0
        sub = {r["bucket"]: r["share"] for r in tp.filter((pl.col("group") == g) & (pl.col("strength") == s)).to_dicts()}
        for b, c in zip(names, colors):
            w = sub.get(b, 0.0)
            ax.barh(i, w, left=left, color=c, edgecolor=SURF, linewidth=2, height=0.62, label=b if i == 0 else None)
            if w >= 0.07:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8,
                        color=SURF if names.index(b) < 3 else INK)
            left += w
        labels.append(f"{g} / {s}")
    ax.set_yticks(range(len(GROUPS)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of total |attribution| (mean over contexts)")
    ax.set_title("When did the events that drive the prediction happen?", loc="left", fontsize=11)
    style(ax)
    ax.legend(ncol=7, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), labelcolor=INK2,
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_category(cs, path):
    order = ["LAB", "MEDICATION", "INFUSION", "DIAGNOSIS", "ADT", "DEMOGRAPHICS", "other (vitals, OMR, ...)"]
    colors = CAT[:6] + [NEUTRAL]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    labels = []
    for i, (g, s) in enumerate(GROUPS):
        left = 0.0
        sub = {r["cat"]: r["share"] for r in cs.filter((pl.col("group") == g) & (pl.col("strength") == s)).to_dicts()}
        for c, col in zip(order, colors):
            w = sub.get(c, 0.0)
            ax.barh(i, w, left=left, color=col, edgecolor=SURF, linewidth=2, height=0.62, label=c if i == 0 else None)
            if w >= 0.07:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color=INK)
            left += w
        labels.append(f"{g} / {s}")
    ax.set_yticks(range(len(GROUPS)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of total |attribution| (mean over contexts)")
    ax.set_title("Which kind of data drives the prediction?", loc="left", fontsize=11)
    style(ax)
    ax.legend(ncol=7, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), labelcolor=INK2,
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_validation(val, seeds, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    ax = axes[0]
    dl = val.get("deletion")
    if dl:
        g = np.array(dl["curve_grid"])
        for k, col, ls in (("attribution", CAT[0], "-"), ("random", NEUTRAL, "--")):
            y = np.array(dl["curves"][k])
            ax.plot(g, y, color=col, lw=2, ls=ls)
            i = 5
            ax.text(g[i] + (-0.03 if k == "attribution" else 0.03), y[i] + (0.12 if k == "attribution" else -0.05),
                    "most important first" if k == "attribution" else "random order (mean of 10)",
                    color=INK2, fontsize=8, ha="right" if k == "attribution" else "left",
                    va="bottom" if k == "attribution" else "top")
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("event players removed")
        ax.set_ylabel("drop in logit of the code")
        ax.set_title(f"Deletion: attribution order beats random in "
                     f"{dl['share_better_than_random']:.0%} of {dl['n_contexts']} contexts", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        style(ax)
    ax = axes[1]
    rz = val.get("randomization")
    if rz:
        xs = np.arange(len(rz))
        ys = [r["spearman"] for r in rz]
        ax.plot(xs, ys, color=CAT[0], lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
        if seeds:
            ax.axhline(seeds["event"]["spearman"], color=CAT[1], lw=1.5, ls=":")
            ax.text(len(rz) - 1, seeds["event"]["spearman"] + 0.03, "second training seed", color=INK2,
                    fontsize=8, ha="right")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xticks(xs, ["trained"] + [f"top {i}" for i in range(1, len(rz))], fontsize=8)
        ax.set_xlabel("layers re-initialised (from the top)")
        ax.set_ylabel("Spearman vs trained explanation")
        ax.set_ylim(-0.2, 1.05)
        ax.set_title("Model randomization: the explanation decays to chance", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    a = ap.parse_args()
    cfg, ctx, attr = load(a.name)
    (RES / "summary").mkdir(exist_ok=True)
    (RES / "figures").mkdir(exist_ok=True)

    tp = time_profile(attr, ctx)
    cs = category_share(attr, ctx)
    tf = top_features(attr, ctx)
    sr, sr_rows = self_reference(attr, ctx)
    seeds = seed_agreement(a.name, ctx)
    val = validation(a.name)
    tp.write_csv(RES / "summary" / "time_profile.csv")
    cs.write_csv(RES / "summary" / "category_share.csv")
    tf.write_csv(RES / "summary" / "top_features_by_code.csv")
    sr.write_csv(RES / "summary" / "self_reference.csv")
    fig_time(tp, RES / "figures" / "time_profile.png")
    fig_category(cs, RES / "figures" / "category_share.png")
    fig_validation(val, seeds, RES / "figures" / "validation.png")

    eff = pl.read_parquet(RES / "attr" / a.name / "contexts_*.parquet")
    run = {"n_contexts": ctx.height, "n_positive": int(ctx["y"].sum()), "n_codes": ctx["code"].n_unique(),
           "n_coalitions": cfg["n_coalitions"], "feature_level": cfg["feature_level"],
           "gpu_hours": float(eff["seconds"].sum() / 3600),
           "efficiency_err_median": float(eff["efficiency_err"].median()),
           "efficiency_err_max": float(eff["efficiency_err"].max()),
           "players_median": {k: float(eff[f"n_{k}_players"].median()) for k in ("event", "feature", "cell")}}
    recent = (tp.filter(pl.col("bucket").is_in(["0h (last hour)", "1-6h", "7-24h"]))
              .group_by("group", "strength").agg(pl.col("share").sum().alias("last_24h")).sort("group", "strength"))
    summary = {"id": "01_grouped_timeshap", "kind": "explainability",
               "title": "Explainability method 1: grouped TimeSHAP (REF_N10M)",
               "run_dir": cfg["run_dir"], "generated": dt.datetime.now().isoformat(timespec="seconds"),
               "run": run, "validation": {k: ({kk: vv for kk, vv in v.items() if kk not in ("curves", "curve_grid")}
                                               if isinstance(v, dict) else v) for k, v in val.items()},
               "model_seed_agreement": seeds, "share_last_24h": recent.to_dicts(),
               "self_reference": sr.to_dicts()}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    write_md(summary, tp, cs, tf, sr, RES / "summary.md")
    print(json.dumps({k: summary[k] for k in ("run", "validation", "model_seed_agreement")}, indent=1))


def _pct(x):
    return f"{x:.0%}"


def write_md(s, tp, cs, tf, sr, path):
    L = [f"# {s['title']}", "", f"Generated {s['generated']} by `code/summarize.py`. Model: `{s['run_dir']}`.", ""]
    r = s["run"]
    L += ["## Run", "",
          f"- {r['n_contexts']} held-out contexts ({r['n_positive']} positive) over {r['n_codes']} panel codes, "
          f"30-day horizon; {r['n_coalitions']} coalitions, feature level `{r['feature_level']}`; "
          f"{r['gpu_hours']:.1f} GPU-hours.",
          f"- Median players per context: event {r['players_median']['event']:.0f}, "
          f"feature {r['players_median']['feature']:.0f}, cell {r['players_median']['cell']:.0f}.",
          f"- Efficiency (sum of attributions = f(full) - f(empty)): median error {r['efficiency_err_median']:.1e}, "
          f"max {r['efficiency_err_max']:.2f} logit (bf16 forward passes).", ""]
    v = s["validation"]
    L += ["## Validation (H2)", ""]
    if "deletion" in v:
        d = v["deletion"]
        L += [f"- **Deletion** ({d['n_contexts']} random contexts, event level): removing players in attribution order "
              f"drops the logit by {d['auc_drop_attribution']:.2f} on average along the curve vs "
              f"{d['auc_drop_random']:.2f} for random orders; better than random in "
              f"{_pct(d['share_better_than_random'])} of contexts."]
    if "randomization" in v:
        L += ["- **Cascading randomization** (Spearman vs the trained model's explanation, event level): "
              + ", ".join(f"{x['stage']} {x['spearman']:.2f}" for x in v["randomization"]) + "."]
    if s["model_seed_agreement"]:
        m = s["model_seed_agreement"]
        L += [f"- **Second training seed** (REF_N10M_s2, same contexts): Spearman {m['event']['spearman']:.2f} / "
              f"top-5 overlap {m['event']['top5_overlap']:.2f} (event), {m['feature']['spearman']:.2f} / "
              f"{m['feature']['top5_overlap']:.2f} (feature). Re-running the same model agrees at 0.96-0.99, so "
              "this gap is the models, not sampling noise: it is the within-arm baseline for H3."]
    L += ["", "![validation](figures/validation.png)", ""]

    L += ["## When: time profile of the drivers", "",
          "Share of total |attribution| by how long before the prediction the event happened "
          "(mean over contexts, primary code). The last row is the share of the history's events in each "
          "bucket: a bucket matters more than its size when its attribution share is larger.", "",
          "| group | " + " | ".join(b[0] for b in TIME_BUCKETS) + " | demographics |",
          "|---|" + "---|" * (len(TIME_BUCKETS) + 1)]
    for g, st in GROUPS:
        sub = {x["bucket"]: x["share"] for x in tp.filter((pl.col("group") == g) & (pl.col("strength") == st)).to_dicts()}
        L.append(f"| {g} / {st} | " + " | ".join(_pct(sub.get(b[0], 0)) for b in TIME_BUCKETS)
                 + f" | {_pct(sub.get('demographics', 0))} |")
    tk = tp.group_by("bucket").agg(pl.col("token_share").mean())
    tk = dict(zip(tk["bucket"], tk["token_share"]))
    L.append("| *share of history events* | " + " | ".join(f"*{_pct(tk.get(b[0], 0))}*" for b in TIME_BUCKETS)
             + f" | *{_pct(tk.get('demographics', 0))}* |")
    L += ["", "![time profile](figures/time_profile.png)", ""]

    L += ["## What: kind of data", "", "| group | " + " | ".join(MAIN_CATS) + " | other |",
          "|---|" + "---|" * (len(MAIN_CATS) + 1)]
    for g, st in GROUPS:
        sub = {x["cat"]: x["share"] for x in cs.filter((pl.col("group") == g) & (pl.col("strength") == st)).to_dicts()}
        L.append(f"| {g} / {st} | " + " | ".join(_pct(sub.get(c, 0)) for c in MAIN_CATS)
                 + f" | {_pct(sub.get('other (vitals, OMR, ...)', 0))} |")
    tk = cs.group_by("cat").agg(pl.col("token_share").mean())
    tk = dict(zip(tk["cat"], tk["token_share"]))
    L.append("| *share of history events* | " + " | ".join(f"*{_pct(tk.get(c, 0))}*" for c in MAIN_CATS)
             + f" | *{_pct(tk.get('other (vitals, OMR, ...)', 0))}* |")
    L += ["", "![data kind](figures/category_share.png)", ""]

    L += ["## Does the code predict itself?", "",
          "Among positive contexts: is the target's own clinical group (same lab item, same drug, same ICD-3) "
          "already in the history, and is it the single largest driver?", "",
          "| group | positives | own group in history | own group is top-1 driver | its mean attribution |",
          "|---|---|---|---|---|"]
    for x in sr.to_dicts():
        L.append(f"| {x['group']} / {x['strength']} | {x['n_pos']} | {_pct(x['own_group_in_history'])} | "
                 f"{_pct(x['own_group_is_top1'])} | {x['own_group_mean_phi']:+.2f} |")
    L += ["", "## Top drivers per code (positive contexts)", "",
          "Mean |attribution| per positive context (0 where the group is absent); sign = mean signed attribution; "
          "'in' = share of positive contexts whose history contains the group.", "",
          "| code | group | 1st | 2nd | 3rd |", "|---|---|---|---|---|"]
    for code, g in tf.group_by("code", maintain_order=True):
        cells = [f"`{x['player_name']}` {x['mean_phi']:+.2f} (in {_pct(x['present_in'])})" for x in g.to_dicts()]
        L.append(f"| `{code[0]}` | {g['group'][0]} / {g['strength'][0]} | " + " | ".join(cells) + " |")
    L += ["", "## Caveats", "",
          "- Event players: each clock hour of the current admission is one player, earlier admissions are one "
          "player each. When the 256-event window holds no admission start, the whole window counts as the "
          "current admission, so hour players can lie months back; the time buckets use the real distance.",
          "- Temporal pruning (eta) never merged history: even the oldest unit alone moves the logit by "
          "0.45-4.5, so the TimeSHAP assumption that old events matter little does not hold here.",
          "- Attributions are in logit units of the 30-day query; they explain the model, not the patient.", ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
