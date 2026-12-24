"""Table 7 comparison, step 3: EveryQuery grouped TimeSHAP vs XGBoost TreeSHAP on the same rows.

Both explanations are of the same probability's log-odds (EQ: the final query's logit; XGBoost: its
margin), on the same 3,733 held-out rows (100 per task where available), with features folded into
the same clinical groups.  Compared on the groups **present in the history** (the only ones TimeSHAP
can credit; a tree model also credits absence, which is reported separately).

Per row: Spearman between the two signed attribution vectors, and top-5 overlap by |attribution|.
Per task (global importance): Spearman between mean |attribution| per group, and top-10 overlap.
Baselines: the same metrics between EQ and EQ trained with another seed (REF_N10M_s2), and the
top-k overlap expected by chance.

    python compare_table7.py
Writes results/table7/{by_task.csv, by_row.parquet, summary.json, summary.md} and
results/figures/table7_agreement.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RES = HERE.parent / "results"
T7 = RES / "table7"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b0b0b0"


def eq(name: str) -> pl.DataFrame:
    d = T7 / f"eq_{name}"
    return pl.read_parquet(d / "attributions_*.parquet").select("row_id", "group", pl.col("phi").alias(name))


def eq_ctx(name: str) -> pl.DataFrame:
    return pl.read_parquet(T7 / f"eq_{name}" / "contexts_*.parquet")


def topk(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    return len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) / k


def row_metrics(j: pl.DataFrame, x: str, y: str) -> pl.DataFrame:
    out = []
    for (rid,), g in j.group_by("row_id"):
        a, b = g[x].to_numpy(), g[y].to_numpy()
        if len(a) < 6:
            continue
        out.append({"row_id": rid, "spearman": float(spearmanr(a, b).statistic), "top5": topk(a, b, 5),
                    "chance_top5": 5 / len(a), "n_groups": len(a)})
    return pl.DataFrame(out)


def task_metrics(j: pl.DataFrame, x: str, y: str) -> pl.DataFrame:
    n = j.group_by("task_id").agg(pl.col("row_id").n_unique().alias("n_rows"))
    m = (j.group_by("task_id", "group").agg(pl.col(x).abs().sum().alias("a"), pl.col(y).abs().sum().alias("b"))
         .join(n, on="task_id").with_columns(pl.col("a") / pl.col("n_rows"), pl.col("b") / pl.col("n_rows")))
    out = []
    for (tid,), g in m.group_by("task_id"):
        a, b = g["a"].to_numpy(), g["b"].to_numpy()
        out.append({"task_id": tid, "global_spearman": float(spearmanr(a, b).statistic), "global_top10": topk(a, b, 10),
                    "top3_a": "; ".join(g.sort("a", descending=True)["group"].head(3).to_list()),
                    "top3_b": "; ".join(g.sort("b", descending=True)["group"].head(3).to_list())})
    return pl.DataFrame(out)


def main() -> None:
    coh = pl.read_parquet(T7 / "cohort.parquet")
    xs = pl.read_parquet(T7 / "xgb_shap.parquet")
    absent_share = float(xs.filter(~pl.col("present") & (pl.col("group") != "__n_events"))["shap"].abs().sum()
                         / xs["shap"].abs().sum())
    nev_share = float(xs.filter(pl.col("group") == "__n_events")["shap"].abs().sum() / xs["shap"].abs().sum())
    xgb = xs.filter(pl.col("present")).select("row_id", "group", pl.col("shap").alias("xgb"))

    names = [n for n in ("main", "main_s2") if (T7 / f"eq_{n}").exists()]
    e = {n: eq(n) for n in names}
    ctx = eq_ctx("main")
    # EQ groups define the row's players; XGBoost groups missing there (other feature naming) count 0
    j = e["main"].join(xgb, on=["row_id", "group"], how="left").with_columns(pl.col("xgb").fill_null(0.0)).join(
        coh.select("row_id", "task_id"), on="row_id")
    cover = float(xgb.join(e["main"], on=["row_id", "group"], how="semi")["xgb"].abs().sum() / xgb["xgb"].abs().sum())
    rm = {"eq_vs_xgb": row_metrics(j, "main", "xgb")}
    tm = {"eq_vs_xgb": task_metrics(j, "main", "xgb")}
    if "main_s2" in e:
        js = e["main"].join(e["main_s2"], on=["row_id", "group"]).join(coh.select("row_id", "task_id"), on="row_id")
        rm["eq_vs_eq_s2"] = row_metrics(js, "main", "main_s2")
        tm["eq_vs_eq_s2"] = task_metrics(js, "main", "main_s2")

    gap = pl.read_parquet(PROJECT / "experiments/baselines/xgboost/results/eq_vs_xgb_last256.parquet").select(
        pl.col("task_key").alias("_key"), "eq_auroc", "xgb_auroc", "delta_auroc", "weak_event", "horizon_days",
        "bound_event")
    tasks = coh.group_by("task_id", "_key", "target_code").agg(pl.len().alias("n_rows")).join(gap, on="_key", how="left")
    by_task = tasks.drop("_key")
    for k in rm:
        by_task = (by_task
                   .join(rm[k].join(coh.select("row_id", "task_id"), on="row_id").group_by("task_id").agg(
                       pl.col("spearman").fill_nan(None).mean().alias(f"{k}_row_spearman"),
                       pl.col("top5").mean().alias(f"{k}_row_top5"),
                       pl.col("chance_top5").mean().alias("chance_top5")), on="task_id", how="left", suffix=f"_{k}")
                   .join(tm[k].rename({c: f"{k}_{c}" for c in tm[k].columns if c != "task_id"}), on="task_id",
                         how="left"))
    by_task = by_task.drop([c for c in by_task.columns if c.startswith("chance_top5_")]).sort("delta_auroc")
    by_task.write_csv(T7 / "by_task.csv")
    pl.concat([v.with_columns(pl.lit(k).alias("pair")) for k, v in rm.items()]).write_parquet(T7 / "by_row.parquet")

    lg = ctx.select((pl.col("prob_full") / (1 - pl.col("prob_full"))).log().alias("a"),
                    (pl.col("prob_evaluated") / (1 - pl.col("prob_evaluated"))).log().alias("b"))
    summ = {
        "n_rows": coh.height, "n_tasks": coh["task_id"].n_unique(),
        "eq_logit_vs_evaluated_abs_err": {"median": float((lg["a"] - lg["b"]).abs().median()),
                                          "max": float((lg["a"] - lg["b"]).abs().max())},
        "eq_efficiency_err_max": float(ctx["efficiency_err"].max()),
        "xgb_shap_share_absent_groups": absent_share, "xgb_shap_share_event_counts": nev_share,
        "xgb_present_shap_covered_by_eq_groups": cover,
        "pairs": {k: {"row_spearman": float(v["spearman"].fill_nan(None).mean()), "row_top5": float(v["top5"].mean()),
                      "chance_top5": float(v["chance_top5"].mean()), "n_rows": v.height,
                      "task_global_spearman": float(tm[k]["global_spearman"].mean()),
                      "task_global_top10": float(tm[k]["global_top10"].mean())} for k, v in rm.items()},
    }
    if "eq_vs_xgb" in rm:
        bt = by_task.filter(pl.col("delta_auroc").is_not_null())
        summ["corr_agreement_vs_delta_auroc"] = float(spearmanr(bt["delta_auroc"], bt["eq_vs_xgb_row_spearman"]).statistic)
        for w in (True, False):
            s = bt.filter(pl.col("weak_event") == w)
            summ[f"weak_{str(w).lower()}"] = {"n_tasks": s.height,
                                               "row_spearman": float(s["eq_vs_xgb_row_spearman"].mean()),
                                               "row_top5": float(s["eq_vs_xgb_row_top5"].mean())}
    (T7 / "summary.json").write_text(json.dumps(summ, indent=2))
    figure(by_task, RES / "figures" / "table7_agreement.png")
    write_md(summ, by_task, T7 / "summary.md")
    print(json.dumps(summ, indent=1))


def figure(bt: pl.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    has_s2 = "eq_vs_eq_s2_row_spearman" in bt.columns
    x = bt["delta_auroc"].to_numpy()
    ax.scatter(x, bt["eq_vs_xgb_row_spearman"].to_numpy(), s=40, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=3)
    if has_s2:
        ax.scatter(x, bt["eq_vs_eq_s2_row_spearman"].to_numpy(), s=40, color=ORANGE, edgecolor=SURF, linewidth=1.5,
                   zorder=3)
        ax.legend(["EQ vs XGBoost", "EQ vs EQ (second training seed)"], frameon=False, fontsize=8,
                  labelcolor=INK2, loc="lower right")
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("AUROC difference, EQ minus XGBoost (last 256 events)")
    ax.set_ylabel("explanation agreement (row Spearman)")
    ax.set_title("Do EQ and XGBoost rely on the same clinical groups? (one dot per Table 7 task)", loc="left",
                 fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def write_md(s: dict, bt: pl.DataFrame, path: Path) -> None:
    p = s["pairs"]
    L = ["# Table 7: EveryQuery grouped TimeSHAP vs XGBoost TreeSHAP", "",
         f"{s['n_rows']} held-out ICU-24h rows over {s['n_tasks']} tasks (up to 50 positive + 50 negative per task, "
         "one row per patient). EQ explains the probability of its own Table 7 evaluation (final query, prior "
         "answers in place); XGBoost is the model trained on the same last 256 events. Both in log-odds, both "
         "folded into the same clinical groups.", "",
         "## Checks", "",
         f"- EQ full-history logit vs the evaluated prediction: median |diff| "
         f"{s['eq_logit_vs_evaluated_abs_err']['median']:.3f}, max {s['eq_logit_vs_evaluated_abs_err']['max']:.3f} "
         "(both bf16).",
         f"- EQ efficiency error: max {s['eq_efficiency_err_max']:.3f} logit.",
         f"- XGBoost: {s['xgb_shap_share_absent_groups']:.0%} of its |SHAP| goes to groups **absent** from the "
         f"history (a tree splits on 'count = 0'), {s['xgb_shap_share_event_counts']:.0%} to the event-count "
         "features. TimeSHAP can only credit events that happened, so the comparison is on present groups; "
         f"{s['xgb_present_shap_covered_by_eq_groups']:.0%} of XGBoost's present-group |SHAP| maps onto an EQ group.",
         "", "## Agreement", "",
         "| pair | row Spearman | row top-5 overlap | chance top-5 | task-level Spearman (mean |attr|) | task top-10 |",
         "|---|---|---|---|---|---|"]
    lab = {"eq_vs_xgb": "EQ vs XGBoost", "eq_vs_eq_s2": "EQ vs EQ (second training seed)"}
    for k, v in p.items():
        L.append(f"| {lab[k]} | {v['row_spearman']:.2f} | {v['row_top5']:.2f} | {v['chance_top5']:.2f} | "
                 f"{v['task_global_spearman']:.2f} | {v['task_global_top10']:.2f} |")
    if "weak_true" in s:
        L += ["", f"Weak-event tasks (EQ AUROC significantly below XGBoost, {s['weak_true']['n_tasks']} tasks): row "
              f"Spearman {s['weak_true']['row_spearman']:.2f}, top-5 {s['weak_true']['row_top5']:.2f}; other tasks "
              f"({s['weak_false']['n_tasks']}): {s['weak_false']['row_spearman']:.2f}, {s['weak_false']['row_top5']:.2f}. "
              f"Spearman between a task's AUROC gap and its agreement: {s['corr_agreement_vs_delta_auroc']:.2f}."]
    L += ["", "![agreement](../figures/table7_agreement.png)", "", "## Per task", "",
          "| target | horizon (d) / bound | ΔAUROC | weak | row Spearman | row top-5 | EQ top-3 (mean abs) | XGBoost top-3 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in bt.to_dicts():
        hz = r["bound_event"] if r["horizon_days"] is not None and r["horizon_days"] < 0 else r["horizon_days"]
        L.append(f"| `{r['target_code']}` | {hz} | {r['delta_auroc']:+.3f} | {'yes' if r['weak_event'] else ''} | "
                 f"{r['eq_vs_xgb_row_spearman']:.2f} | {r['eq_vs_xgb_row_top5']:.2f} | {r['eq_vs_xgb_top3_a']} | "
                 f"{r['eq_vs_xgb_top3_b']} |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
