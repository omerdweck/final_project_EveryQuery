"""Join EQ_evaluate_multitask's by_task table to the 38 designed Table 7 tasks and the paper's numbers.

    python compare_to_paper.py <metrics.by_task.parquet> <tasks.yaml> <paper_reference.csv> <out.csv>

A designed task is one evaluator cell: matched on its query sequence (queries, durations,
bound_events) and on its forced conditioning answers (all NO in Table 7).
"""

import sys

import polars as pl
import yaml


def dur(x):
    return -1.0 if x is None or x == -1 else round(float(x), 6)


def key(queries, durations, bounds):
    return (tuple(queries), tuple(dur(d) for d in durations), tuple(b or "" for b in bounds))


def main(by_task_fp, tasks_fp, ref_fp, out_fp):
    tasks = yaml.safe_load(open(tasks_fp))
    spec_to_task = {
        key([e["query"] for e in seq], [e["duration_days"] for e in seq], [e["bound_event"] for e in seq]): name
        for name, seq in tasks.items()
    }
    bt = pl.read_parquet(by_task_fp)
    rows = []
    for r in bt.iter_rows(named=True):
        name = spec_to_task.get(key(r["queries"], r["durations"], r["bound_events"]))
        if name is None:
            continue
        prior = r.get("prior_answers") or []
        if any(prior):  # Table 7 conditions are all "no X" -> only the all-NO cell is the task
            continue
        rows.append({"task": name, "n_rows": r["n_rows"], "n_positive": r["n_positive"],
                     "our_prevalence": r["prevalence"], "our_auroc": r["auroc"],
                     "our_ci_lo": r["auroc_ci_lo"], "our_ci_hi": r["auroc_ci_hi"]})
    ours = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"task": pl.Utf8})
    ref = pl.read_csv(ref_fp)
    cmp = ref.join(ours, on="task", how="left").with_columns(
        delta_vs_paper=pl.col("our_auroc") - pl.col("paper_auroc_everyquery"),
        beats_paper_ar=pl.col("our_auroc") > pl.col("paper_auroc_ar"),
    )
    cmp.write_csv(out_fp)

    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_fmt_str_lengths(60)
    print(cmp.select("task", "paper_prevalence", "our_prevalence", "n_positive",
                     "paper_auroc_everyquery", "our_auroc", "delta_vs_paper"))
    got = cmp.filter(pl.col("our_auroc").is_not_null())
    print(f"\ntasks evaluated: {got.height}/38  (missing: {cmp.filter(pl.col('our_auroc').is_null())['task'].to_list()})")
    if got.height:
        print(f"mean AUROC  ours {got['our_auroc'].mean():.3f}   paper EQ on same tasks {got['paper_auroc_everyquery'].mean():.3f}"
              f"   paper AR {got['paper_auroc_ar'].mean():.3f}   (paper EQ all 38: 0.849)")
        print(f"mean |delta| vs paper: {got['delta_vs_paper'].abs().mean():.3f};  within 0.02: "
              f"{(got['delta_vs_paper'].abs() <= 0.02).sum()}/{got.height};  beats paper's AR baseline: "
              f"{got['beats_paper_ar'].sum()}/{got.height}")
        rho = got.select(pl.corr("our_auroc", "paper_auroc_everyquery", method="spearman")).item()
        print(f"Spearman(ours, paper) across tasks: {rho:.2f}")
    print(f"wrote {out_fp}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
