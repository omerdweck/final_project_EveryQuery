"""Every trained EQ model vs the paper-replicating baseline (00_baseline, 5M): Table 7 (paired patient bootstrap)
and the held-out panel overall / by patient prevalence. Runs whose panel rows differ from the baseline's are refused.
    python vs_paper_baseline.py {panel|table7}"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).parent))
from compare_all import JOIN, M, N_TRAIN_SUBJECTS, PBIN_LABELS, RUNS, S, at5, evaluable, load_run, pbin_expr, score_task, with_key

R = Path(__file__).resolve().parents[1] / "results"
A = {"BASE": S / "00_baseline", "BASE_seed2": S / "00_baseline_seed2", "BASE_seed3": S / "00_baseline_seed3", "BASE_lseed2": S / "00_baseline_lseed2"}
A |= {k: v for k, v in RUNS.items() if not k.startswith("REF_5M")}
A |= {d.name: d for d in sorted(S.glob("0[1-9]_*"))}
A |= {f"pre_{n}": S / "pre_event" / n for n in ("P0_all", "P0_r10", "P1_r10")}
PM = [*M[:6], "brier"]

def panel():
    K = ["horizon_days", "code"]
    base = at5(pl.read_parquet(A["BASE"] / "results/panel_metrics.parquet").filter(evaluable())).with_columns(
        pp=pl.col("code_n_subjects") / N_TRAIN_SUBJECTS).with_columns(pbin=pbin_expr(), cat=pl.col("code").str.split("//").list.first()).sort(K)
    rows, cells = [], []
    for r, p in A.items():
        t = base.select(*K, "n_pos", "n").join(at5(pl.read_parquet(p / "results/panel_metrics.parquet")), on=K, how="left", suffix="_r").sort(K)
        if not ((t["n_pos"] == t["n_pos_r"]) & (t["n"] == t["n_r"])).all():
            print("REFUSED, rows differ:", r); continue
        d = base.select(*K, "pbin", "cat").with_columns(**{k: t[k] - base[k] for k in PM}, **{f"v_{k}": t[k] for k in PM})
        for b in (*PBIN_LABELS, "all"):
            x = d if b == "all" else d.filter(pl.col("pbin") == b)
            _, inv = np.unique(x["code"].to_numpy(), return_inverse=True); c = np.bincount(inv); rng = np.random.default_rng(0)
            W = np.stack([np.bincount(rng.integers(0, len(c), len(c)), minlength=len(c)) for _ in range(200)])
            for k in PM:
                bs = (W @ np.bincount(inv, x[k].to_numpy())) / (W @ c)
                rows.append({"model": r, "bin": b, "metric": k, "value": x[f"v_{k}"].mean(), "d": x[k].mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                             "share_up": (x[k] > 0).mean()})
        cells.append(d.filter(pl.col("pbin") == "<1%").group_by("cat").agg(pl.len().alias("tasks"), pl.col(PM).mean()).with_columns(model=pl.lit(r)))
    pl.DataFrame(rows).write_csv(R / "vs_baseline_panel.csv"); pl.concat(cells).write_csv(R / "vs_baseline_rare_by_category.csv")

def table7(B=150):
    base, names = None, []
    for r, p in A.items():
        d = with_key(pl.read_parquet(Path(load_run(p)["run_dir_resolved"]) / "eval_table7_in_icu/predictions.parquet"))
        q = d.select(*JOIN, pl.col("prob").alias(r), pl.col("label").alias("_l"))
        if base is None: base = d.select(*JOIN, "label", "target_code")
        j = base.join(q, on=JOIN, how="inner")
        if j.height != base.height or not (j["label"] == j["_l"]).all(): print("REFUSED", r, j.height, base.height); continue
        base = j.drop("_l"); names.append(r)
    jobs = []
    for i, (_, g) in enumerate(base.group_by("_key", maintain_order=True)):
        _, inv = np.unique(g["subject_id"].to_numpy(), return_inverse=True)
        jobs.append((g["label"].to_numpy().astype(int), inv, inv.max() + 1, [g[n].to_numpy() for n in names], B, i))
    with ProcessPoolExecutor(8) as ex: X = np.stack(list(ex.map(score_task, jobs)))
    rows = []
    for j, n in enumerate(names):
        for k, m in enumerate(M):
            d = X[:, j, :, k] - X[:, 0, :, k]; b = d.mean(0); tl, th = np.percentile(d[:, 1:], [2.5, 97.5], axis=1)
            rows.append({"model": n, "metric": m, "value": X[:, j, 0, k].mean(), "d": b[0], "lo": np.percentile(b[1:], 2.5), "hi": np.percentile(b[1:], 97.5),
                         "better": int((tl > 0).sum()), "worse": int((th < 0).sum())})
    pl.DataFrame(rows).write_csv(R / "vs_baseline_table7.csv")

if __name__ == "__main__": {"panel": panel, "table7": table7}[sys.argv[1]]()
