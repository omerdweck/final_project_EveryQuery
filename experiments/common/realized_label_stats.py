"""Realized sampling distribution of a multitask training-label split (the "what was actually seen").

Per code: positive windows (total and by window type), positive rate per window; per split: window
type shares, empty-window share, contexts per subject (patient exposure).  With ``--anchors`` (the
``_anchors.parquet`` of an anchored run) it also checks, through the Stage 3M index, that the anchor
code is a positive label in its anchor window whenever the anchor was placed inside it.

    python realized_label_stats.py --labels-dir $LABELS/train --codes $COHORT/metadata/codes.parquet \
        --out-prefix results/realized_train [--anchors $LABELS_artifacts/train/_anchors.parquet] \
        [--max-shards N] [--workers 8]

Writes ``{out-prefix}.per_code.parquet`` and ``{out-prefix}.summary.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

GROUPS = ["finite_le7d", "finite_7_90d", "finite_gt90d", "event_end", "event_start"]


def window_groups(start_durations: np.ndarray, durations: np.ndarray) -> np.ndarray:
    g = np.full(start_durations.shape, -1, np.int8)
    ev_start = start_durations == -1.0
    ev_end = (durations == -1.0) & ~ev_start
    fin = ~ev_start & ~ev_end
    g[fin & (durations <= 7)] = 0
    g[fin & (durations > 7) & (durations <= 90)] = 1
    g[fin & (durations > 90)] = 2
    g[ev_end] = 3
    g[ev_start] = 4
    return g


def shard_stats(args) -> dict:
    split_dir, shard, V, K, anchors, index_fp = args
    meta = pl.read_parquet(split_dir / f"{shard}.parquet", columns=["subject_id", "start_durations", "durations"])
    sd = np.array(meta["start_durations"].to_list(), np.float32)
    du = np.array(meta["durations"].to_list(), np.float32)
    g = window_groups(sd, du)
    lab = np.load(split_dir / f"{shard}.labels.npy", mmap_mode="r")
    pos = np.zeros((len(GROUPS), V), np.int64)
    nwin = np.zeros(len(GROUPS), np.int64)
    empty = 0
    for lo in range(0, lab.shape[0], 2000):
        bits = np.unpackbits(np.asarray(lab[lo:lo + 2000]), axis=-1, count=V, bitorder="little")
        gg = g[lo:lo + 2000]
        empty += int((bits.sum(-1) == 0).sum())
        for k in range(len(GROUPS)):
            m = gg == k
            if m.any():
                pos[k] += bits[m].sum(0, dtype=np.int64)
                nwin[k] += int(m.sum())
    out = {"pos": pos, "nwin": nwin, "empty": empty, "n": lab.shape[0],
           "subjects": meta["subject_id"].value_counts()}
    if anchors is not None and anchors.height:
        idx = pl.read_parquet(index_fp, columns=["_ctx_id"]).with_row_index("_r")
        a = anchors.join(idx, left_on="_row", right_on="_ctx_id", how="inner")
        if a.height:
            r = a["_r"].to_numpy()
            k = a["anchor_slot"].to_numpy()
            ci = a["vocab_index"].to_numpy()
            rows = np.asarray(lab[np.sort(np.unique(r))])
            pos_of = {v: i for i, v in enumerate(np.sort(np.unique(r)))}
            rr = np.array([pos_of[v] for v in r])
            byte = rows[rr, np.maximum(k, 0), ci >> 3]
            bit = (byte >> (ci & 7)) & 1
            any_bit = np.array([(rows[rr[i], :, ci[i] >> 3] >> (ci[i] & 7)) & 1 for i in range(len(rr))]).max(1)
            out["anchor"] = {"inside": a["anchor_inside"].to_numpy(), "slot": k, "bit": bit, "any": any_bit}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", type=Path, required=True, help="split dir, e.g. .../multitask_tasks/train")
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--anchors", type=Path, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    man = json.loads((a.labels_dir / "_multitask_manifest.json").read_text())
    V, K = man["vocab_size"], man["num_bounds"]
    shards = sorted((p.name[: -len(".labels.npy")] for p in a.labels_dir.glob("*.labels.npy")), key=lambda s: (len(s), s))
    if a.max_shards:
        shards = shards[: a.max_shards]
    codes = pl.read_parquet(a.codes, columns=["code", "code/vocab_index", "code/n_subjects"])
    anchors = None
    index_dir = None
    if a.anchors is not None:
        c2i = dict(zip(codes["code"].to_list(), codes["code/vocab_index"].to_list(), strict=True))
        anchors = (pl.read_parquet(a.anchors).filter(pl.col("status") == "ok")
                   .with_columns(pl.col("anchor_code").replace_strict(c2i, return_dtype=pl.Int64).alias("vocab_index")))
        index_dir = a.anchors.parent / "_index"
    jobs = [(a.labels_dir, s, V, K,
             None if anchors is None else anchors.filter(pl.col("shard") == s),
             None if index_dir is None else index_dir / f"{s}.parquet") for s in shards]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(shard_stats, jobs))

    pos = sum(r["pos"] for r in res)
    nwin = sum(r["nwin"] for r in res)
    n_ctx = sum(r["n"] for r in res)
    per_subject = pl.concat([r["subjects"] for r in res]).group_by("subject_id").agg(pl.col("count").sum())
    exp = per_subject["count"].to_numpy()
    total_pos = pos.sum(0)
    df = pl.DataFrame({"vocab_index": np.arange(V), "pos_windows": total_pos,
                       "pos_rate": total_pos / max(n_ctx * K, 1),
                       **{f"pos_{g}": pos[k] for k, g in enumerate(GROUPS)}})
    df = df.join(codes.rename({"code/vocab_index": "vocab_index", "code/n_subjects": "code_n_subjects"}),
                 on="vocab_index", how="left")
    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(f"{a.out_prefix}.per_code.parquet")

    bands = [(100, 500), (500, 2000), (2000, 10_000), (10_000, 10**9)]
    summ = {
        "labels_dir": str(a.labels_dir), "n_shards": len(shards), "n_contexts": int(n_ctx), "num_bounds": K,
        "context_sampling": man.get("context_sampling", {"policy": "patient_uniform"}),
        "window_type_share": {g: float(nwin[k] / max(n_ctx * K, 1)) for k, g in enumerate(GROUPS)},
        "frac_empty_windows": float(sum(r["empty"] for r in res) / max(n_ctx * K, 1)),
        "mean_positives_per_window": float(total_pos.sum() / max(n_ctx * K, 1)),
        "exposure_contexts_per_subject": {"n_subjects": int(exp.size), "mean": float(exp.mean()),
                                          "p50": float(np.median(exp)), "p99": float(np.quantile(exp, 0.99)),
                                          "max": int(exp.max())},
        "median_pos_windows_by_band": {},
    }
    ns = df["code_n_subjects"].fill_null(0).to_numpy()
    for lo, hi in bands:
        m = (ns >= lo) & (ns < hi)
        summ["median_pos_windows_by_band"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
            g: float(np.median(df[f"pos_{g}"].to_numpy()[m])) for g in GROUPS} | {
            "all": float(np.median(total_pos[m])), "n_codes": int(m.sum())}
    anc = [r["anchor"] for r in res if "anchor" in r]
    if anc:
        inside = np.concatenate([x["inside"] for x in anc])
        slot = np.concatenate([x["slot"] for x in anc])
        bit = np.concatenate([x["bit"] for x in anc])
        anyb = np.concatenate([x["any"] for x in anc])
        fin = slot >= 0
        ins = fin & (inside == True)  # noqa: E712 (nullable)
        summ["anchor_check"] = {
            "n_checked": int(len(bit)),
            "frac_inside_anchor_window": float(ins[fin].mean()) if fin.any() else None,
            "frac_positive_given_inside": float(bit[ins].mean()) if ins.any() else None,
            "frac_positive_given_outside": float(bit[fin & ~ins].mean()) if (fin & ~ins).any() else None,
            "frac_context_has_anchor_positive": float(anyb.mean()),
        }
    Path(f"{a.out_prefix}.summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
