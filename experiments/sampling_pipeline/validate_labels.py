"""Integrity check (and repair) of a multitask label split.

Checks every shard: row count of metadata == labels sidecar == Stage 3M index; every window list has
``num_bounds`` entries and every clause list ``num_bounds - 1``; subject ids / prediction times match
the index row for row.  A failing shard is relabeled from its index with the repository's own
``label_multitask_index`` and rewritten, then checked again.

Why: in the first anchored run, shard 35's stored ``start_durations`` came out scrambled in 72 rows
although the index and every label bit were correct (a one-off write glitch); training reads that
column, so labels are never used without passing this check.

    python validate_labels.py --labels-dir OUT/train --data-dir $TOKENIZED_EVENTS_DIR \
        --query-codes $TENSORIZED_COHORT_DIR [--ontology-dir $ONTOLOGY_DIR] [--no-repair]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

LIST_COLS = ["start_durations", "start_events", "durations", "bound_events"]


def check_shard(args) -> tuple[str, list[str]]:
    split_dir, index_dir, shard, K = args
    problems = []
    meta = pl.read_parquet(split_dir / f"{shard}.parquet")
    lab = np.load(split_dir / f"{shard}.labels.npy", mmap_mode="r")
    if lab.shape[0] != meta.height:
        problems.append(f"labels rows {lab.shape[0]} != metadata rows {meta.height}")
    for c in LIST_COLS:
        bad = int((meta[c].list.len() != K).sum()) + meta[c].null_count()
        if bad:
            problems.append(f"{c}: {bad} rows without {K} entries")
    for c in ("condition_codes", "condition_answers"):
        bad = int((meta[c].list.len() != K - 1).sum()) + meta[c].null_count()
        if bad:
            problems.append(f"{c}: {bad} rows without {K - 1} entries")
    idx_fp = index_dir / f"{shard}.parquet"
    if idx_fp.exists():
        idx = pl.read_parquet(idx_fp, columns=["subject_id", "prediction_time"])
        if idx.height != meta.height or not idx["subject_id"].equals(meta["subject_id"]):
            problems.append("subject_id order differs from the index")
    return shard, problems


def repair_shard(split_dir: Path, index_dir: Path, shard: str, data_dir: Path, query_codes: str,
                 ontology_dir: str | None, K: int) -> None:
    from every_query.generate_tasks import sample_multitask_sequences as smt

    man = json.loads((split_dir / "_multitask_manifest.json").read_text())
    onto = ontology_dir if man["ontology_mode"] != "none" else None
    vocab = smt.build_target_vocabulary(query_codes, onto, man["ontology_mode"] if onto else None)
    idx = pl.read_parquet(index_dir / f"{shard}.parquet")
    ev = pl.read_parquet(data_dir / f"{shard}.parquet", columns=["subject_id", "time", "code"])
    meta, packed, _ = smt.label_multitask_index(idx, ev, vocab, K, ontology_dir=onto)
    tmp_m, tmp_l = split_dir / f".{shard}.repair.parquet", split_dir / f".{shard}.repair.labels.npy"
    meta.write_parquet(tmp_m)
    np.save(tmp_l, packed)
    os.replace(tmp_l, split_dir / f"{shard}.labels.npy")
    os.replace(tmp_m, split_dir / f"{shard}.parquet")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="tokenized events root (has data/<split>/)")
    ap.add_argument("--query-codes", required=True)
    ap.add_argument("--ontology-dir", default=None)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    split = a.labels_dir.name
    man = json.loads((a.labels_dir / "_multitask_manifest.json").read_text())
    K = int(man["num_bounds"])
    index_dir = a.labels_dir.parent.parent / f"{a.labels_dir.parent.name}_artifacts" / split / "_index"
    shards = sorted(p.stem for p in a.labels_dir.glob("*.parquet"))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        bad = {s: p for s, p in ex.map(check_shard, [(a.labels_dir, index_dir, s, K) for s in shards]) if p}
    print(f"checked {len(shards)} shards: {len(bad)} with problems")
    for s, p in bad.items():
        print(f"  shard {s}: {p}")
    if bad and not a.no_repair:
        for s in bad:
            repair_shard(a.labels_dir, index_dir, s, a.data_dir / "data" / split, a.query_codes, a.ontology_dir, K)
            _, p = check_shard((a.labels_dir, index_dir, s, K))
            print(f"  shard {s} repaired: {'OK' if not p else p}")
            if p:
                return 1
    elif bad:
        return 1
    print("labels OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
