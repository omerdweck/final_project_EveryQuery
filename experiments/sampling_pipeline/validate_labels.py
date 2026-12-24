"""Integrity check (and repair) of a multitask label split.

Checks every shard: row count of metadata == labels sidecar == Stage 3M index; every window list has
``num_bounds`` entries and every clause list ``num_bounds - 1``; subject ids / prediction times match
the index row for row; every non-null event / condition code is in the cohort vocabulary (the check training
itself makes, so a shard that fails here would stop training).  A failing shard is relabeled from its index with the repository's own
``label_multitask_index`` and rewritten, then checked again.

Why: in the first anchored run, shard 35's stored ``start_durations`` came out scrambled in 72 rows
although the index and every label bit were correct (a one-off write glitch); training reads that
column, so labels are never used without passing this check.  In grid stage 5M, shard 62 of A_N5M_m5_r10
came out with 121 codes made of NUL bytes (written at the job's memory cap); training refused it, so the
vocabulary check was added here.

2026-12-23: polars' parquet writer scrambles list columns now and then on the 256-core nodes, also in ways the
checks above miss.  So every metadata column is also compared value by value with the index it was labeled
from, and every condition answer is recomputed from the packed label bits (ancestor codes: OR over their
descendant leaves), the check training makes batch by batch.  Files are read and written with pyarrow.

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
import pyarrow.parquet as pq

LIST_COLS = ["start_durations", "start_events", "durations", "bound_events"]
CODE_COLS = ["start_events", "bound_events", "condition_codes"]


def cohort_vocab(query_codes: str, ontology_dir: str | None, man: dict) -> list[str]:
    """Every name an event / condition slot may hold: the base codes plus, with an ontology, its ancestor nodes
    (the same map training builds)."""
    from every_query.generate_tasks import sample_multitask_sequences as smt

    onto = ontology_dir if man["ontology_mode"] != "none" else None
    v = smt.build_target_vocabulary(query_codes, onto, man["ontology_mode"] if onto else None)
    return list(v.codes) + list(v.ancestor_names)


def read(fp: Path) -> pl.DataFrame:
    return pl.from_arrow(pq.read_table(fp))


INDEX_COLS = ["prediction_time", *LIST_COLS, "condition_codes"]


def differs_from_index(meta: pl.DataFrame, idx: pl.DataFrame) -> list[str]:
    """Columns whose values are not those of the index (sorted as the labeler sorts it)."""
    if "_ctx_id" in idx.columns:
        idx = idx.sort("subject_id", "prediction_time", "_ctx_id")
    out = []
    for c in INDEX_COLS:
        if c not in idx.columns:
            continue
        a, b = meta[c], idx[c].cast(meta[c].dtype)
        if a.dtype.base_type() == pl.List:
            if not (a.list.len() == b.list.len()).all():
                out.append(f"{c}: list lengths differ from the index")
                continue
            a, b = a.explode(), b.explode()
        n = int(a.ne_missing(b).sum())
        if n:
            out.append(f"{c}: {n} values differ from the index")
    return out


def wrong_answers(meta: pl.DataFrame, lab: np.ndarray, K: int, cond_map: tuple) -> int:
    """Condition answers that are not the packed target bit of their code (ancestors: any descendant leaf)."""
    code_to_index, V, descendants = cond_map
    n = meta.height
    ci = np.array([code_to_index[c] for c in meta["condition_codes"].explode().to_list()]).reshape(n, K - 1)
    ans = np.asarray(meta["condition_answers"].explode().to_list(), dtype=bool).reshape(n, K - 1)
    want = np.zeros((n, K - 1), dtype=bool)
    for lo in range(0, n, 4000):
        block = np.asarray(lab[lo:lo + 4000, :K - 1])
        c = ci[lo:lo + 4000]
        r, j = np.nonzero(c < V)
        k = c[r, j]
        want[lo + r, j] = (block[r, j, k >> 3] >> (k & 7)) & 1
        for r, j in zip(*np.nonzero(c >= V)):
            leaves = descendants.get(int(c[r, j]))
            if leaves is not None:
                want[lo + r, j] = ((block[r, j][leaves >> 3] >> (leaves & 7)) & 1).any()
    return int((want != ans).sum())


def condition_map(query_codes: str, ontology_dir: str | None, man: dict) -> tuple:
    from every_query.generate_tasks import sample_multitask_sequences as smt

    onto = ontology_dir if man["ontology_mode"] != "none" else None
    v = smt.build_target_vocabulary(query_codes, onto, man["ontology_mode"] if onto else None)
    m, desc = v.boundary_code_to_index(), {}
    if onto:
        pairs = read(Path(onto) / "event_to_query_nodes.parquet")
        for node, leaves in pairs.group_by("query_node").agg("event_code").iter_rows():
            if m[node] >= v.size:
                desc[m[node]] = np.array(sorted(m[x] for x in leaves if m[x] < v.size), dtype=np.int64)
    return m, v.size, desc


def check_shard(args) -> tuple[str, list[str]]:
    split_dir, index_dir, shard, K, vocab, *rest = args
    cond_map = rest[0] if rest else None
    problems = []
    meta = read(split_dir / f"{shard}.parquet")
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
    known = pl.Series(vocab, dtype=pl.String)
    for c in CODE_COLS:
        codes = meta[c].explode().drop_nulls()
        unknown = codes.filter(~codes.is_in(known))
        if unknown.len():
            ex = [repr(u[:40]) for u in unknown.unique().head(3).to_list()]
            problems.append(f"{c}: {unknown.len()} codes not in the cohort vocabulary, e.g. {', '.join(ex)}")
    idx_fp = index_dir / f"{shard}.parquet"
    if idx_fp.exists():
        idx = read(idx_fp)
        if idx.height != meta.height or not idx["subject_id"].equals(meta["subject_id"]):
            problems.append("subject_id order differs from the index")
        elif not problems:
            problems += differs_from_index(meta, idx)
    if cond_map is not None and not problems:
        n = wrong_answers(meta, lab, K, cond_map)
        if n:
            problems.append(f"condition_answers: {n} disagree with the packed labels")
    return shard, problems


def repair_shard(split_dir: Path, index_dir: Path, shard: str, data_dir: Path, query_codes: str,
                 ontology_dir: str | None, K: int) -> None:
    from every_query.generate_tasks import sample_multitask_sequences as smt

    man = json.loads((split_dir / "_multitask_manifest.json").read_text())
    onto = ontology_dir if man["ontology_mode"] != "none" else None
    vocab = smt.build_target_vocabulary(query_codes, onto, man["ontology_mode"] if onto else None)
    idx = read(index_dir / f"{shard}.parquet")
    ev = pl.read_parquet(data_dir / f"{shard}.parquet", columns=["subject_id", "time", "code"])
    meta, packed, _ = smt.label_multitask_index(idx, ev, vocab, K, ontology_dir=onto)
    tmp_m, tmp_l = split_dir / f".{shard}.repair.parquet", split_dir / f".{shard}.repair.labels.npy"
    pq.write_table(meta.to_arrow(compat_level=pl.CompatLevel.oldest()), tmp_m)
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
    vocab = cohort_vocab(a.query_codes, a.ontology_dir, man)
    cond_map = condition_map(a.query_codes, a.ontology_dir, man)
    shards = sorted(p.stem for p in a.labels_dir.glob("*.parquet"))
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        bad = {s: p for s, p in ex.map(check_shard, [(a.labels_dir, index_dir, s, K, vocab, cond_map) for s in shards]) if p}
    print(f"checked {len(shards)} shards: {len(bad)} with problems")
    for s, p in bad.items():
        print(f"  shard {s}: {p}")
    if bad and not a.no_repair:
        for s in bad:
            repair_shard(a.labels_dir, index_dir, s, a.data_dir / "data" / split, a.query_codes, a.ontology_dir, K)
            _, p = check_shard((a.labels_dir, index_dir, s, K, vocab, cond_map))
            print(f"  shard {s} repaired: {'OK' if not p else p}")
            if p:
                return 1
    elif bad:
        return 1
    print("labels OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
