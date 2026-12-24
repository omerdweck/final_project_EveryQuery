"""Reference virtual-anchor rate q0(c) per code, from Arm 0's training labels (research plan, Section 6).

Per Reference prompt: pick one of its K windows uniformly, then one distinct code occurring in it uniformly
(a null anchor if the window is empty).  q0(c) is the probability that c is that anchor.  Training split only.

    python reference_virtual_anchor_q0.py <labels_dir>/train <codes.parquet> <out.parquet> [--workers 8]

Writes ``code, vocab_index, q0`` (plus the null share and prompt count in the parquet metadata row
``__null__``).  The sampler's multiplier mode reads it as ``q0_path``.
"""

import argparse
import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl


def one(fp: str):
    a = np.load(fp, mmap_mode="r")
    R, K, B = a.shape
    acc = np.zeros(B * 8, dtype=np.float64)
    null = 0.0
    for s in range(0, R, 2000):
        bits = np.unpackbits(np.asarray(a[s:s + 2000]), axis=-1, bitorder="little").astype(np.float32)
        cnt = bits.sum(-1)
        w = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1), 0.0) / K
        acc += np.einsum("rk,rkv->v", w, bits)
        null += (cnt == 0).sum() / K
    return acc, null, R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels_dir")
    ap.add_argument("codes")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fps = sorted(glob.glob(f"{a.labels_dir}/*.labels.npy"))
    tot, nl, n = None, 0.0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        for acc, null, r in ex.map(one, fps):
            tot = acc if tot is None else tot + acc
            nl += null
            n += r
    q0 = tot / n
    codes = pl.read_parquet(a.codes).select("code", pl.col("code/vocab_index").cast(pl.Int64).alias("vocab_index"))
    out = codes.with_columns(pl.Series("q0", q0[codes["vocab_index"].to_numpy()]))
    out = pl.concat([out, pl.DataFrame({"code": ["__null__"], "vocab_index": [-1], "q0": [nl / n]})])
    out.write_parquet(a.out)
    print(f"prompts {n:,}; null share {nl / n:.4f}; total {out['q0'].sum():.6f}; -> {a.out}")


if __name__ == "__main__":
    main()
