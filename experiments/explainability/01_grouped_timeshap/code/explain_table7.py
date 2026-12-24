"""Table 7 comparison, step 2 (EveryQuery env, GPU): grouped TimeSHAP of the Table 7 query rows.

Explains, for each row of results/table7/cohort.parquet, the probability EveryQuery gave that row in
its Table 7 evaluation: the final query's logit, ``h[last window] @ W[queries[-1]] + b``, with the
row's own windows and conditioning answers in place (as ``predict_step`` scores it).  Feature level
only (the clinical groups XGBoost's TreeSHAP is folded into); same KernelSHAP setting as the main
run.  The full-history probability is checked against the model's evaluated prediction.

    python explain_table7.py [--run-dir RUN] [--out-name main] [--start 0 --count 1300]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT / "experiments" / "common"))
import kernel_shap as ks  # noqa: E402
import players as pls  # noqa: E402
from masked_forward import batched_hidden, readout, row_from_batch  # noqa: E402

logger = logging.getLogger("timeshap_t7")
DEFAULT_RUN = PROJECT / "data/v3.1/results/grid_REF_N10M/2026-12-16/20-23-46"
RES = HERE.parent / "results" / "table7"
SIG_COLS = ["subject_id", "prediction_time", "queries", "durations", "bound_events", "forced_answers", "answers"]


def sig(df: pl.DataFrame) -> pl.Series:
    return df.select(pl.struct(SIG_COLS).map_elements(lambda r: json.dumps(r, default=str), return_dtype=pl.Utf8)
                     .alias("sig"))["sig"]


def load(run_dir: Path, device: str):
    from vocab_panel_score import load as load_ckpt

    from every_query.predict.predict_multitask import build_predict_datamodule

    cfg, model, ckpt_path, _ = load_ckpt(run_dir, "best")
    model.to(device)
    tasks_dir = run_dir / "eval_table7_in_icu" / "grid_table7_icu24h" / "eval"
    dm = build_predict_datamodule(
        cfg, tasks_dir, "held_out", expected_vocab_size=model.vocab_size, use_rope_time=model.use_rope_time,
        max_windows=model.max_windows, batch_size=1, num_workers=0, base_vocab_size=model.base_vocab_size,
        ontology_dir=model.ontology_dir, cohort_vocab_fingerprint=model.cohort_vocab_fingerprint)
    ds = dm.predict_dataset
    names = {i: c for c, i in ds.code_to_index.items()}
    return model, ds, names, ckpt_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--out-name", default="main")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10**9)
    ap.add_argument("--n-coalitions", type=int, default=32768)
    ap.add_argument("--coalition-seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from lightning.pytorch.utilities import move_data_to_device

    out_dir = RES / f"eq_{a.out_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ds, names, ckpt = load(a.run_dir, a.device)
    model.eval()
    W, b = readout(model)

    # cohort rows -> this model's dataset index (prediction row i == dataset item i) and evaluated prob
    preds = pl.read_parquet(a.run_dir / "eval_table7_in_icu" / "predictions.parquet")
    if preds.height != len(ds):
        raise RuntimeError(f"{preds.height} predictions vs {len(ds)} dataset rows")
    preds = preds.with_columns(sig(preds), pl.int_range(pl.len()).alias("ds_idx")).select("sig", "ds_idx", "prob")
    coh = pl.read_parquet(RES / "cohort.parquet").sort("row_id").slice(a.start, a.count)
    coh = coh.join(preds.unique("sig", keep="first"), on="sig", how="left")
    if coh["ds_idx"].null_count():
        raise RuntimeError(f"{coh['ds_idx'].null_count()} cohort rows not found in {a.run_dir}")
    logger.info(f"{coh.height} rows [{a.start}, {a.start + coh.height}) with {ckpt}")

    rng = np.random.default_rng(a.coalition_seed + a.start)
    attr_rows, ctx_rows = [], []
    for n, r in enumerate(coh.iter_rows(named=True), 1):
        t0 = time.perf_counter()
        batch = move_data_to_device(ds.collate([ds[int(r["ds_idx"])]]), a.device)
        row = row_from_batch(batch, 0)
        win = int(batch.n_queries[0]) - 1
        code = int(batch.scored_codes[0])
        names_row = [names[int(x)] for x in row.code.tolist()]
        feats = pls.feature_groups(names_row, "fine")
        res = ks.explain(lambda keep: batched_hidden(model, row, keep.to(a.device), chunk=a.chunk, window=win),
                         [p.idx for p in feats], row.n_tokens, a.n_coalitions, rng)
        w_c = W[code]
        phi = (res["phi_h"].float() @ w_c).cpu().numpy()
        f_full = float(res["v_full"].float() @ w_c + b[code])
        f_empty = float(res["v_empty"].float() @ w_c + b[code])
        prob_full = 1.0 / (1.0 + np.exp(-f_full))
        for p_i, p in enumerate(feats):
            attr_rows.append({"row_id": r["row_id"], "task_id": r["task_id"], "group": p.name,
                              "phi": float(phi[p_i]), "n_tokens": int(len(p.idx))})
        ctx_rows.append({"row_id": r["row_id"], "task_id": r["task_id"], "n_tokens": row.n_tokens,
                         "n_windows": win + 1, "n_players": len(feats), "f_full": f_full, "f_empty": f_empty,
                         "prob_full": prob_full, "prob_evaluated": float(r["prob"]),
                         "efficiency_err": float(abs(phi.sum() - (f_full - f_empty))),
                         "seconds": time.perf_counter() - t0})
        logger.info(f"[{n}/{coh.height}] row {r['row_id']} task {r['task_id']} K={win + 1}: {row.n_tokens} tokens, "
                    f"{len(feats)} players, p {prob_full:.4f} (evaluated {r['prob']:.4f}), "
                    f"{time.perf_counter() - t0:.1f}s")
    pl.DataFrame(attr_rows).write_parquet(out_dir / f"attributions_{a.start:06d}.parquet")
    pl.DataFrame(ctx_rows).write_parquet(out_dir / f"contexts_{a.start:06d}.parquet")
    (out_dir / "config.json").write_text(json.dumps({"run_dir": str(a.run_dir), "ckpt": str(ckpt),
                                                     "n_coalitions": a.n_coalitions, "feature_level": "fine",
                                                     "coalition_seed": a.coalition_seed}, indent=2))
    logger.info(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
