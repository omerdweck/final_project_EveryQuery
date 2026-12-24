"""Grouped TimeSHAP for EQ-multitask: explain the cohort's contexts for every target code at once.

Per context (one patient, one prediction time, query = "does code c occur in the next H days"):
  1. temporal-coalition pruning over event units (most recent first), threshold ``eta`` on the
     largest |logit change| among the target codes;
  2. event level: KernelSHAP over the kept event units + "older history" + "demographics";
  3. feature level: KernelSHAP over clinical feature groups (``--feature-level fine|coarse``);
  4. cell level, for the context's primary code: top ``--cell-top`` events x top features.
The game value is the window hidden state; attributions of each code's logit are its projection.

    python explain.py --cohort ../results/cohort.parquet --out-dir ../results/attr/main \
        [--start 0 --count 200] [--n-coalitions 2048] [--eta 0.01] [--feature-level fine]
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

logger = logging.getLogger("timeshap")
DEFAULT_RUN = PROJECT / "data/v3.1/results/grid_REF_N10M/2026-12-16/20-23-46"


def load_model_and_data(run_dir: Path, panel_dir: Path, split: str, ckpt: str, device: str):
    from vocab_panel_score import load

    from every_query.data.multitask_dataset import MultitaskBoundaryPytorchDataset

    cfg, model, ckpt_path, instantiate = load(run_dir, ckpt)
    model.to(device)
    data_cfg = instantiate(cfg.datamodule.config, task_labels_dir=str(panel_dir))
    V = int(data_cfg.vocab_size)
    ds = MultitaskBoundaryPytorchDataset(
        data_cfg, split, expected_vocab_size=V,
        strip_delta_tokens=bool(cfg.datamodule.dataset_kwargs.strip_delta_tokens), ontology_dir=None,
    )
    codes = pl.read_parquet(data_cfg.code_metadata_fp, columns=["code", "code/vocab_index"])
    names = ["PAD"] * V
    for c, i in zip(codes["code"].to_list(), codes["code/vocab_index"].to_list(), strict=True):
        if i < V:
            names[i] = c
    keys = np.asarray(ds._shard_keys, dtype=object)[np.asarray(ds._source_shard)]
    index = {(k, int(r)): i for i, (k, r) in enumerate(zip(keys.tolist(), np.asarray(ds._source_row).tolist()))}
    return model, ds, names, V, index, ckpt_path


def context_row(ds, index, names, shard: str, source_row: int, horizon: float, device, tidx: torch.Tensor):
    """``(Row, code names, labels of the target codes at the horizon)`` for one panel context."""
    from lightning.pytorch.utilities import move_data_to_device

    batch = move_data_to_device(ds.collate([ds[index[(shard, int(source_row))]]]), device)
    row = row_from_batch(batch, 0, horizon_days=horizon)
    names_row = [names[int(x)] for x in row.code.tolist()]
    kh = int(torch.argmin((batch.q_durations[0] - horizon).abs()))
    labels = batch.targets[0, kh, tidx.to(batch.targets.device)].cpu().numpy()
    return row, names_row, labels


def event_players(names_row, row, cut: int):
    """The event-level players of a context after pruning at ``cut`` (as ``explain_context`` builds them)."""
    units, static = pls.event_units(names_row, row.time_pos.cpu().numpy(), row.query_hour)
    return pls.lump(units, cut) + ([static] if static is not None else [])


def describe(names_row: list[str], idx: np.ndarray, k: int = 6) -> str:
    seen: dict[str, int] = {}
    for i in idx:
        seen[names_row[i]] = seen.get(names_row[i], 0) + 1
    top = sorted(seen.items(), key=lambda x: -x[1])[:k]
    return "; ".join(f"{n}" + (f" x{c}" if c > 1 else "") for n, c in top)


def explain_context(model, row, names_row, Wt, bt, primary_col, cfg, rng, chunk=512):
    """All three levels for one context.  Returns (player rows, context summary)."""
    S = row.n_tokens

    def value_fn(keep):
        return batched_hidden(model, row, keep.to(row.code.device), chunk=chunk)

    def score(d):
        return (d.float() @ Wt.T).abs().amax(-1)

    units, static = pls.event_units(names_row, row.time_pos.cpu().numpy(), row.query_hour)
    always = static.idx if static is not None else None
    t0 = time.perf_counter()
    cut, phi_b = ks.prune_point(value_fn, [u.idx for u in units], S, score, cfg["eta"], always=always)
    events = pls.lump(units, cut) + ([static] if static is not None else [])
    feats = pls.feature_groups(names_row, cfg["feature_level"])
    out_rows, n_evals = [], 0
    levels = {}
    for level, players in (("event", events), ("feature", feats)):
        res = ks.explain(value_fn, [p.idx for p in players], S, cfg["n_coalitions"], rng)
        n_evals += res["n_evals"]
        phi = ks.project(res["phi_h"], Wt).cpu().numpy()  # (P, C)
        levels[level] = (players, phi, res)
    # cell level for the primary code
    ev_players, ev_phi, _ = levels["event"]
    ft_players, ft_phi, _ = levels["feature"]
    k = cfg["cell_top"]
    top_e = [i for i in np.argsort(-np.abs(ev_phi[:, primary_col])) if ev_players[i].meta.get("kind") in ("hour", "visit")][:k]
    top_f = list(np.argsort(-np.abs(ft_phi[:, primary_col]))[:k])
    cells = pls.cell_players(ev_players, ft_players, [int(i) for i in top_e], [int(i) for i in top_f])
    res = ks.explain(value_fn, [p.idx for p in cells], S, cfg["n_coalitions"], rng)
    n_evals += res["n_evals"]
    levels["cell"] = (cells, ks.project(res["phi_h"], Wt).cpu().numpy(), res)

    v_full, v_empty = levels["event"][2]["v_full"], levels["event"][2]["v_empty"]
    f_full = (v_full.float() @ Wt.T + bt).cpu().numpy()
    f_empty = (v_empty.float() @ Wt.T + bt).cpu().numpy()
    tp = row.time_pos.cpu().numpy()
    for level, (players, phi, r) in levels.items():
        for p_i, p in enumerate(players):
            out_rows.append({
                "level": level, "player": p_i, "player_name": p.name, "kind": p.meta.get("kind", "feature"),
                "hours_before": int(row.query_hour - tp[p.idx].min()) if len(p.idx) else None,
                "hours_before_last": int(row.query_hour - tp[p.idx].max()) if len(p.idx) else None,
                "n_tokens": int(len(p.idx)), "contents": describe(names_row, p.idx),
                "phi": phi[p_i].astype(np.float32),
            })
    eff = {lvl: float(np.abs(levels[lvl][1].sum(0) - (f_full - f_empty)).max()) for lvl in levels}
    summary = {"n_tokens": S, "n_units": len(units), "cut": int(cut), "n_event_players": len(events),
               "n_feature_players": len(feats), "n_cell_players": len(cells), "n_evals": n_evals,
               "seconds": time.perf_counter() - t0, "efficiency_err": max(eff.values()),
               "f_full": f_full.astype(np.float32), "f_empty": f_empty.astype(np.float32),
               "phi_older_by_split": phi_b.astype(np.float32)}
    return out_rows, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--panel-dir", type=Path, default=PROJECT / "data/v3.1/eval_vocab_panel")
    ap.add_argument("--split", default="held_out")
    ap.add_argument("--cohort", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--n-coalitions", type=int, default=2048)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--feature-level", default="fine", choices=["fine", "coarse"])
    ap.add_argument("--cell-top", type=int, default=3)
    ap.add_argument("--coalition-seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_float32_matmul_precision("high")

    cohort = pl.read_parquet(a.cohort)
    targets = pl.read_parquet(a.cohort.with_name("target_codes.parquet"))
    tcodes = targets["vocab_index"].to_list()
    col = {v: j for j, v in enumerate(tcodes)}
    contexts = (cohort.group_by("shard", "source_row", "subject_id", "prediction_time", maintain_order=True)
                .agg(pl.col("primary_vocab_index").first()).sort("shard", "source_row"))
    end = contexts.height if a.count is None else min(contexts.height, a.start + a.count)
    contexts = contexts.slice(a.start, end - a.start)
    logger.info("explaining contexts %d..%d of the cohort (%d targets)", a.start, end, len(tcodes))

    model, ds, names, V, index, ckpt_path = load_model_and_data(a.run_dir, a.panel_dir, a.split, a.ckpt, a.device)
    model.eval()
    W, b = readout(model, V)
    tidx = torch.tensor(tcodes, device=W.device)
    Wt, bt = W[tidx], b[tidx]
    cfg = {"eta": a.eta, "n_coalitions": a.n_coalitions, "feature_level": a.feature_level, "cell_top": a.cell_top}
    rng = np.random.default_rng([a.coalition_seed, a.start])

    attr, ctx_rows = [], []
    for ci, c in enumerate(contexts.iter_rows(named=True)):
        row, names_row, labels = context_row(ds, index, names, c["shard"], c["source_row"], a.horizon, a.device, tidx)
        rows, s = explain_context(model, row, names_row, Wt, bt, col[c["primary_vocab_index"]], cfg, rng, a.chunk)
        cid = f"{c['shard']}:{c['source_row']}"
        for r in rows:
            phi = r.pop("phi")
            for j, v in enumerate(tcodes):
                attr.append({"context_id": cid, "code_vocab_index": v, "phi": float(phi[j]), **r})
        ctx_rows.append({"context_id": cid, "subject_id": c["subject_id"], "prediction_time": c["prediction_time"],
                         "primary_vocab_index": c["primary_vocab_index"],
                         **{k: v for k, v in s.items() if k not in ("f_full", "f_empty", "phi_older_by_split")},
                         "f_full": s["f_full"].tolist(), "f_empty": s["f_empty"].tolist(),
                         "labels": labels.astype(bool).tolist(), "phi_older_by_split": s["phi_older_by_split"].tolist()})
        logger.info("[%d/%d] %s: %d tokens, %d units -> cut %d, %d/%d/%d players, %d evals, %.1fs, eff err %.1e",
                    ci + 1, contexts.height, cid, s["n_tokens"], s["n_units"], s["cut"], s["n_event_players"],
                    s["n_feature_players"], s["n_cell_players"], s["n_evals"], s["seconds"], s["efficiency_err"])

    a.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.start:06d}"
    pl.DataFrame(attr).write_parquet(a.out_dir / f"attributions_{tag}.parquet")
    pl.DataFrame(ctx_rows).write_parquet(a.out_dir / f"contexts_{tag}.parquet")
    (a.out_dir / "config.json").write_text(json.dumps({**cfg, "run_dir": str(a.run_dir), "ckpt": str(ckpt_path),
                                                        "horizon_days": a.horizon, "coalition_seed": a.coalition_seed,
                                                        "target_codes": tcodes, "cohort": str(a.cohort)}, indent=2))
    logger.info("wrote %s", a.out_dir)


if __name__ == "__main__":
    main()
