"""Validation of grouped TimeSHAP (research plan 7.4 H2 and 7.5).

    # stability across repeated runs (different coalition seeds) of the same setting
    python validate.py stability --runs ../results/attr/pilot/c2048_e0.01_fine_s{0,1,2} --out ../results/stability.csv

    # deletion curves: remove the top players of the primary code vs 10 random removal orders
    python validate.py deletion --attr ../results/attr/main --out ../results/deletion.parquet [--max-contexts 200]

    # sanity check: cascading randomisation of the decoder layers, top to bottom
    python validate.py randomize --attr ../results/attr/main --out ../results/randomization.csv [--max-contexts 50]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernel_shap as ks  # noqa: E402
from explain import PROJECT, context_row, event_players, load_model_and_data  # noqa: E402
from masked_forward import batched_hidden, readout  # noqa: E402


def read_dir(d: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    attr = pl.concat([pl.read_parquet(p) for p in sorted(d.glob("attributions_*.parquet"))])
    ctx = pl.concat([pl.read_parquet(p) for p in sorted(d.glob("contexts_*.parquet"))])
    return attr, ctx, json.loads((d / "config.json").read_text())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    k = min(k, len(a))
    return len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) / k if k else float("nan")


def cmd_stability(a) -> None:
    runs = [read_dir(Path(r)) for r in a.runs]
    rows = []
    for (i, (ai, ci, _)), (j, (aj, cj, _)) in combinations(enumerate(runs), 2):
        key = ["context_id", "code_vocab_index", "level", "player_name"]
        m = ai.select(*key, pl.col("phi").alias("p1")).join(aj.select(*key, pl.col("phi").alias("p2")), on=key)
        for (cid, code, level), g in m.group_by("context_id", "code_vocab_index", "level"):
            rows.append({"pair": f"{i}-{j}", "context_id": cid, "code_vocab_index": code, "level": level,
                         "n_players": g.height, "spearman": spearman(g["p1"].to_numpy(), g["p2"].to_numpy()),
                         "top5_overlap": topk_overlap(g["p1"].to_numpy(), g["p2"].to_numpy())})
    df = pl.DataFrame(rows).with_columns(pl.col("spearman").fill_nan(None))  # < 3 players: undefined, skipped
    cost = pl.concat([c.select("n_evals", "seconds", "n_event_players", "n_feature_players") for _, c, _ in runs])
    summary = (df.group_by("level").agg(pl.col("spearman").mean(), pl.col("spearman").quantile(0.1).alias("spearman_p10"),
                                        pl.col("top5_overlap").mean(), pl.col("n_players").mean())
               .with_columns(pl.lit(cost["n_evals"].mean()).alias("evals_per_context"),
                             pl.lit(cost["seconds"].mean()).alias("seconds_per_context"),
                             pl.lit(cost["n_event_players"].mean()).alias("event_players"),
                             pl.lit(cost["n_feature_players"].mean()).alias("feature_players"),
                             pl.lit(json.dumps(runs[0][2] | {"target_codes": None})).alias("config")))
    print(summary)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summary.write_csv(a.out)
    df.write_parquet(a.out.with_suffix(".detail.parquet"))


def _setup(attr_dir: Path, device: str):
    attr, ctx, cfg = read_dir(attr_dir)
    model, ds, names, V, index, _ = load_model_and_data(Path(cfg["run_dir"]), PROJECT / "data/v3.1/eval_vocab_panel",
                                                        "held_out", cfg["ckpt"], device)
    model.eval()
    return attr, ctx, cfg, model, ds, names, V, index


def cmd_deletion(a) -> None:
    attr, ctx, cfg, model, ds, names, V, index = _setup(a.attr, a.device)
    W, b = readout(model, V)
    rng = np.random.default_rng(a.seed)
    out = []
    for c in ctx.sample(min(a.max_contexts, ctx.height), seed=a.seed).iter_rows(named=True):
        shard, src = c["context_id"].rsplit(":", 1)
        code = int(c["primary_vocab_index"])
        tidx = torch.tensor([code], device=W.device)
        row, names_row, _ = context_row(ds, index, names, shard, int(src), cfg["horizon_days"], a.device, tidx)
        players = event_players(names_row, row, int(c["cut"]))
        phi = (attr.filter((pl.col("context_id") == c["context_id"]) & (pl.col("code_vocab_index") == code)
                           & (pl.col("level") == "event")).sort("player")["phi"].to_numpy())
        assert len(phi) == len(players), "players do not match the stored attributions"
        P, S = len(players), row.n_tokens
        orders = [("attribution", np.argsort(-phi))] + [(f"random_{r}", rng.permutation(P)) for r in range(a.n_random)]
        Z = []
        for _, order in orders:
            for k in range(P + 1):
                z = np.ones(P, dtype=bool)
                z[order[:k]] = False
                Z.append(z)
        keep = ks.keep_matrix(np.stack(Z), [p.idx for p in players], S)
        logit = (batched_hidden(model, row, keep.to(a.device)) @ W[code] + b[code]).cpu().numpy()
        for oi, (name, _) in enumerate(orders):
            curve = logit[oi * (P + 1) : (oi + 1) * (P + 1)]
            out.append({"context_id": c["context_id"], "code_vocab_index": code, "order": name, "n_players": P,
                        "curve": curve.tolist(), "auc_drop": float(np.mean(curve[0] - curve))})
    df = pl.DataFrame(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    s = (df.with_columns(pl.when(pl.col("order") == "attribution").then(pl.lit("attribution")).otherwise(pl.lit("random"))
                         .alias("kind"))
         .group_by("context_id", "kind").agg(pl.col("auc_drop").mean())
         .pivot(on="kind", index="context_id", values="auc_drop")
         .with_columns((pl.col("attribution") - pl.col("random")).alias("gain")))
    print(s.select(pl.col("attribution").mean(), pl.col("random").mean(), pl.col("gain").mean(),
                   (pl.col("gain") > 0).mean().alias("share_better_than_random")))


def cmd_randomize(a) -> None:
    attr, ctx, cfg, model, ds, names, V, index = _setup(a.attr, a.device)
    layers = model.HF_model.layers
    std = model.HF_model_config.initializer_range
    rows = []
    sel = ctx.sample(min(a.max_contexts, ctx.height), seed=a.seed)
    stages = [("trained", None)] + [(f"layers {j}-{len(layers) - 1} random", j) for j in range(len(layers) - 1, -1, -1)]
    m = copy.deepcopy(model)
    for stage, j in stages:
        if j is not None:
            torch.manual_seed(a.seed + j)
            with torch.no_grad():
                for p in m.HF_model.layers[j].parameters():
                    p.normal_(0.0, std) if p.dim() > 1 else p.fill_(1.0)  # norms back to identity
        W, b = readout(m, V)
        for c in sel.iter_rows(named=True):
            shard, src = c["context_id"].rsplit(":", 1)
            code = int(c["primary_vocab_index"])
            tidx = torch.tensor([code], device=W.device)
            row, names_row, _ = context_row(ds, index, names, shard, int(src), cfg["horizon_days"], a.device, tidx)
            players = event_players(names_row, row, int(c["cut"]))
            ref = (attr.filter((pl.col("context_id") == c["context_id"]) & (pl.col("code_vocab_index") == code)
                               & (pl.col("level") == "event")).sort("player")["phi"].to_numpy())
            res = ks.explain(lambda keep: batched_hidden(m, row, keep.to(a.device)), [p.idx for p in players],
                             row.n_tokens, cfg["n_coalitions"], np.random.default_rng(a.seed))
            phi = ks.project(res["phi_h"], W[tidx]).cpu().numpy()[:, 0]
            rows.append({"stage": stage, "context_id": c["context_id"], "spearman": spearman(ref, phi),
                         "top5_overlap": topk_overlap(ref, phi)})
    df = pl.DataFrame(rows)
    summary = df.group_by("stage", maintain_order=True).agg(pl.col("spearman").mean(), pl.col("top5_overlap").mean())
    print(summary)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summary.write_csv(a.out)
    df.write_parquet(a.out.with_suffix(".detail.parquet"))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stability")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out", type=Path, required=True)
    for name in ("deletion", "randomize"):
        p = sub.add_parser(name)
        p.add_argument("--attr", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--max-contexts", type=int, default=200 if name == "deletion" else 50)
        p.add_argument("--n-random", type=int, default=10)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"stability": cmd_stability, "deletion": cmd_deletion, "randomize": cmd_randomize}[a.cmd](a)


if __name__ == "__main__":
    main()
