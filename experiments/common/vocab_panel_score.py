"""Score a trained EQ-multitask checkpoint on the all-vocabulary horizon panel.

For every panel context the model's window-0 hidden state is projected onto all leaf codes (the same
tied readout and ``code_bias`` the training forward uses); per (horizon, code) the logits are
accumulated into histograms of positives and of all rows, from which AUROC, AUPRC, top-1% / top-5%
precision, Brier score and mean prediction are computed (``hist_metrics``).  An optional per-code
prior correction ``delta`` (``prior_correction.py``) shifts logits for the calibration metrics only.

``--strata in_context`` keeps separate histograms for rows where the code already occurs in the input
context and rows where it does not, and writes ``OUT.strata.parquet`` (positives of each stratum against
all negatives, and against the negatives of the same stratum).  ``--save-hist FILE.npz`` keeps the raw
histograms (``pos``/``allc``, shape ``(S, H, V, bins)``) for calibration fits.  Neither changes ``OUT``.

``--dump-codes FILE --dump-horizon D --dump-out ROWS.parquet`` scores only the contexts whose window 0
has horizon ``D`` days and writes, per row, its key (``subject_id``, ``prediction_time``, source shard and
row) with the logit and label of each vocab index listed in ``FILE`` (a parquet with ``vocab_index``),
for row-level comparisons with other models.  ``OUT`` then covers that horizon only.

    python vocab_panel_score.py --run-dir RUN --panel-dir $V/eval_vocab_panel --out OUT.parquet \
        [--ckpt best|last|PATH] [--delta delta.parquet] [--max-batches N] [--device cuda] \
        [--strata in_context] [--save-hist HIST.npz] \
        [--dump-codes CODES.parquet --dump-horizon 30 --dump-out ROWS.parquet]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hist_metrics import LOGIT_MAX, LOGIT_MIN, N_BINS, bin_centers, metrics_from_hist  # noqa: E402

logger = logging.getLogger("vocab_panel_score")


def load(run_dir: Path, ckpt: str):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from every_query.model.conditional_multitask_lightning import ConditionalMultitaskLightningModule

    cfg = OmegaConf.load(run_dir / "resolved_config.yaml")
    if ckpt == "best":
        path = run_dir / "best_model.ckpt"
    elif ckpt == "last":
        path = run_dir / "checkpoints" / "last.ckpt"
    else:
        path = Path(ckpt)
    module = ConditionalMultitaskLightningModule.load_from_checkpoint(str(path))
    return cfg, module.model.eval(), path, instantiate


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="held_out")
    ap.add_argument("--delta", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--strata", default="none", choices=["none", "in_context"])
    ap.add_argument("--save-hist", type=Path, default=None)
    ap.add_argument("--dump-codes", type=Path, default=None)
    ap.add_argument("--dump-horizon", type=float, default=None)
    ap.add_argument("--dump-out", type=Path, default=None)
    a = ap.parse_args()

    from lightning.pytorch.utilities import move_data_to_device

    from every_query.data.multitask_dataset import MultitaskBoundaryPytorchDataset

    torch.set_float32_matmul_precision("high")
    cfg, model, ckpt_path, instantiate = load(a.run_dir, a.ckpt)
    dev = torch.device(a.device)
    model.to(dev)
    data_cfg = instantiate(cfg.datamodule.config, task_labels_dir=str(a.panel_dir))
    V = int(data_cfg.vocab_size)
    ds = MultitaskBoundaryPytorchDataset(
        data_cfg, a.split, expected_vocab_size=V,
        strip_delta_tokens=bool(cfg.datamodule.dataset_kwargs.strip_delta_tokens), ontology_dir=None,
    )
    horizons = json.loads((a.panel_dir.parent / f"{a.panel_dir.name}_artifacts" / "panel.json").read_text())["horizons"]
    H = torch.tensor(horizons, dtype=torch.float32, device=dev)
    dump = a.dump_codes is not None
    if dump:
        if a.dump_horizon is None or a.dump_out is None:
            ap.error("--dump-codes needs --dump-horizon and --dump-out")
        from every_query.data.multitask_dataset import SOURCE_ROW_COL, SOURCE_SHARD_COL
        dump_vi = torch.tensor(sorted(pl.read_parquet(a.dump_codes)["vocab_index"].unique().to_list()), device=dev)
        keep = np.flatnonzero(ds.schema_df["durations"].list.first().to_numpy() == a.dump_horizon)
        keys = ds.schema_df[keep][["subject_id", "prediction_time", SOURCE_SHARD_COL, SOURCE_ROW_COL]]
        ds_iter = torch.utils.data.Subset(ds, keep.tolist())
        dump_logit, dump_y = [], []
        logger.info("dump: %s rows at %g d, %d codes", f"{keep.size:,}", a.dump_horizon, dump_vi.numel())
    else:
        ds_iter = ds
    loader = torch.utils.data.DataLoader(ds_iter, batch_size=a.batch_size, shuffle=False, collate_fn=ds.collate,
                                         num_workers=a.num_workers, pin_memory=dev.type == "cuda")
    nh, nb = len(horizons), N_BINS
    S = 2 if a.strata == "in_context" else 1  # stratum 0: code not in the input context, 1: it is
    pos = torch.zeros(S * nh * V * nb, dtype=torch.int64, device=dev)
    allc = torch.zeros(S * nh * V * nb, dtype=torch.int64, device=dev)
    code_idx = torch.arange(V, device=dev)
    scale = nb / (LOGIT_MAX - LOGIT_MIN)
    amp = dev.type == "cuda"
    t0, n_rows = time.perf_counter(), 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if a.max_batches is not None and bi >= a.max_batches:
                break
            batch = move_data_to_device(batch, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                hidden = model.window_hidden_states(batch)
            W = model._readout_weight()
            with torch.autocast(device_type=dev.type, enabled=False):
                logits = hidden[:, 0, :].float() @ W[:V].float().T + model.code_bias[:V].float()
            y = batch.targets[:, 0, :V].bool()
            if dump:
                dump_logit.append(logits[:, dump_vi].cpu())
                dump_y.append(y[:, dump_vi].cpu())
            hz = torch.argmin((batch.q_durations[:, 0:1].float() - H[None, :]).abs(), dim=1)
            b = ((logits - LOGIT_MIN) * scale).long().clamp_(0, nb - 1)
            row = hz[:, None] * V + code_idx[None, :]
            if S > 1:
                ctx = torch.zeros(logits.shape, dtype=torch.bool, device=dev)
                tok = batch.code.long().clamp(0, V - 1)
                ctx.scatter_(1, tok, torch.ones_like(tok, dtype=torch.bool))
                ctx[:, 0] = False  # PAD
                row = row + ctx.long() * (nh * V)
            flat = (row * nb + b).reshape(-1)
            allc.scatter_add_(0, flat, torch.ones_like(flat))
            fp = flat[y.reshape(-1)]
            pos.scatter_add_(0, fp, torch.ones_like(fp))
            n_rows += logits.shape[0]
            if bi % 500 == 0:
                logger.info("batch %d, %s rows, %.0f rows/s", bi, f"{n_rows:,}", n_rows / (time.perf_counter() - t0))
    pos_s = pos.view(S, nh * V, nb).cpu().numpy()
    allc_s = allc.view(S, nh * V, nb).cpu().numpy()
    pos, allc = pos_s.sum(0), allc_s.sum(0)

    codes = pl.read_parquet(data_cfg.code_metadata_fp, columns=["code", "code/vocab_index", "code/n_subjects"])
    name = dict(zip(codes["code/vocab_index"].to_list(), codes["code"].to_list(), strict=True))
    nsub = dict(zip(codes["code/vocab_index"].to_list(), codes["code/n_subjects"].to_list(), strict=True))
    delta = None
    if a.delta is not None:
        d = pl.read_parquet(a.delta)
        dv = np.zeros(V)
        dv[d["vocab_index"].to_numpy()] = d["delta"].to_numpy()
        delta = np.tile(dv, nh)
    m = metrics_from_hist(pos, allc, bin_centers(), delta=None)
    rows = {"horizon_days": np.repeat(np.asarray(horizons, float), V), "vocab_index": np.tile(np.arange(V), nh)}
    rows.update({k: v for k, v in m.items()})
    if delta is not None:
        mc = metrics_from_hist(pos, allc, bin_centers(), delta=delta)
        rows["brier_corrected"], rows["mean_pred_corrected"] = mc["brier"], mc["mean_pred"]
    df = pl.DataFrame(rows).with_columns(
        pl.col("vocab_index").replace_strict(name, default=None, return_dtype=pl.Utf8).alias("code"),
        pl.col("vocab_index").replace_strict(nsub, default=None, return_dtype=pl.Int64).alias("code_n_subjects"),
    ).filter(pl.col("vocab_index") > 0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(a.out)
    meta = {"run_dir": str(a.run_dir), "ckpt": str(ckpt_path), "panel_dir": str(a.panel_dir), "n_rows": n_rows,
            "horizons": horizons, "seconds": round(time.perf_counter() - t0, 1), "delta": str(a.delta)}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    if S > 1:
        neg = allc - pos
        variants = {"new_vs_all": (pos_s[0], pos_s[0] + neg), "recur_vs_all": (pos_s[1], pos_s[1] + neg),
                    "new_within": (pos_s[0], allc_s[0]), "recur_within": (pos_s[1], allc_s[1])}
        parts = []
        for name_, (p_, c_) in variants.items():
            ms = metrics_from_hist(p_, c_, bin_centers(), delta=None)
            parts.append(pl.DataFrame({"stratum": name_, "horizon_days": rows["horizon_days"], "vocab_index": rows["vocab_index"],
                                       **ms}))
        st = pl.concat(parts).filter(pl.col("vocab_index") > 0).with_columns(
            pl.col("vocab_index").replace_strict(name, default=None, return_dtype=pl.Utf8).alias("code"))
        st.write_parquet(a.out.with_suffix(".strata.parquet"))
        logger.info("Wrote %s", a.out.with_suffix(".strata.parquet"))
    if dump:
        lg, yy = torch.cat(dump_logit).numpy(), torch.cat(dump_y).numpy()
        keys = keys.head(lg.shape[0])  # --max-batches
        cols = {}
        for j, vi in enumerate(dump_vi.tolist()):
            cols[f"logit_{vi}"] = lg[:, j].astype(np.float32)
            cols[f"y_{vi}"] = yy[:, j]
        a.dump_out.parent.mkdir(parents=True, exist_ok=True)
        keys.with_columns(**{k: pl.Series(v) for k, v in cols.items()}).write_parquet(a.dump_out)
        logger.info("Wrote %s", a.dump_out)
    if a.save_hist is not None:
        a.save_hist.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_hist, pos=pos_s.reshape(S, nh, V, nb).astype(np.int32),
                            allc=allc_s.reshape(S, nh, V, nb).astype(np.int32), horizons=np.asarray(horizons, float),
                            centers=bin_centers())
        logger.info("Wrote %s", a.save_hist)
    logger.info("Wrote %s (%s rows scored, %.0fs)", a.out, f"{n_rows:,}", meta["seconds"])


if __name__ == "__main__":
    main()
