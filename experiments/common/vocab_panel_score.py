"""Score a trained EQ-multitask checkpoint on the all-vocabulary horizon panel.

For every panel context the model's window-0 hidden state is projected onto all leaf codes (the same
tied readout and ``code_bias`` the training forward uses); per (horizon, code) the logits are
accumulated into histograms of positives and of all rows, from which AUROC, AUPRC, top-1% / top-5%
precision, Brier score and mean prediction are computed (``hist_metrics``).  An optional per-code
prior correction ``delta`` (``prior_correction.py``) shifts logits for the calibration metrics only.

    python vocab_panel_score.py --run-dir RUN --panel-dir $V/eval_vocab_panel --out OUT.parquet \
        [--ckpt best|last|PATH] [--delta delta.parquet] [--max-batches N] [--device cuda]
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
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, collate_fn=ds.collate,
                                         num_workers=a.num_workers, pin_memory=dev.type == "cuda")
    nh, nb = len(horizons), N_BINS
    pos = torch.zeros(nh * V * nb, dtype=torch.int64, device=dev)
    allc = torch.zeros(nh * V * nb, dtype=torch.int64, device=dev)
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
            hz = torch.argmin((batch.q_durations[:, 0:1].float() - H[None, :]).abs(), dim=1)
            b = ((logits - LOGIT_MIN) * scale).long().clamp_(0, nb - 1)
            flat = ((hz[:, None] * V + code_idx[None, :]) * nb + b).reshape(-1)
            allc.scatter_add_(0, flat, torch.ones_like(flat))
            fp = flat[y.reshape(-1)]
            pos.scatter_add_(0, fp, torch.ones_like(fp))
            n_rows += logits.shape[0]
            if bi % 500 == 0:
                logger.info("batch %d, %s rows, %.0f rows/s", bi, f"{n_rows:,}", n_rows / (time.perf_counter() - t0))
    pos = pos.view(nh * V, nb).cpu().numpy()
    allc = allc.view(nh * V, nb).cpu().numpy()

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
    logger.info("Wrote %s (%s rows scored, %.0fs)", a.out, f"{n_rows:,}", meta["seconds"])


if __name__ == "__main__":
    main()
