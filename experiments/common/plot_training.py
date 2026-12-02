"""Training-curve figures for one or more EQ-multitask runs (from the CSVLogger ``metrics.csv``).

    python plot_training.py --run NAME=RUN_DIR [--run NAME=RUN_DIR ...] --out-dir FIG_DIR

Writes ``training_curves.png`` (train loss per step, EMA-smoothed; tuning loss at every validation;
learning rate) with one line per run, and ``training_curves.csv`` (the tuning-loss points).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

COLORS = ["#2a6fdb", "#d1495b", "#00a6a6", "#edae49", "#66a182", "#8d6a9f"]


def read_metrics(run_dir: Path) -> pl.DataFrame:
    fps = sorted(Path(run_dir).glob("loggers/**/metrics.csv"))
    if not fps:
        raise FileNotFoundError(f"no loggers/**/metrics.csv under {run_dir}")
    return pl.concat([pl.read_csv(fp, infer_schema_length=10000) for fp in fps], how="diagonal_relaxed")


def curves(run_dir: Path) -> dict[str, pl.DataFrame]:
    m = read_metrics(run_dir)
    out = {}
    if "train/loss_step" in m.columns:
        out["train"] = m.filter(pl.col("train/loss_step").is_not_null()).select("step", pl.col("train/loss_step").alias("v"))
    if "tuning/loss" in m.columns:
        out["tuning"] = m.filter(pl.col("tuning/loss").is_not_null()).select("step", pl.col("tuning/loss").alias("v"))
    lr_col = next((c for c in m.columns if c.startswith("lr-")), None)
    if lr_col:
        out["lr"] = m.filter(pl.col(lr_col).is_not_null()).select("step", pl.col(lr_col).alias("v"))
    return out


def ema(x: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    y = np.empty_like(x, dtype=float)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        y[i] = acc
    return y


def plot(runs: dict[str, Path], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    rows = []
    for i, (name, rd) in enumerate(runs.items()):
        c = curves(rd)
        col = COLORS[i % len(COLORS)]
        if "train" in c:
            s, v = c["train"]["step"].to_numpy(), c["train"]["v"].to_numpy()
            axes[0].plot(s, v, color=col, alpha=0.12, lw=0.6)
            axes[0].plot(s, ema(v), color=col, lw=1.6, label=name)
        if "tuning" in c:
            s, v = c["tuning"]["step"].to_numpy(), c["tuning"]["v"].to_numpy()
            axes[1].plot(s, v, "o-", color=col, ms=3, lw=1.4, label=name)
            b = int(np.argmin(v))
            axes[1].plot(s[b], v[b], "*", color=col, ms=12)
            rows += [{"run": name, "step": int(a), "tuning_loss": float(b_)} for a, b_ in zip(s, v, strict=True)]
        if "lr" in c:
            axes[2].plot(c["lr"]["step"], c["lr"]["v"], color=col, lw=1.4, label=name)
    axes[0].set(title="Train loss (BCE, EMA-smoothed)", xlabel="optimizer step", ylabel="loss")
    axes[1].set(title="Tuning loss (natural tuning split; * = best checkpoint)", xlabel="optimizer step")
    axes[2].set(title="Learning rate", xlabel="optimizer step")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    # focus the loss panels on the informative range (skip the first warm-up steps)
    for ax, key in ((axes[0], "train"), (axes[1], "tuning")):
        vals = [curves(rd)[key]["v"].to_numpy() for rd in runs.values() if key in curves(rd)]
        if vals:
            tail = np.concatenate([v[len(v) // 20:] for v in vals])
            lo, hi = np.quantile(tail, 0.005), np.quantile(tail, 0.995)
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.15 * (hi - lo))
    fig.tight_layout()
    fp = out_dir / "training_curves.png"
    fig.savefig(fp, dpi=130)
    plt.close(fig)
    if rows:
        pl.DataFrame(rows).write_csv(out_dir / "training_curves.csv")
    return fp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    print(plot({k: Path(v) for k, v in runs.items()}, a.out_dir))


if __name__ == "__main__":
    main()
