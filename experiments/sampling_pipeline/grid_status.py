"""Live status of the Method A grid: one line per run.

    python grid_status.py 1M            # one stage (or: 1M 5M 10M, or nothing = every stage that exists)
    watch -n 60 python grid_status.py   # refresh every minute

Columns: SLURM state of the run's current job, labels (done / realized multiplier), training progress (step /
total, last training loss, tuning loss per finished epoch, GPU, ETA), and, once the eval is written, Table 7
mean AUROC with its difference to the stage's Reference, to the paper (0.8489) and to XGBoost (0.8965).
"""

from __future__ import annotations

import csv
import re
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
GRID = PROJECT / "experiments" / "sampling" / "grid"
RESULTS = PROJECT / "data" / "v3.1" / "results"
PAPER, XGB = 0.8489, 0.8965
BATCH, EPOCHS = 96, 2


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def job_states(stage_dir: Path) -> dict[str, str]:
    """run id -> state of its newest labels / gpu array task (from the stage's log file names)."""
    runs = [Path(p).name for p in (stage_dir / "runs.txt").read_text().split()]
    ref = (stage_dir / "ref.txt").read_text().split() if (stage_dir / "ref.txt").exists() else []
    rest = (stage_dir / "rest.txt").read_text().split() if (stage_dir / "rest.txt").exists() else []
    jobs: dict[str, list[tuple[str, str]]] = {}
    for f in stage_dir.glob("*.out"):  # labels_<job>_<task>.out, gpu_<job>_<task>.out
        kind, job, task = f.stem.split("_")
        jobs.setdefault(kind, []).append((job, task))
    want = {}
    for kind, lst in jobs.items():
        for job, task in lst:
            want[f"{job}_{task}"] = (kind, job, int(task))
    out = sh(["sacct", "-n", "-X", "-P", "-o", "JobID,State", "-j", ",".join({j for _, j, _ in want.values()})]) if want else ""
    state = {}
    for line in out.splitlines():
        jid, st = (line.split("|") + [""])[:2]
        if jid in want:
            state[jid] = st.split()[0] if st else ""
    res: dict[str, str] = {}
    # Each log names its run (grid/<run>); retries reuse array indices for other runs,
    # so read the name from the log rather than from runs.txt. Newest job wins.
    for jid, (kind, job, task) in sorted(want.items(), key=lambda kv: (kv[1][0] == "gpu", int(kv[1][1]), kv[1][2])):
        with open(stage_dir / f"{kind}_{job}_{task}.out", errors="replace") as fh:
            m = re.search(r"grid/(A_N\w+|REF_N\w+)", fh.read(200_000))
        if m:
            res[m.group(1)] = f"{kind}:{state.get(jid, '?')}"
    return res


def train_progress(run: dict) -> dict:
    exp = f"grid_{run['id']}"
    dirs = sorted((RESULTS / exp).glob("*/*"))
    if not dirs:
        return {}
    d = dirs[-1]
    total = int(run.get("n_prompts", 5_000_000)) * EPOCHS // BATCH
    out = {"total": total, "done": (d / "best_model.ckpt").exists()}
    m = sorted(d.glob("loggers/lightning_logs/version_*/metrics.csv"))
    if m:
        step, loss, tl = 0, None, []
        with m[-1].open() as fh:
            for r in csv.DictReader(fh):
                if r.get("step"):
                    step = max(step, int(r["step"]))
                if r.get("train/loss_step"):
                    loss = float(r["train/loss_step"])
                if r.get("tuning/loss"):
                    tl.append(float(r["tuning/loss"]))
        out.update(step=step, loss=loss, tuning=tl[1:] if len(tl) > 1 else [])  # first row is the step-0 check
        age = time.time() - m[-1].stat().st_ctime  # metrics file created at training start
        if 0 < step < total and age > 60:
            out["eta_h"] = (total - step) * age / step / 3600
    return out


def table7(exp: Path) -> float | None:
    f = exp / "results" / "summary.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text()).get("table7") or {}
    return t.get("mean_auroc")


def stage(nlabel: str) -> None:
    sd = GRID / f"_stage_{nlabel}"
    if not (sd / "runs.txt").exists():
        return
    import yaml
    states = job_states(sd)
    runs = [Path(p) for p in (sd / "runs.txt").read_text().split()]
    ref_dir = runs[0] if runs[0].name.startswith("REF_") else (GRID.parent / "00_baseline")
    ref_auc = table7(ref_dir)
    print(f"\n=== stage N={nlabel}  (Reference {ref_dir.name}: Table 7 "
          f"{'%.4f' % ref_auc if ref_auc else 'pending'}; paper {PAPER}, XGBoost {XGB})")
    print(f"{'run':<18} {'job':<18} {'labels (m real)':<16} {'train':<22} {'loss':>7} {'tuning loss':<15} "
          f"{'gpu':<9} {'T7 AUROC':>8} {'Δref':>7} {'Δpaper':>7} {'ΔXGB':>7}")
    for exp in runs:
        run = yaml.safe_load((exp / "run.yaml").read_text())
        rep = exp / "results" / "sampling_report.json"
        lab = "-"
        if (exp / "results" / "realized_train.summary.json").exists():
            lab = "done"
            if rep.exists():
                mm = _find(json.loads(rep.read_text()), "multiplier_mode")
                if mm:
                    lab = f"done x{mm['realized_aggregate_m']:.2f}"
        tp = train_progress(run)
        tr = "-"
        if tp:
            if tp.get("done"):
                tr = "done"
            elif "step" in tp:
                tr = f"{tp['step']:,}/{tp['total']:,} {100 * tp['step'] / tp['total']:.0f}%"
                if "eta_h" in tp:
                    tr += f" ~{tp['eta_h']:.1f}h"
        loss = f"{tp['loss']:.4f}" if tp.get("loss") is not None else "-"
        tl = " ".join(f"{x:.4f}" for x in tp.get("tuning", [])) or "-"
        g = (exp / "results" / "gpu.txt")
        gpu = g.read_text().split("\t")[0].replace("NVIDIA GeForce ", "") if g.exists() else "-"
        auc = table7(exp) if (exp / "results" / "table7_tasks.csv").exists() else None
        f = (lambda x: f"{x:+.4f}" if x is not None else "-")
        print(f"{exp.name:<18} {states.get(exp.name, '-'):<18} {lab:<16} {tr:<22} {loss:>7} {tl:<15} {gpu:<9} "
              f"{('%.4f' % auc) if auc else '-':>8} {f(auc - ref_auc if auc and ref_auc and exp != ref_dir else None):>7} "
              f"{f(auc - PAPER if auc else None):>7} {f(auc - XGB if auc else None):>7}")


def _find(x, key):
    if isinstance(x, dict):
        if key in x:
            return x[key]
        for v in x.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["1M", "5M", "10M"]):
        stage(n)
