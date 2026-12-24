"""Read an experiment's ``run.yaml`` and resolve its paths.

    python runcfg.py EXP_DIR            # print the resolved config as JSON
    python runcfg.py EXP_DIR --shell    # print `export KEY=value` lines for the SLURM scripts

``run_dir`` may be omitted (or ``latest``): it then resolves to the newest
``data/v<mimic_version>/results/<exp_name>/<date>/<time>`` run that has a checkpoint.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]


def data_root(ver: str) -> Path:
    return PROJECT / "data" if str(ver) == "2.2" else PROJECT / "data" / f"v{ver}"


def load_run(exp_dir: Path) -> dict:
    exp_dir = Path(exp_dir).resolve()
    run = yaml.safe_load((exp_dir / "run.yaml").read_text())
    run["exp_dir"] = str(exp_dir)
    root = data_root(run.get("mimic_version", "3.1"))
    rd = run.get("run_dir")
    if rd in (None, "", "latest") and run.get("exp_name"):
        # Only runs whose training finished (best_model.ckpt is written after fit), so an eval that runs
        # after a failed training (afterany dependency) finds nothing instead of a partial model.
        cands = sorted(p for p in (root / "results" / run["exp_name"]).glob("*/*")
                       if (p / "best_model.ckpt").exists())
        rd = str(cands[-1]) if cands else None
    elif rd:
        rd = str((PROJECT / rd).resolve()) if not Path(rd).is_absolute() else rd
    run["run_dir_resolved"] = rd
    if run.get("labels_dir"):
        run["labels_dir_resolved"] = str((PROJECT / run["labels_dir"]).resolve())
    return run


def main() -> None:
    run = load_run(Path(sys.argv[1]))
    if "--shell" in sys.argv:
        for k in ("id", "exp_name", "mimic_version", "run_dir_resolved", "labels_dir_resolved", "baseline", "train_seed", "n_prompts"):
            v = run.get(k)
            print(f"export RUN_{k.upper()}={shlex.quote(str(v)) if v is not None else ''}")
    else:
        print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
