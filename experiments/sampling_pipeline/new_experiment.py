"""Create a new sampling experiment folder.

    python new_experiment.py NAME                          # the original sampler (a baseline replica)
    python new_experiment.py NAME --new-method METHOD      # + code/METHOD.py from the template, wired in
    python new_experiment.py NAME --strategy NAME [...]    # use already-registered strategies
    python new_experiment.py --list                        # registered strategies

Creates experiments/sampling/NN_NAME/{run.yaml, sampler.yaml, README.md, code/, logs/, results/} with the
next free number, its own training-results name and labels directory.  Then fill in code/METHOD.py and
sampler.yaml, and:
    bash experiments/sampling_pipeline/submit.sh experiments/sampling/NN_NAME labels-only
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SAMPLING = HERE.parent / "sampling"
sys.path.insert(0, str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?")
    ap.add_argument("--new-method", default=None, help="create code/<METHOD>.py from the template")
    ap.add_argument("--strategy", nargs="*", default=[], help="registered strategies to list in sampler.yaml")
    ap.add_argument("--title", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    import strategies as S

    S.load_builtin()
    if a.list or not a.name:
        print("registered strategies:", sorted(S.REGISTRY))
        print("template for a new one:", HERE / "strategies" / "_template.py")
        return
    for s in a.strategy:
        if s not in S.REGISTRY:
            sys.exit(f"unknown strategy {s!r}; registered: {sorted(S.REGISTRY)}")
    nums = [int(m.group(1)) for p in SAMPLING.iterdir() if (m := re.match(r"(\d+)_", p.name))]
    nn = f"{max(nums, default=0) + 1:02d}"
    slug = re.sub(r"[^a-z0-9_]+", "_", a.name.lower()).strip("_")
    exp = SAMPLING / f"{nn}_{slug}"
    if exp.exists():
        sys.exit(f"{exp} exists")
    for d in ("code", "logs", "results"):
        (exp / d).mkdir(parents=True)
    specs = [{"name": s} for s in a.strategy]
    plugins = []
    if a.new_method:
        m = re.sub(r"[^a-z0-9_]+", "_", a.new_method.lower()).strip("_")
        src = (HERE / "strategies" / "_template.py").read_text()
        src = src.replace('@register("my_method")', f'@register("{m}")').replace("class MyMethod", f"class {''.join(w.title() for w in m.split('_'))}")
        src = src.replace("from . import", "from strategies import")
        (exp / "code" / f"{m}.py").write_text(src)
        specs.append({"name": m})
        plugins.append(f"code/{m}.py")
    title = a.title or f"Sampling: {' + '.join(s['name'] for s in specs) or 'original sampler'} ({slug})"
    run = {"id": f"{nn}_{slug}", "kind": "sampling", "title": title, "description": "TODO: what this method changes and why.\n",
           "mimic_version": "3.1", "exp_name": f"s{nn}_{slug}", "run_dir": "latest",
           "labels_dir": f"data/v3.1/multitask_tasks_s{nn}_{slug}", "baseline": "00_baseline"}
    (exp / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False, allow_unicode=True))
    (exp / "sampler.yaml").write_text(
        "# Sampling configuration of this experiment.\n"
        "# - Any key of EveryQuery's sample_multitask_sequences_config.yaml may be overridden here; keys not set\n"
        "#   keep the baseline value (5M contexts, 5 windows, seed 1, the original window distribution).\n"
        "# - `strategies`: the sampling method(s), applied in order; empty = the original sampler.\n"
        "#   Parameters of a strategy go next to its name and arrive as self.params.\n"
        "# - `plugins`: method files of this experiment (paths relative to this file).\n"
        + yaml.safe_dump({"num_training_examples": 5000000, "seed": 1, "strategies": specs, "plugins": plugins},
                         sort_keys=False))
    (exp / "README.md").write_text(
        f"# {run['id']}\n\nTODO: describe the sampling method.\n\n"
        f"1. implement it in `code/` and set its parameters in `sampler.yaml`\n"
        f"2. `bash /home/omerdw/final_project/experiments/sampling_pipeline/submit.sh {exp} labels-only`  (labels + checks, CPU)\n"
        f"3. `bash /home/omerdw/final_project/experiments/sampling_pipeline/submit.sh {exp} train`        (train -> eval)\n")
    print(exp)


if __name__ == "__main__":
    main()
