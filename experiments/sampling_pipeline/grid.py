"""Method A full grid (experiments/sampling/METHOD_A_GRID_PLAN.md): create the run folders of one budget N.

    python grid.py 1M            # writes experiments/sampling/grid/<run>/{run.yaml,sampler.yaml}, prints the run list

Per N: 9 Method A configurations, m x r = {x2, x5} x {1%, 5%, 10%} and x10 x {1%, 2%, 3%} (x10 is infeasible above
r ~ 3.5%), each compared with the Reference of the same N.  For 1M and 10M the Reference is trained here with two
seeds (REF_N<N> and REF_N<N>_s2: sampling and training seed both change, the noise level at that budget); for 5M
it is the existing 00_baseline (3 training seeds + a sampling seed).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
GRID = PROJECT / "experiments" / "sampling" / "grid"
Q0 = PROJECT / "data" / "v3.1" / "reference_q0.parquet"
BUDGETS = {"1M": 1_000_000, "5M": 5_000_000, "10M": 10_000_000}
CONFIGS = [(2, 1), (2, 5), (2, 10), (5, 1), (5, 5), (5, 10), (10, 1), (10, 2), (10, 3)]  # (m, r %)
PILOT = (5, 5)  # run first in each stage
TRAIN_SEED_2 = 140800  # the config default is 140799


def _write(d: Path, run: str, sampler: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.yaml").write_text(run)
    (d / "sampler.yaml").write_text(sampler)


def make(nlabel: str) -> list[str]:
    n = BUDGETS[nlabel]
    runs: list[str] = []
    if nlabel == "5M":
        baseline = "../00_baseline"
    else:
        baseline = f"REF_N{nlabel}"
        for rid, seed, tseed in ((f"REF_N{nlabel}", 1, None), (f"REF_N{nlabel}_s2", 2, TRAIN_SEED_2)):
            _write(GRID / rid, f"""id: {rid}
kind: sampling
title: "Reference sampler, N = {nlabel} prompts, sampling seed {seed}{', training seed ' + str(tseed) if tseed else ''}"
description: |
  Arm 0 at budget N = {nlabel} (METHOD_A_GRID_PLAN.md). The _s2 run changes both seeds: the noise level at this budget.
mimic_version: "3.1"
exp_name: grid_{rid}
run_dir: latest
labels_dir: data/v3.1/grid/{rid}
baseline: {baseline}
n_prompts: {n}
{f'train_seed: {tseed}' if tseed else ''}
""", f"""# Reference sampler, N = {nlabel}, sampling seed {seed}
num_training_examples: {n}
seed: {seed}
strategies: []
plugins: []
""")
            runs.append(rid)
    cfgs = [PILOT] + [c for c in CONFIGS if c != PILOT]
    for m, r in cfgs:
        rid = f"A_N{nlabel}_m{m}_r{r}"
        _write(GRID / rid, f"""id: {rid}
kind: sampling
title: "Method A, N = {nlabel}, m = x{m}, r = {r}%"
description: |
  Rare-event-anchored sampling (research plan Section 6): every code with patient-level training prevalence
  < {r}% gets m x its Reference virtual-anchor rate q0. Compared with the Reference of the same N ({baseline}).
mimic_version: "3.1"
exp_name: grid_{rid}
run_dir: latest
labels_dir: data/v3.1/grid/{rid}
baseline: {baseline}
n_prompts: {n}
""", f"""# Method A grid: N = {nlabel}, m = x{m}, r = {r}%
num_training_examples: {n}
seed: 1
strategies:
  - name: anchoring
    multiplier: {m}
    q0_path: {Q0}
    band_max_prevalence: {r / 100}
    band_min_subjects: 1
    max_per_subject: 1.0e9
    p_outside: 0.0
    bracket_position: true
    exclude_prefixes: [TIMELINE, MEDS_BIRTH]
plugins: []
""")
        runs.append(rid)
    return runs


if __name__ == "__main__":
    for r in make(sys.argv[1]):
        print(GRID / r)
