"""Pluggable training-data sampling strategies for EQ-multitask.

A strategy changes *which training contexts exist*; the labeler (EveryQuery Stage 3M/4M) then labels
them exactly as for the baseline, so every strategy produces correct labels by construction.

The label generator (``generate_labels.py``) runs the reference stages and calls each configured
strategy at two hooks, in the order listed in the experiment's ``sampler.yaml``:

``configure(cfg)``
    Before anything is drawn.  Change the reference sampler's own settings (window distribution,
    boundary / start-code weighting, ...).

``select(state)``
    After Stage 1M (windows) and Stage 2 (reference contexts).  Read / replace ``state.contexts``
    (``subject_id, shard, prediction_time_index``, one row per context, row-aligned with
    ``state.sample``), restrict ``state.allowed_subjects``, write diagnostics to ``state.report`` and
    side tables to ``state.tables``.

Only ``reference`` (the original sampler) ships here; ``_template.py`` documents every hook and field.
Adding a strategy = one file in this folder (or in an experiment's ``code/`` folder, listed under
``plugins:`` in its ``sampler.yaml``) with a class decorated by ``@register("name")``.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl

REGISTRY: dict[str, type[Strategy]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls

    return deco


@dataclass
class SamplerState:
    """Everything a strategy may read or change during label generation."""

    cfg: Any  # merged OmegaConf sampler config
    vocab: Any  # TargetVocabulary
    dist: Any  # BoundaryDistribution (Stage 1M)
    sample: Any  # BoundarySample: windows + clause codes, row-aligned with contexts
    contexts: pl.DataFrame  # (subject_id, shard, prediction_time_index)
    counts: pl.DataFrame  # Stage 0: (subject_id, shard, n_prediction_times), all eligible subjects
    events_dir: Path  # {data_dir}/data/{split}
    artifacts_split_dir: Path  # {out_dir}_artifacts/{split} (Stage 0 maps live here)
    min_pt_index: int
    seed: int
    max_workers: int
    allowed_subjects: np.ndarray | None = None  # None = every eligible subject
    report: dict = field(default_factory=dict)  # strategy name -> JSON-able diagnostics
    tables: dict = field(default_factory=dict)  # file stem -> DataFrame, saved next to the labels

    def rng(self, purpose: str) -> np.random.Generator:
        from every_query.utils.seeds import derive_seed

        return np.random.default_rng(derive_seed(self.seed, purpose))


class Strategy:
    """Base class; override one or both hooks."""

    name: ClassVar[str] = "base"

    def __init__(self, **params):
        self.params = params

    def configure(self, cfg) -> None:  # noqa: B027 - optional hook
        pass

    def select(self, state: SamplerState) -> None:  # noqa: B027 - optional hook
        pass

    def describe(self) -> dict:
        return {"name": self.name, **self.params}


def draw_contexts(counts: pl.DataFrame, n: int, min_pt_index: int, rng: np.random.Generator,
                  subject_weights: np.ndarray | None = None) -> pl.DataFrame:
    """Stage-2 style contexts: a subject (uniform, or ``∝ subject_weights``), then a prediction time
    uniform among its eligible ones.  ``counts`` rows are the candidate subjects."""
    nt = counts["n_prediction_times"].to_numpy().astype(np.int64)
    if subject_weights is None:
        idx = rng.integers(0, counts.height, n)
    else:
        p = np.asarray(subject_weights, dtype=float)
        idx = rng.choice(counts.height, size=n, p=p / p.sum())
    pti = rng.integers(min_pt_index, nt[idx])
    return pl.DataFrame({
        "subject_id": counts["subject_id"].to_numpy()[idx],
        "shard": counts["shard"].to_numpy()[idx],
        "prediction_time_index": pti.astype(np.int64),
    }, schema={"subject_id": counts.schema["subject_id"], "shard": counts.schema["shard"],
               "prediction_time_index": pl.Int64})


def load_builtin() -> None:
    for m in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if not m.name.startswith("_"):
            importlib.import_module(f"{__name__}.{m.name}")


def load_plugin(path: str | Path) -> None:
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"sampling_plugin_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


def build(specs: list[dict], plugins: list[str] = ()) -> list[Strategy]:
    """``[{name: ..., <params>}, ...]`` -> strategy instances (validated)."""
    load_builtin()
    for p in plugins or ():
        load_plugin(p)
    out = []
    for spec in specs or []:
        spec = dict(spec)
        name = spec.pop("name")
        if name not in REGISTRY:
            raise KeyError(f"unknown sampling strategy {name!r}; available: {sorted(REGISTRY)}")
        out.append(REGISTRY[name](**spec))
    return out
