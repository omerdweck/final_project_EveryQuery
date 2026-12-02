"""Rare-event anchoring for the EQ-multitask context sampler (sampling method 1).

The reference sampler (``EQ_generate_multitask_sequences``) draws every training context
patient-uniformly: a subject with probability 1/N, then a prediction time uniformly among that
subject's eligible times (Stage 2).  This module replaces a fraction ``rate`` of those contexts with
*anchored* ones (literature review, Part B, Method A with reference windows):

1. a target code ``c`` is drawn with ``q(c) ∝ π_c ** gamma`` (``gamma < 0`` favours rarer codes),
   where ``π_c`` is the share of eligible training subjects with an eligible occurrence of ``c``;
   the per-code budget is capped at ``max_per_subject`` x that code's eligible subjects;
2. the window and the position are drawn first: one of the context's *finite* windows (start = the
   prediction time or a start delay ``s0``, end = a duration ``d``; drawn by the untouched Stage 1M,
   so window shapes are identical in anchored and reference contexts) is chosen uniformly as the
   anchor window - or, if the context has none, a virtual window ``[pt, pt + h]`` with ``h`` from the
   reference end-duration distribution - and ``U ~ Uniform(0, 1)`` sets the lookback
   ``L = s0 + U * d`` from the event back to the prediction time;
3. a subject is drawn uniformly among those with an occurrence of ``c`` that can host ``L`` (a valid
   prediction time exists at or before ``t_c - L``), then one of that subject's feasible occurrences
   ``t_c`` uniformly - exact sampling, so neither the window nor ``U`` is ever redrawn;
4. the prediction time is always a real eligible Stage 0 prediction time (index
   ``>= min_prediction_times_per_subject``, truncated at death) strictly before ``t_c``, so ``t_c``
   never enters the history.  For an *inside* row the occurrence is drawn among those that have an
   eligible prediction time placing ``t_c`` inside the anchor window, and the prediction time is one
   of the two eligible times around ``t_c - L`` in that range (stochastic rounding, see
   :func:`place_inside`), so the event is inside the window by construction.  A subject with no such
   occurrence is redrawn (window and ``U`` are kept), up to ``max_inside_rounds`` times.  With
   ``bracket_position`` the occurrence must also have eligible prediction times on both sides of
   ``t_c - L`` within the window, which makes ``E[position] = U`` exactly; without it, sparse
   timelines (the only in-window prediction time just before ``t_c``) push events to the window start;
5. safeguard 3 of the review: a share ``p_outside`` of the rows that have a finite anchor window
   place the event deliberately *after* the window end, ``L = s0 + d + V d`` with ``V ~ U(0, 1)``
   (prediction time: the latest eligible one ``<= t_c - L``, so the event stays outside), so being
   anchored never implies a positive label in the anchor window;
6. a row keeps its reference context only when no subject can host its lookback.

Only *which* ``(subject, prediction_time)`` rows exist changes.  Windows, conditioning codes and every
label bit are produced afterwards by the unchanged Stage 3M / 4M code, so labels are exact.

Codes are split into a randomly chosen, prevalence-stratified **target** set (anchored) and the
remaining **control** codes of the same prevalence band (not anchored), so the effect of anchoring
can be estimated as a within-model contrast between the two groups.
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

DAY_US = 86_400_000_000
SID = "subject_id"
PT_INDEX = "prediction_time_index"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorConfig:
    """Settings of the anchored context sampler; ``rate == 0`` disables it entirely."""

    rate: float = 0.0
    gamma: float = -0.5
    band_min_subjects: int = 100
    band_max_subjects: int = 2000  # exclusive
    band_max_prevalence: float | None = None  # if set: band = n_subjects < this x eligible subjects
    p_outside: float = 0.0  # share of finite-window anchors placed after the window end
    max_inside_rounds: int = 5  # subject redraws for inside rows before the event may fall outside
    # True: an occurrence is eligible only if eligible prediction times bracket the target t_c - L inside
    # the window, so stochastic rounding makes E[position] = U per row (uniform position, review safeguard
    # 2). False (run 01): any in-window prediction time; sparse timelines then skew the event to the start.
    bracket_position: bool = False
    num_target_codes: int = 1000
    target_seed: int = 0
    n_strata: int = 10
    max_per_subject: float = 10.0
    exclude_prefixes: tuple[str, ...] = ("TIMELINE", "MEDS_BIRTH")
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, m) -> AnchorConfig:
        m = dict(m or {})
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kw = {k: v for k, v in m.items() if k in known}
        if "exclude_prefixes" in kw:
            kw["exclude_prefixes"] = tuple(str(p) for p in (kw["exclude_prefixes"] or ()))
        cfg = cls(**kw, extra={k: v for k, v in m.items() if k not in known})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"anchoring.rate must be in [0, 1], got {self.rate}")
        if self.band_min_subjects < 1 or self.band_max_subjects <= self.band_min_subjects:
            raise ValueError("anchoring band must satisfy 1 <= band_min_subjects < band_max_subjects")
        if self.num_target_codes < 1:
            raise ValueError("anchoring.num_target_codes must be >= 1")
        if self.max_per_subject <= 0:
            raise ValueError("anchoring.max_per_subject must be > 0")
        if self.n_strata < 1:
            raise ValueError("anchoring.n_strata must be >= 1")
        if not 0.0 <= self.p_outside < 1.0:
            raise ValueError(f"anchoring.p_outside must be in [0, 1), got {self.p_outside}")
        if self.band_max_prevalence is not None and not 0.0 < self.band_max_prevalence <= 1.0:
            raise ValueError("anchoring.band_max_prevalence must be in (0, 1]")
        if self.max_inside_rounds < 0:
            raise ValueError("anchoring.max_inside_rounds must be >= 0")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["exclude_prefixes"] = list(self.exclude_prefixes)
        return d


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def stratified_target_selection(
    codes: list[str], n_subjects: np.ndarray, num_targets: int, n_strata: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick ``num_targets`` codes at random, stratified by quantiles of ``log(n_subjects)``.

    Returns ``(is_target, stratum)`` aligned with ``codes``.  Each stratum contributes in proportion
    to its size (largest-remainder rounding), so targets and controls share the prevalence
    distribution.  If the band holds no more than ``num_targets`` codes, every code is a target.

    Examples:
        >>> t, s = stratified_target_selection(list("abcdefgh"), np.arange(1, 9) * 10, 4, 2, 0)
        >>> int(t.sum()), int(t[s == 0].sum()), int(t[s == 1].sum())
        (4, 2, 2)
    """
    n = len(codes)
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, int)
    logn = np.log(np.asarray(n_subjects, dtype=float))
    if n_strata > 1 and n > n_strata:
        edges = np.quantile(logn, np.linspace(0, 1, n_strata + 1)[1:-1])
        stratum = np.searchsorted(edges, logn, side="right")
    else:
        stratum = np.zeros(n, int)
    if num_targets >= n:
        return np.ones(n, bool), stratum
    sizes = np.bincount(stratum, minlength=stratum.max() + 1)
    quota = sizes / n * num_targets
    k = np.floor(quota).astype(int)
    rest = num_targets - k.sum()
    if rest > 0:
        order = np.argsort(-(quota - k), kind="stable")
        k[order[:rest]] += 1
    rng = np.random.default_rng(seed)
    is_target = np.zeros(n, bool)
    for s, ks in enumerate(k):
        members = np.flatnonzero(stratum == s)
        if ks:
            is_target[rng.choice(members, size=ks, replace=False)] = True
    return is_target, stratum


def waterfill_allocation(weights: np.ndarray, caps: np.ndarray, total: float) -> np.ndarray:
    """Split ``total`` proportionally to ``weights`` subject to per-item ``caps`` (water-filling).

    Items that hit their cap keep it; the excess is redistributed over the rest in proportion to their
    weights.  If ``sum(caps) < total`` every item ends at its cap.

    Examples:
        >>> waterfill_allocation(np.array([1., 1.]), np.array([10., 10.]), 10).tolist()
        [5.0, 5.0]
        >>> waterfill_allocation(np.array([3., 1.]), np.array([2., 10.]), 8).tolist()
        [2.0, 6.0]
        >>> waterfill_allocation(np.array([1., 1.]), np.array([1., 2.]), 10).tolist()
        [1.0, 2.0]
    """
    w = np.asarray(weights, dtype=float)
    cap = np.asarray(caps, dtype=float)
    a = np.zeros_like(w)
    free = (w > 0) & (cap > 0)
    left = float(min(total, cap[free].sum()))
    for _ in range(len(w) + 1):
        if left <= 1e-9 or not free.any():
            break
        share = left * np.where(free, w, 0.0) / w[free].sum()
        new = np.minimum(a + share, cap)
        left -= float((new - a).sum())
        a = new
        free = free & (a < cap - 1e-9)
    return a


def integer_allocation(expected: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Round an expected allocation to integers with the same total (multinomial on the fractions)."""
    expected = np.asarray(expected, dtype=float)
    base = np.floor(expected).astype(np.int64)
    rest = int(round(expected.sum())) - int(base.sum())
    frac = expected - base
    if rest > 0 and frac.sum() > 0:
        base += rng.multinomial(rest, frac / frac.sum())
    return base


def choose_anchor_slots(
    start_durations: np.ndarray, durations: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: a uniformly chosen finite window ``(slot, s0, d)``; ``slot = -1`` when there is none.

    A window is finite when its start is the prediction time (``0``) or a positive delay and its end is
    a duration (not the ``-1`` event sentinel).  ``u`` is one uniform draw per row.

    Examples:
        >>> sd = np.array([[0., -1., 5.], [-1., -1., -1.]]); d = np.array([[3., 7., -1.], [2., 2., 2.]])
        >>> slot, s0, dd = choose_anchor_slots(sd, d, np.array([0.9, 0.5]))
        >>> slot.tolist(), s0.tolist(), dd.tolist()
        ([0, -1], [0.0, 0.0], [3.0, 0.0])
    """
    finite = (start_durations >= 0) & (durations >= 0)
    n_fin = finite.sum(axis=1)
    pick = np.minimum((u * n_fin).astype(np.int64), np.maximum(n_fin - 1, 0))
    # position of the pick-th finite slot in each row
    csum = np.cumsum(finite, axis=1)
    slot = np.where(n_fin > 0, np.argmax(csum > pick[:, None], axis=1), -1)
    rows = np.arange(len(slot))
    safe = np.maximum(slot, 0)
    s0 = np.where(slot >= 0, start_durations[rows, safe], 0.0).astype(np.float64)
    d = np.where(slot >= 0, durations[rows, safe], 0.0).astype(np.float64)
    return slot, s0, d


# ---------------------------------------------------------------------------
# Shard workers
# ---------------------------------------------------------------------------


def _first_valid_times(pt_map_fp: Path, min_pt_index: int) -> pl.DataFrame:
    return (
        pl.read_parquet(pt_map_fp, columns=[SID, PT_INDEX, "time"])
        .filter(pl.col(PT_INDEX) == min_pt_index)
        .select(SID, pl.col("time").alias("_t0"))
    )


def _eligible_occurrences(events_fp: Path, pt_map_fp: Path, min_pt_index: int, codes: list[str],
                          allowed=None) -> pl.DataFrame:
    """``(code, subject_id, time)`` occurrences of ``codes`` with a valid prediction time strictly before.

    ``allowed`` (optional array of subject ids) restricts the subjects, e.g. under a patient fraction.
    """
    ev = (
        pl.read_parquet(events_fp, columns=[SID, "time", "code"])
        .filter(pl.col("time").is_not_null() & pl.col("code").is_in(codes))
        .with_columns(pl.col("time").cast(pl.Datetime("us")))
    )
    if allowed is not None:
        ev = ev.filter(pl.col(SID).is_in(pl.Series(np.asarray(allowed, dtype=np.int64)).implode()))
    first = _first_valid_times(pt_map_fp, min_pt_index)
    return (
        ev.join(first, on=SID, how="inner")
        .filter(pl.col("time") > pl.col("_t0"))
        .select("code", SID, "time")
    )


def scan_shard(args: tuple) -> pl.DataFrame:
    """Pass 1: per code, how many subjects of this shard have >= 1 eligible occurrence."""
    shard, events_fp, pt_map_fp, min_pt_index, codes, allowed = args
    occ = _eligible_occurrences(Path(events_fp), Path(pt_map_fp), min_pt_index, codes, allowed)
    return (
        occ.group_by("code")
        .agg(pl.col(SID).n_unique().alias("n_subjects"), pl.len().alias("n_occurrences"))
        .with_columns(pl.lit(str(shard)).alias("shard"))
    )


def subject_slack_shard(args: tuple) -> pl.DataFrame:
    """Pass 1b: per (target code, subject) of this shard, the longest lookback it can host.

    ``slack_us`` = latest eligible occurrence - first valid prediction time: an anchored row with
    lookback ``L`` can use this subject iff ``slack_us >= L``.
    """
    shard, events_fp, pt_map_fp, min_pt_index, codes, allowed = args
    occ = _eligible_occurrences(Path(events_fp), Path(pt_map_fp), min_pt_index, codes, allowed)
    t0 = _first_valid_times(Path(pt_map_fp), min_pt_index)
    return (
        occ.join(t0, on=SID, how="inner")
        .group_by("code", SID)
        .agg((pl.col("time").max().cast(pl.Int64) - pl.col("_t0").first().cast(pl.Int64)).alias("slack_us"))
        .with_columns(pl.lit(str(shard)).alias("shard"))
    )


def anchor_shard(args: tuple) -> pl.DataFrame:
    """Pass 2: for rows whose subject is already drawn, pick the occurrence and snap the prediction time.

    ``rows`` columns: ``_row``, ``anchor_code``, ``subject_id``, ``lookback_us`` (plus pass-through
    columns).  The occurrence ``t_c`` is uniform among the subject's occurrences of the code with
    ``t_c - L >= T0`` (``T0`` = first valid prediction time; the subject was drawn so that at least one
    exists), and the prediction time is the latest valid one ``<= t_c - L``.
    """
    shard, events_fp, pt_map_fp, min_pt_index, rows, seed, bracket = args
    rng = np.random.default_rng(seed)
    codes = rows["anchor_code"].unique().to_list()
    pairs = rows.select(pl.col("anchor_code").alias("code"), SID).unique()
    occ = _eligible_occurrences(Path(events_fp), Path(pt_map_fp), min_pt_index, codes).join(
        pairs, on=["code", SID], how="semi"
    )
    t0 = _first_valid_times(Path(pt_map_fp), min_pt_index)
    per = (
        occ.join(t0, on=SID, how="inner")
        .group_by("code", SID)
        .agg(pl.col("time").cast(pl.Int64).sort().alias("_times"), pl.col("_t0").first().cast(pl.Int64).alias("_t0i"))
    )
    times = {(c, s): (np.asarray(t, np.int64), int(t0i)) for c, s, t, t0i in per.iter_rows()}
    pt = (
        pl.read_parquet(pt_map_fp, columns=[SID, PT_INDEX, "time"])
        .filter((pl.col(PT_INDEX) >= min_pt_index) & pl.col(SID).is_in(pairs[SID].unique().implode()))
        .with_columns(pl.col("time").cast(pl.Datetime("us")).cast(pl.Int64).alias("_t"))
        .sort(SID, "_t")
        .group_by(SID, maintain_order=True)
        .agg(pl.col("_t"), pl.col(PT_INDEX))
    )
    pt_by_sid = {s: (np.asarray(t, np.int64), np.asarray(i, np.int64)) for s, t, i in pt.iter_rows()}

    n = rows.height
    u = rng.random(n)
    v = rng.random(n)
    L = rows["lookback_us"].to_numpy()
    s0_us = (rows["s0_days"].to_numpy() * DAY_US).astype(np.int64)
    d_us = (rows["d_days"].to_numpy() * DAY_US).astype(np.int64)
    strict = rows["strict_inside"].to_numpy()
    pti = np.full(n, -1, np.int64)
    tc = np.zeros(n, np.int64)
    ptt = np.zeros(n, np.int64)
    status = np.full(n, "fallback", dtype=object)
    for r, (code, sid) in enumerate(zip(rows["anchor_code"].to_list(), rows[SID].to_list(), strict=True)):
        tt, t0i = times[(code, sid)]
        pts, idx = pt_by_sid[sid]
        if strict[r]:
            p = place_inside(tt, pts, int(s0_us[r]), int(d_us[r]), int(L[r]), float(u[r]), float(v[r]), bracket)
            if p is None:  # no occurrence of this subject can sit inside the window: redraw the subject
                status[r] = "retry"
                continue
            j, p = p
            t_c = int(tt[j])
        else:
            j0 = int(np.searchsorted(tt, t0i + L[r], side="left"))
            if j0 >= len(tt):  # cannot happen when the subject was drawn from the feasible set
                continue
            t_c = int(tt[j0 + min(int(u[r] * (len(tt) - j0)), len(tt) - j0 - 1)])
            p = int(np.searchsorted(pts, t_c - L[r], side="right")) - 1
        pti[r], tc[r], ptt[r], status[r] = idx[p], t_c, pts[p], "ok"
    ok = status == "ok"
    start = ptt + s0_us
    inside = (tc > start) & (tc < start + d_us)
    position = np.where(d_us > 0, (tc - start) / np.maximum(d_us, 1), np.nan)
    finite = rows["anchor_slot"].to_numpy() >= 0
    out = rows.with_columns(
        pl.Series(PT_INDEX, pti, dtype=pl.Int64),
        pl.Series("anchor_time", tc, dtype=pl.Int64).cast(pl.Datetime("us")),
        pl.Series("prediction_time", ptt, dtype=pl.Int64).cast(pl.Datetime("us")),
        pl.Series("status", status.astype(str)),
        pl.Series("anchor_inside", inside, dtype=pl.Boolean),
        pl.Series("anchor_position", position, dtype=pl.Float64),
        pl.Series("_ok", ok),
        pl.Series("_fin", ok & finite),
    )
    return out.with_columns(
        *[pl.when(pl.col("_ok")).then(pl.col(c)).otherwise(None).alias(c)
          for c in (PT_INDEX, "anchor_time", "prediction_time")],
        *[pl.when(pl.col("_fin")).then(pl.col(c)).otherwise(None).alias(c)
          for c in ("anchor_inside", "anchor_position")],
    ).drop("_ok", "_fin")


def place_inside(tt: np.ndarray, pts: np.ndarray, s0: int, d: int, L: int, u: float, v: float = 0.5,
                 bracket: bool = False):
    """Inside placement for one (code, subject): ``(occurrence index, prediction-time index)`` or None.

    The occurrence ``t_c`` is uniform among those with an eligible prediction time in the open range
    ``(t_c - s0 - d, t_c - s0)`` (i.e. ``t_c`` strictly inside the anchor window).  The prediction time
    is one of the two eligible times around the target ``t_c - L``, chosen by stochastic rounding (``v``):
    the later one with probability ``(target - earlier) / (later - earlier)``, so that ``E[pt] = target``
    and the realized position is unbiased for ``U`` (plain nearest / previous snapping skews it).  When
    only one neighbour lies in the range, that one is used.

    Examples:
        >>> pts = np.array([0, 10, 20, 30, 40]); tt = np.array([25, 100])
        >>> place_inside(tt, pts, 0, 10, 4, 0.0, 0.5)  # only t=25 fits; target 21 -> pt 20 (p=0.9) or 30 (out)
        (0, 2)
        >>> place_inside(np.array([100]), pts, 0, 10, 4, 0.0) is None
        True
    """
    a = np.searchsorted(pts, tt - s0 - d, side="right")
    b = np.searchsorted(pts, tt - s0, side="left")
    if bracket:  # both neighbours of the target t - L must lie in the window range
        k_all = np.searchsorted(pts, tt - L, side="right") - 1
        good = np.flatnonzero((k_all >= a) & (k_all + 1 < b))
    else:
        good = np.flatnonzero(b > a)
    if not len(good):
        return None
    j = int(good[min(int(u * len(good)), len(good) - 1)])
    lo, hi = int(a[j]), int(b[j])
    target = int(tt[j]) - L
    k = int(np.searchsorted(pts, target, side="right")) - 1  # latest <= target
    in_lo, in_hi = lo <= k < hi, lo <= k + 1 < hi
    if in_lo and in_hi:
        gap = int(pts[k + 1]) - int(pts[k])
        p = k + 1 if gap > 0 and v < (target - int(pts[k])) / gap else k
    elif in_lo or in_hi:
        p = k if in_lo else k + 1
    else:  # target exactly at the window start edge: nearest end of the range
        p = min((lo, hi - 1), key=lambda q: abs(int(pts[q]) - target))
    return j, p


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _map(fn, jobs: list, max_workers: int) -> list:
    if max_workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    # "spawn", as the repository's own Stage 4M pool: forking a process that already initialised polars'
    # thread pool deadlocks the children.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs)), mp_context=ctx) as ex:
        return list(ex.map(fn, jobs))


def apply_anchoring(
    acfg: AnchorConfig,
    contexts: pl.DataFrame,
    start_durations: np.ndarray,
    durations: np.ndarray,
    *,
    events_dir: Path,
    artifacts_split_dir: Path,
    candidate_codes: list[str],
    min_pt_index: int,
    duration_min: float,
    duration_max: float,
    duration_distribution: str,
    seed: int,
    max_workers: int,
    allowed_subjects=None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """Replace a ``rate`` fraction of ``contexts`` rows with anchored contexts.

    Args:
        contexts: Stage 2 output ``(subject_id, shard, prediction_time_index)``, row-aligned with the
            Stage 1M sample whose ``start_durations`` / ``durations`` are passed alongside.
        events_dir: ``{data_dir}/data/{split}``.
        artifacts_split_dir: ``{artifacts}/{split}`` holding the Stage 0 ``_prediction_times`` map and
            ``_prediction_time_counts.parquet``.
        candidate_codes: Codes that may be anchored (observable, non-PAD, timed; prefix exclusions are
            applied here).

    Returns:
        ``(contexts, anchors, code_groups, summary)``.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = contexts.height
    counts = pl.read_parquet(artifacts_split_dir / "_prediction_time_counts.parquet")
    if allowed_subjects is not None:
        counts = counts.filter(pl.col(SID).is_in(pl.Series(np.asarray(allowed_subjects, dtype=np.int64)).implode()))
    n_eligible_subjects = counts.height
    shards = sorted(counts["shard"].unique().to_list())
    pt_dir = artifacts_split_dir / "_prediction_times"

    excl = tuple(acfg.exclude_prefixes)
    codes = [c for c in candidate_codes if not (excl and c.startswith(excl))]

    # Pass 1: eligible subjects per code (subjects never span shards, so shard counts add up).
    shard_subj = {s: g[SID].to_numpy() for (s,), g in counts.group_by("shard")} if allowed_subjects is not None else {}
    jobs = [(s, events_dir / f"{s}.parquet", pt_dir / f"{s}.parquet", min_pt_index, codes, shard_subj.get(s)) for s in shards]
    per_shard = pl.concat(_map(scan_shard, jobs, max_workers), how="vertical")
    totals = (
        per_shard.group_by("code")
        .agg(pl.col("n_subjects").sum(), pl.col("n_occurrences").sum())
        .with_columns((pl.col("n_subjects") / n_eligible_subjects).alias("pi"))
        .sort("code")
    )
    logger.info("Anchoring pass 1: %s codes with eligible occurrences across %s shards (%.1fs).",
                f"{totals.height:,}", len(shards), time.perf_counter() - t_start)

    band_max = (acfg.band_max_prevalence * n_eligible_subjects if acfg.band_max_prevalence is not None
                else acfg.band_max_subjects)
    band = totals.filter(
        (pl.col("n_subjects") >= acfg.band_min_subjects) & (pl.col("n_subjects") < band_max)
    ).sort("code")
    is_target, stratum = stratified_target_selection(
        band["code"].to_list(), band["n_subjects"].to_numpy(), acfg.num_target_codes, acfg.n_strata,
        acfg.target_seed,
    )
    band = band.with_columns(
        pl.Series("stratum", stratum, dtype=pl.Int32),
        pl.Series("group", np.where(is_target, "target", "control")),
    )
    targets = band.filter(pl.col("group") == "target")
    if targets.height < acfg.num_target_codes:
        logger.warning("Band holds only %d codes; all are targets and there are no controls.", targets.height)

    # Budget: Bernoulli(rate) rows, split over targets by q ∝ pi^gamma with per-code caps.
    is_anchor = rng.random(n) < acfg.rate
    anchor_rows = np.flatnonzero(is_anchor)
    rng.shuffle(anchor_rows)
    n_anchor_rows = int(anchor_rows.size)
    w = np.power(targets["pi"].to_numpy(), acfg.gamma)
    caps = acfg.max_per_subject * targets["n_subjects"].to_numpy().astype(float)
    expected = waterfill_allocation(w, caps, n_anchor_rows)
    m = integer_allocation(expected, rng)
    targets = targets.with_columns(
        pl.Series("q_weight", w / w.sum()),
        pl.Series("expected_anchors", expected),
        pl.Series("allocated_anchors", m),
        pl.Series("cap", caps),
    )
    n_placed = int(m.sum())
    logger.info("Anchoring budget: %s anchored rows (rate %.2f), %s placed over %d targets, %s unplaced "
                "(caps); %d codes at cap.", f"{n_anchor_rows:,}", acfg.rate, f"{n_placed:,}", targets.height,
                f"{n_anchor_rows - n_placed:,}", int((expected >= caps - 1e-6).sum()))

    # Rows: which anchored row gets which target code, and its anchor window / position.
    code_id = np.repeat(np.arange(targets.height), m)
    rng.shuffle(code_id)
    rows_used = anchor_rows[: len(code_id)]
    P = len(rows_used)
    slot, s0, d = choose_anchor_slots(start_durations[rows_used], durations[rows_used], rng.random(P))
    virtual = slot < 0
    if virtual.any():  # virtual window from the reference end-duration distribution
        if duration_distribution == "log-uniform":
            h = np.exp(rng.uniform(np.log(duration_min), np.log(duration_max), int(virtual.sum())))
        else:
            h = rng.uniform(duration_min, duration_max, int(virtual.sum()))
        d[virtual] = h
    U = rng.random(P)
    # Safeguard 3: a share p_outside of the finite-window rows places the event after the window end.
    outside = (~virtual) & (rng.random(P) < acfg.p_outside)
    V = rng.random(P)
    lookback_days = np.where(outside, s0 + d + V * d, s0 + U * d)
    lookback = np.maximum((lookback_days * DAY_US).astype(np.int64), 1)
    strict_inside = ~virtual & ~outside

    # Pass 1b + global subject draw: uniform among ALL subjects of the cohort whose latest occurrence of
    # the code can host the row's lookback (drawing per shard would shrink the pool to a handful).
    target_codes = targets["code"].to_list()
    jobs = [(s, events_dir / f"{s}.parquet", pt_dir / f"{s}.parquet", min_pt_index, target_codes, shard_subj.get(s))
            for s in shards]
    slack = (
        pl.concat(_map(subject_slack_shard, jobs, max_workers), how="vertical")
        .join(targets.select("code").with_row_index("_cid"), on="code", how="inner")
        .sort("_cid", "slack_us")
    )
    cid_all = slack["_cid"].to_numpy()
    sl_all, sid_all, sh_all = slack["slack_us"].to_numpy(), slack[SID].to_numpy(), slack["shard"].to_numpy()
    sbounds = np.searchsorted(cid_all, np.arange(targets.height + 1))

    def draw_subjects(cids: np.ndarray, lb: np.ndarray):
        """Per row: a subject uniform among those whose latest occurrence of the code can host ``lb``."""
        m_ = len(cids)
        sid_ = np.full(m_, -1, np.int64)
        shard_ = np.full(m_, None, dtype=object)
        nf_ = np.zeros(m_, np.int64)
        u_ = rng.random(m_)
        order_ = np.argsort(cids, kind="stable")
        bounds_ = np.searchsorted(cids[order_], np.arange(targets.height + 1))
        for c in range(targets.height):
            rr = order_[bounds_[c]:bounds_[c + 1]]
            if not len(rr):
                continue
            lo, hi = sbounds[c], sbounds[c + 1]
            first_ok = np.searchsorted(sl_all[lo:hi], lb[rr], side="left")
            nf = (hi - lo) - first_ok
            k = lo + first_ok + np.minimum((u_[rr] * nf).astype(np.int64), np.maximum(nf - 1, 0))
            good = nf > 0
            sid_[rr[good]] = sid_all[k[good]]
            shard_[rr[good]] = sh_all[k[good]]
            nf_[rr] = nf
        return sid_, shard_, nf_

    sid, shard_of, n_feasible = draw_subjects(code_id, lookback)
    schema = {"_row": pl.Int64, "_cid": pl.Int64, "anchor_code": pl.Utf8, SID: pl.Int64, "shard": pl.Utf8,
              "anchor_slot": pl.Int32, "s0_days": pl.Float64, "d_days": pl.Float64, "anchor_U": pl.Float64,
              "anchor_outside_intended": pl.Boolean, "strict_inside": pl.Boolean, "lookback_us": pl.Int64,
              "n_feasible_subjects": pl.Int64, "inside_round": pl.Int32, "bracketed": pl.Boolean}
    plan = pl.DataFrame(
        {
            "_row": rows_used.astype(np.int64),
            "_cid": code_id.astype(np.int64),
            "anchor_code": [target_codes[i] for i in code_id],
            SID: sid,
            "shard": shard_of,
            "anchor_slot": slot.astype(np.int32),
            "s0_days": s0.astype(np.float64),
            "d_days": d.astype(np.float64),
            "anchor_U": U,
            "anchor_outside_intended": outside,
            "strict_inside": strict_inside,
            "lookback_us": lookback,
            "n_feasible_subjects": n_feasible,
            "inside_round": np.zeros(P, np.int32),
            "bracketed": np.zeros(P, bool),
        },
        schema=schema,
    )

    # Pass 2: per shard, pick the occurrence and the prediction time.  Inside rows whose subject has no
    # occurrence that fits are redrawn (new subject, same window and U).  Schedule: with bracket_position,
    # max_inside_rounds rounds with bracketing, then max_inside_rounds rounds without it (still inside the
    # window); finally one round placed like the outside rows (the event may then fall outside).
    def place(rows: pl.DataFrame, bracket: bool) -> pl.DataFrame:
        jobs_ = []
        for i, s in enumerate(shards):
            part = rows.filter(pl.col("shard") == s)
            if part.height:
                jobs_.append((s, events_dir / f"{s}.parquet", pt_dir / f"{s}.parquet", min_pt_index, part,
                              int(rng.integers(0, 2**63 - 1)) ^ i, bracket))
        return pl.concat(_map(anchor_shard, jobs_, max_workers), how="diagonal_relaxed") if jobs_ else rows.clear()

    def no_subject_rows(rows: pl.DataFrame) -> pl.DataFrame:
        return rows.with_columns(
            pl.lit(None, dtype=pl.Int64).alias(SID),
            pl.lit(None, dtype=pl.Int64).alias(PT_INDEX),
            pl.lit(None, dtype=pl.Datetime("us")).alias("anchor_time"),
            pl.lit(None, dtype=pl.Datetime("us")).alias("prediction_time"),
            pl.lit("fallback").alias("status"),
            pl.lit(None, dtype=pl.Boolean).alias("anchor_inside"),
            pl.lit(None, dtype=pl.Float64).alias("anchor_position"),
        )

    done = [no_subject_rows(plan.filter(pl.col(SID) < 0))]
    pending = plan.filter(pl.col(SID) >= 0)
    n_redraws = 0
    R = acfg.max_inside_rounds
    schedule = ([True] * R if acfg.bracket_position else []) + [False] * R  # bracket flag per strict round
    for rnd in range(len(schedule) + 1):
        if not pending.height:
            break
        last = rnd == len(schedule)
        if last:
            pending = pending.with_columns(pl.lit(False).alias("strict_inside"))
        bracket = False if last else schedule[rnd]
        res = place(pending.with_columns(pl.lit(rnd, dtype=pl.Int32).alias("inside_round"),
                                         pl.lit(bracket).alias("bracketed")), bracket)
        done.append(res.filter(pl.col("status") != "retry"))
        retry = res.filter(pl.col("status") == "retry").select(list(schema))
        if not retry.height:
            break
        n_redraws += retry.height
        nsid, nshard, nnf = draw_subjects(retry["_cid"].to_numpy(), retry["lookback_us"].to_numpy())
        retry = retry.with_columns(pl.Series(SID, nsid, dtype=pl.Int64), pl.Series("shard", nshard, dtype=pl.Utf8),
                                   pl.Series("n_feasible_subjects", nnf, dtype=pl.Int64))
        done.append(no_subject_rows(retry.filter(pl.col(SID) < 0)))
        pending = retry.filter(pl.col(SID) >= 0)
    anchors = pl.concat(done, how="diagonal_relaxed").sort("_row").drop("_cid")
    ok = anchors.filter(pl.col("status") == "ok")

    # Overwrite the anchored rows; every other row keeps its reference context.
    if ok.height:
        repl = ok.select(
            pl.col("_row"),
            pl.col(SID).cast(contexts.schema[SID]).alias("_sid"),
            pl.col("shard").cast(contexts.schema["shard"]).alias("_shard"),
            pl.col(PT_INDEX).cast(contexts.schema[PT_INDEX]).alias("_pti"),
        )
        contexts = (
            contexts.with_row_index("_row")
            .with_columns(pl.col("_row").cast(pl.Int64))
            .join(repl, on="_row", how="left")
            .with_columns(
                pl.coalesce("_sid", SID).alias(SID),
                pl.coalesce("_shard", "shard").alias("shard"),
                pl.coalesce("_pti", PT_INDEX).alias(PT_INDEX),
            )
            .sort("_row")
            .select(contexts.columns)
        )

    code_groups = band.join(
        targets.select("code", "q_weight", "expected_anchors", "allocated_anchors", "cap"), on="code", how="left"
    )
    if ok.height:
        realized = ok.group_by("anchor_code").agg(
            pl.len().alias("realized_anchors"), pl.col(SID).n_unique().alias("anchored_subjects")
        )
        code_groups = code_groups.join(realized, left_on="code", right_on="anchor_code", how="left")
    summary = _summarize(acfg, n, n_eligible_subjects, totals, band, targets, n_anchor_rows, n_placed, anchors,
                         ok, time.perf_counter() - t_start)
    summary["band_max_subjects_effective"] = float(band_max)
    summary["n_inside_subject_redraws"] = int(n_redraws)
    if ok.height:
        strict_rows = ok.filter((pl.col("anchor_slot") >= 0) & ~pl.col("anchor_outside_intended"))
        if strict_rows.height:
            summary["frac_inside_rows_bracketed"] = float(strict_rows["bracketed"].mean())
            summary["frac_inside_rows_unconstrained_fallback"] = float(
                (strict_rows["inside_round"] == len(schedule)).mean())
    if ok.height:  # timeline-density tilt: prediction times per subject, anchored rows vs. eligible subjects
        npt = ok.select(SID).join(counts.select(SID, "n_prediction_times"), on=SID, how="left")["n_prediction_times"]
        summary["pred_times_per_subject"] = {
            "anchored_rows_median": float(npt.median()), "anchored_rows_mean": float(npt.mean()),
            "eligible_subjects_median": float(counts["n_prediction_times"].median()),
            "eligible_subjects_mean": float(counts["n_prediction_times"].mean())}
        fin = ok.filter((pl.col("anchor_slot") >= 0) & ~pl.col("anchor_outside_intended") & pl.col("anchor_inside"))
        if fin.height:
            summary["mean_abs_position_minus_U"] = float((fin["anchor_position"] - fin["anchor_U"]).abs().mean())
    return contexts, anchors, code_groups, summary


def _summarize(acfg, n, n_eligible_subjects, totals, band, targets, n_anchor_rows, n_placed, anchors, ok, secs):
    s: dict = {
        "config": acfg.as_dict(),
        "n_contexts": int(n),
        "n_eligible_subjects": int(n_eligible_subjects),
        "n_codes_with_eligible_occurrences": int(totals.height),
        "n_band_codes": int(band.height),
        "n_target_codes": int(targets.height),
        "n_control_codes": int(band.height - targets.height),
        "n_anchor_rows_drawn": int(n_anchor_rows),
        "n_anchors_placed": int(n_placed),
        "n_anchors_unplaced_caps": int(n_anchor_rows - n_placed),
        "n_targets_at_cap": int((targets["expected_anchors"] >= targets["cap"] - 1e-6).sum()),
        "seconds": round(secs, 1),
    }
    if anchors.height:
        s["n_anchored_ok"] = int(ok.height)
        s["n_fallback_to_reference"] = int(anchors.height - ok.height)
        s["realized_anchor_rate"] = ok.height / n
    if ok.height:
        s["frac_virtual_window"] = float((ok["anchor_slot"] < 0).mean())
        fin = ok.filter(pl.col("anchor_slot") >= 0)
        s["frac_inside_anchor_window"] = float(fin["anchor_inside"].mean()) if fin.height else None
        intended_in = fin.filter(~pl.col("anchor_outside_intended"))
        intended_out = fin.filter(pl.col("anchor_outside_intended"))
        s["frac_outside_intended"] = float(fin["anchor_outside_intended"].mean()) if fin.height else None
        s["frac_inside_when_intended_inside"] = (float(intended_in["anchor_inside"].mean())
                                                 if intended_in.height else None)
        s["frac_inside_when_intended_outside"] = (float(intended_out["anchor_inside"].mean())
                                                  if intended_out.height else None)
        pos = intended_in.filter(pl.col("anchor_inside"))["anchor_position"].to_numpy()
        if pos.size:
            s["realized_position_deciles"] = np.histogram(pos, bins=10, range=(0, 1))[0].tolist()
            s["realized_position_mean"] = float(pos.mean())
            s["drawn_U_mean_inside_rows"] = float(intended_in["anchor_U"].mean())
        nf = ok["n_feasible_subjects"].to_numpy()
        s["feasible_subjects_per_anchor"] = {"p10": float(np.quantile(nf, 0.1)), "median": float(np.median(nf))}
        s["slot_histogram"] = {str(k): int(v) for k, v in
                               ok.group_by("anchor_slot").len().sort("anchor_slot").iter_rows()}
        lookback = ((ok["anchor_time"].cast(pl.Int64) - ok["prediction_time"].cast(pl.Int64)) / DAY_US).to_numpy()
        s["lookback_days_quantiles"] = {q: float(np.quantile(lookback, float(q))) for q in
                                        ("0.1", "0.25", "0.5", "0.75", "0.9")}
        per_pair = ok.group_by("anchor_code", SID).len()["len"].to_numpy()
        per_subj = ok.group_by(SID).len()["len"].to_numpy()
        s["anchors_per_subject_code"] = {"mean": float(per_pair.mean()), "p99": float(np.quantile(per_pair, 0.99)),
                                         "max": int(per_pair.max())}
        s["anchors_per_subject"] = {"mean": float(per_subj.mean()), "p99": float(np.quantile(per_subj, 0.99)),
                                    "max": int(per_subj.max()), "n_subjects": int(per_subj.size)}
        alloc = targets["allocated_anchors"].to_numpy()
        s["allocated_anchors_per_target"] = {"min": int(alloc.min()), "median": float(np.median(alloc)),
                                             "max": int(alloc.max())}
    return s
