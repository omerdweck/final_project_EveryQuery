"""Clinical groups of history tokens: the Shapley players of grouped TimeSHAP.

The EQ-multitask context is up to 256 code tokens (no numeric values: lab values are already binned
into the codes) with an elapsed hour per token.  Three levels, as in TimeSHAP:

* **event**: a unit of time.  In the current hospital admission (from the last
  ``HOSPITAL_ADMISSION`` token on) all tokens of one hour form one unit, e.g. a lab panel or the
  medications given together.  Each earlier admission (with whatever precedes the next admission)
  is one unit.  Static tokens (``MEDS_BIRTH`` etc.) form a separate "demographics" player that is
  never pruned.
* **feature**: one clinical variable across the whole history.  ``level="fine"``: a lab or chart
  item (all value bins together), a drug, an ICD-3 category, a procedure item; ``level="coarse"``:
  the data category (labs, medications, diagnoses, ...).  The groups follow the prefix hierarchy
  of ``data/v3.1/ontology`` (an ICD code's ancestors include its category).
* **cell**: event unit x feature group, for the top units and groups of one explained code.

All functions take ``names``: the code string of every token in the row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STATIC_PREFIXES = ("MEDS_BIRTH", "GENDER", "RACE", "ETHNICITY", "MARITAL", "LANGUAGE", "INSURANCE")
ADT_PREFIXES = ("HOSPITAL_ADMISSION", "HOSPITAL_DISCHARGE", "ICU_ADMISSION", "ICU_DISCHARGE", "ED_",
                "TRANSFER_TO", "TRANSFER")
ADMISSION = "HOSPITAL_ADMISSION"


@dataclass
class Player:
    name: str
    idx: np.ndarray  # token indices in the row
    meta: dict = field(default_factory=dict)


def is_static(name: str) -> bool:
    return name.startswith(STATIC_PREFIXES)


def feature_key(name: str, level: str = "fine") -> str:
    parts = name.split("//")
    head = parts[0]
    if is_static(name):
        return "DEMOGRAPHICS"
    if head.startswith(ADT_PREFIXES):
        return "ADT (admissions, transfers)"
    if level == "coarse":
        if head.startswith("INFUSION"):
            return "INFUSION"
        if head.startswith("SUBJECT_"):
            return "FLUIDS / SUBJECT"
        if len(parts) == 1:
            return "OMR / VITALS"
        return head
    if head == "LAB" and len(parts) >= 3 and parts[1] in ("RESULT", "SPECIMEN_COLLECTED"):
        return f"LAB//{parts[2]}"  # hospital lab: all value bins and the specimen of one test
    if head == "MEDICATION" and len(parts) >= 3 and parts[1] in ("START", "STOP"):
        return f"MEDICATION//{parts[2]}"  # one drug, start and stop together
    if head == "DIAGNOSIS" and len(parts) >= 4:
        return f"DIAGNOSIS//ICD{parts[2]}//{parts[3][:3]}"
    if head == "PROCEDURE" and len(parts) >= 4 and parts[1] == "ICD":
        return f"PROCEDURE//ICD{parts[2]}//{parts[3][:3]}"
    if head == "PROCEDURE" and len(parts) >= 3:
        return f"PROCEDURE//{parts[2]}"
    if head.startswith("INFUSION") and len(parts) >= 2:
        return f"INFUSION//{parts[1]}"
    if head == "DRG":
        return "DRG"
    if len(parts) == 1:
        return name  # OMR items such as "Blood Pressure"
    return "//".join(parts[:2])


def event_units(names: list[str], time_pos: np.ndarray, ref_hour: int | None = None) -> tuple[list[Player], Player | None]:
    """Event units, most recent first, and the static player (or None).

    Hour units are named by their distance from ``ref_hour`` (the prediction time; default the last
    token's hour), e.g. "6h before"."""
    names = list(names)
    S = len(names)
    ref = int(time_pos.max()) if ref_hour is None and S else int(ref_hour or 0)
    static = np.array([i for i in range(S) if is_static(names[i])], dtype=np.int64)
    dyn = np.array([i for i in range(S) if not is_static(names[i])], dtype=np.int64)
    adm = [i for i in dyn if names[i].startswith(ADMISSION)]
    cur_start = adm[-1] if adm else (dyn[0] if len(dyn) else 0)
    units: list[Player] = []
    cur = dyn[dyn >= cur_start]
    for h in np.unique(time_pos[cur])[::-1]:
        idx = cur[time_pos[cur] == h]
        units.append(Player(f"{ref - int(h)}h before", idx, {"kind": "hour", "hour_start": int(h), "hour_end": int(h)}))
    prev = dyn[dyn < cur_start]
    if len(prev):
        bounds = [i for i in adm if i < cur_start]
        cuts = sorted(set([int(prev[0])] + bounds))
        segs = []
        for a, b in zip(cuts, cuts[1:] + [cur_start]):
            idx = prev[(prev >= a) & (prev < b)]
            if len(idx):
                segs.append(idx)
        for k, idx in enumerate(reversed(segs)):
            units.append(Player(f"earlier visit -{k + 1}", idx, {
                "kind": "visit", "hour_start": int(time_pos[idx].min()), "hour_end": int(time_pos[idx].max())}))
    st = Player("demographics", static, {"kind": "static"}) if len(static) else None
    return units, st


def lump(units: list[Player], cut: int) -> list[Player]:
    """Keep units ``[0, cut)`` (most recent) and merge the rest into one "older history" player."""
    if cut >= len(units):
        return list(units)
    old = units[cut:]
    idx = np.sort(np.concatenate([u.idx for u in old]))
    meta = {"kind": "pruned", "n_units": len(old), "hour_start": min(u.meta["hour_start"] for u in old),
            "hour_end": max(u.meta["hour_end"] for u in old)}
    return list(units[:cut]) + [Player(f"older history ({len(old)} units)", idx, meta)]


def feature_groups(names: list[str], level: str = "fine") -> list[Player]:
    keys: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        keys.setdefault(feature_key(n, level), []).append(i)
    return [Player(k, np.asarray(v, dtype=np.int64), {"kind": "feature", "level": level}) for k, v in keys.items()]


def cell_players(events: list[Player], features: list[Player], top_e: list[int], top_f: list[int]) -> list[Player]:
    """TimeSHAP cell level: each non-empty (top event x top feature) cell, the rest of each top event,
    the rest of each top feature, and one player for everything else.  Together they partition the
    tokens covered by ``events`` and ``features``."""
    all_idx = np.unique(np.concatenate([p.idx for p in events + features])) if events or features else np.zeros(0, int)
    E = {e: set(events[e].idx.tolist()) for e in top_e}
    F = {f: set(features[f].idx.tolist()) for f in top_f}
    used: set[int] = set()
    out: list[Player] = []
    for e in top_e:
        for f in top_f:
            idx = sorted(E[e] & F[f])
            if idx:
                out.append(Player(f"{events[e].name} x {features[f].name}", np.asarray(idx), {"kind": "cell"}))
                used.update(idx)
    for e in top_e:
        idx = sorted(E[e] - used)
        if idx:
            out.append(Player(f"{events[e].name} (other)", np.asarray(idx), {"kind": "event_rest"}))
            used.update(idx)
    for f in top_f:
        idx = sorted(F[f] - used)
        if idx:
            out.append(Player(f"{features[f].name} (other times)", np.asarray(idx), {"kind": "feature_rest"}))
            used.update(idx)
    rest = sorted(set(all_idx.tolist()) - used)
    if rest:
        out.append(Player("everything else", np.asarray(rest), {"kind": "rest"}))
    return out
