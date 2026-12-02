"""Write the 38 MIMIC-IV ICU tasks of the EveryQuery paper (Table 7) as an
EQ_generate_evaluation_query_sequences `sequences_path=` file, plus a CSV of the paper's numbers.

    python3 make_mimic_table7_tasks.py [out_dir]     # default: this script's directory

Every task is anchored 24h after ICU admission (the contexts parquet, built separately).
Table 7 notation -> query sequence (earlier queries are conditions, the last one is scored):
    "X within Nd | no TIMELINE//END within Nd, no MEDS_DEATH within Nd"
        -> (TIMELINE//END, 0..N, forced NO), (MEDS_DEATH, 0..N, forced NO), (X, 0..N)
    "ICU_DISCHARGE within Nd | no TIMELINE//END within Nd, no MEDS_DEATH before ICU_DISCHARGE"
        -> (TIMELINE//END, 0..N, NO), (MEDS_DEATH, 0..ICU_DISCHARGE, NO), (ICU_DISCHARGE, 0..N)
    "MEDS_DEATH within Nd" / "MEDS_DEATH before ICU_DISCHARGE" -> a single unconditioned query.

TO VERIFY once the MEDS cohort + vocabulary exist (EQ_generate_* validates every code and fails loudly):
  * ICU_DISCHARGE: the ETL may emit ICU_DISCHARGE//<unit>; then use the ontology ancestor instead.
  * the value_[a,b) thresholds must exist as codes (a quantile bin edge, or an ontology node).
"""

import csv
import sys
from pathlib import Path

END, DEATH, ICU_DC = "TIMELINE//END", "MEDS_DEATH", "ICU_DISCHARGE"

# (target code, horizon days or None, kind, paper prevalence, paper EQ AUROC, paper AR AUROC)
#   kind: "std" = censoring+death conditioned, "icu_dc" = ICU discharge task,
#         "death" = plain mortality within N days, "death_icu" = death before ICU discharge
TABLE7 = [
    (ICU_DC, 7, "icu_dc", 0.882, 0.782, 0.710),
    (ICU_DC, 3, "icu_dc", 0.712, 0.796, 0.629),
    (ICU_DC, 2, "icu_dc", 0.599, 0.798, 0.595),
    (ICU_DC, 1, "icu_dc", 0.390, 0.798, 0.564),
    (DEATH, 365, "death", 0.293, 0.831, 0.727),
    (DEATH, 90, "death", 0.207, 0.849, 0.747),
    ("LAB//RESULT//50983//mEq/L//value_[-inf,133.0)", 2, "std", 0.150, 0.743, 0.668),
    (DEATH, 28, "death", 0.146, 0.874, 0.771),
    ("LAB//RESULT//50912//mg/dL//value_[2.3,inf)", 3, "std", 0.143, 0.899, 0.789),
    ("MEDICATION//START//Vancomycin", 1, "std", 0.135, 0.749, 0.662),
    ("LAB//RESULT//50912//mg/dL//value_[2.3,inf)", 2, "std", 0.134, 0.903, 0.797),
    ("LAB//RESULT//50882//mEq/L//value_[-inf,20.0)", 1, "std", 0.134, 0.816, 0.755),
    ("LAB//RESULT//51222//g/dL//value_[-inf,7.9)", 1, "std", 0.132, 0.801, 0.727),
    ("LAB//RESULT//50971//mEq/L//value_[-inf,3.5)", 1, "std", 0.125, 0.711, 0.658),
    ("LAB//RESULT//51265//K/uL//value_[-inf,86.0)", 2, "std", 0.123, 0.849, 0.737),
    ("LAB//RESULT//50931//mg/dL//value_[191.0,inf)", 1, "std", 0.116, 0.823, 0.732),
    (DEATH, None, "death_icu", 0.072, 0.860, 0.810),
    ("LAB//RESULT//50885//mg/dL//value_[2.6,inf)", 3, "std", 0.072, 0.904, 0.739),
    ("LAB//RESULT//50821//mm Hg//value_[-inf,43.0)", 1, "std", 0.056, 0.859, 0.711),
    ("LAB//RESULT//51237//UNK//value_[2.6,inf)", 2, "std", 0.053, 0.790, 0.644),
    ("MEDICATION//START//CefePIME", 1, "std", 0.043, 0.807, 0.650),
    (DEATH, 3, "death", 0.040, 0.939, 0.833),
    ("LAB//RESULT//50820//units//value_[-inf,7.26)", 0.5, "std", 0.024, 0.904, 0.831),
    ("MEDICATION//START//Piperacillin-Tazobactam", 1, "std", 0.024, 0.833, 0.648),
    ("PROCEDURE//START//225792", 1, "std", 0.019, 0.785, 0.499),
    ("LAB//RESULT//50813//mmol/L//value_[4.0,inf)", 0.5, "std", 0.019, 0.923, 0.898),
    (DEATH, 1, "death", 0.016, 0.959, 0.894),
    ("LAB//RESULT//50813//mmol/L//value_[4.0,inf)", 0.25, "std", 0.015, 0.945, 0.938),
    ("INFUSION_START//221906//value_[0.32051384,inf)", 1, "std", 0.015, 0.952, 0.763),
    ("INFUSION_START//221906//value_[0.32051384,inf)", 0.5, "std", 0.013, 0.958, 0.924),
    ("MEDICATION//START//Levofloxacin", 1, "std", 0.012, 0.840, 0.604),
    ("PROCEDURE//START//225441", 2, "std", 0.011, 0.931, 0.600),
    ("PROCEDURE//START//224385", 1, "std", 0.011, 0.813, 0.498),
    ("PROCEDURE//START//225792", 0.5, "std", 0.011, 0.814, 0.638),
    ("MEDICATION//START//Ciprofloxacin HCl", 1, "std", 0.010, 0.776, 0.522),
    ("MEDICATION//START//Meropenem", 1, "std", 0.008, 0.897, 0.590),
    ("INFUSION_START//221749//value_[3.0013728,inf)", 1, "std", 0.007, 0.919, 0.755),
    ("PROCEDURE//START//225794", 1, "std", 0.006, 0.829, 0.555),
]
assert len(TABLE7) == 38

def map_to_cohort(paper_code: str, nodes: set[str] | None) -> str:
    """Our decile bin edges come from our own train split, so a paper threshold code such as
    `...//value_[-inf,7.26)` can land one rounding step away (`[-inf,7.27)`). Such a code maps to
    the cohort's bin on the same side -- the lowest (`[-inf,..)`) or highest (`[..,inf)`) decile of
    the same measurement. Every Table 7 threshold is an edge decile. Any other missing code is an error."""
    if nodes is None or paper_code in nodes:
        return paper_code
    if "//value_[" not in paper_code:
        raise SystemExit(f"code not in the cohort's ontology: {paper_code!r}")
    base, rng = paper_code.split("//value_", 1)
    top = rng.endswith(",inf)")
    if not top and not rng.startswith("[-inf,"):
        raise SystemExit(f"not an edge-decile threshold, cannot map: {paper_code!r}")
    same_side = [n for n in nodes if n.startswith(base + "//value_[")
                 and (n.endswith(",inf)") if top else n.startswith(base + "//value_[-inf,"))]
    if len(same_side) != 1:
        raise SystemExit(f"{paper_code!r}: expected 1 same-side bin, found {same_side}")
    return same_side[0]


def q(query, *, days=None, bound=None, forced=None):
    """One query opening at the prediction time, closing after `days` or at `bound`."""
    return {"query": query, "start_event": None, "start_duration_days": 0,
            "bound_event": bound, "duration_days": days, "forced_answer": forced}


def sequence(code, days, kind):
    if kind == "death":
        return [q(DEATH, days=days)]
    if kind == "death_icu":
        return [q(DEATH, bound=ICU_DC)]
    death_cond = q(DEATH, bound=ICU_DC, forced=False) if kind == "icu_dc" else q(DEATH, days=days, forced=False)
    return [q(END, days=days, forced=False), death_cond, q(code, days=days)]


def task_name(i, code, days, kind):
    short = code.replace("//", "_").replace(" ", "_").replace("/", "_")
    horizon = "before_ICU_DISCHARGE" if days is None else f"{days}d"
    return f"t{i:02d}__{short}__{horizon}"


def yaml_scalar(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"  # single-quoted: codes contain [ ) , : etc.


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    nodes = None
    if len(sys.argv) > 2:  # ontology dir: map threshold codes onto this cohort's bins
        import polars as pl
        nodes = set(pl.read_parquet(Path(sys.argv[2]) / "ontology_vocab.parquet")["node_name"].to_list())
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# 38 MIMIC-IV ICU tasks, EveryQuery paper Table 7. Generated by make_mimic_table7_tasks.py",
             f"# codes mapped onto: {sys.argv[2] if nodes else '(none: paper codes as printed)'}", ""]
    rows = []
    for i, (paper_code, days, kind, prev, eq, ar) in enumerate(TABLE7, 1):
        code = map_to_cohort(paper_code, nodes)
        if code != paper_code:
            print(f"  mapped {paper_code}  ->  {code}")
        name = task_name(i, paper_code, days, kind)
        lines.append(f"{name}:")
        for entry in sequence(code, days, kind):
            keys = list(entry)
            lines.append(f"  - {keys[0]}: {yaml_scalar(entry[keys[0]])}".rstrip())
            lines += [f"    {k}: {yaml_scalar(entry[k])}".rstrip() for k in keys[1:]]
        rows.append({"task": name, "target_code": code, "paper_code": paper_code,
                     "horizon_days": days, "kind": kind,
                     "paper_prevalence": prev, "paper_auroc_everyquery": eq, "paper_auroc_ar": ar})
    (out / "mimic_table7_tasks.yaml").write_text("\n".join(lines) + "\n")
    with open(out / "mimic_table7_paper_reference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mean_eq = sum(r["paper_auroc_everyquery"] for r in rows) / len(rows)
    mean_ar = sum(r["paper_auroc_ar"] for r in rows) / len(rows)
    print(f"wrote {len(rows)} tasks to {out}; paper mean AUROC EQ={mean_eq:.3f} AR={mean_ar:.3f}")


if __name__ == "__main__":
    main()
