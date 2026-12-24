"""Shared helpers for the rarity analysis of the Arm 0 baseline: code taxonomy, prevalence bins,
prevalence-normalised metrics, per-task standard errors and a code-clustered weighted regression."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # experiments/analysis/01_rarity_errors
EXP = HERE.parents[2]                   # experiments/
SAMP = EXP / "sampling"
BASE = SAMP / "00_baseline"
RES = ROOT / "results"
sys.path.insert(0, str(EXP / "common"))
from analyze_method_a import boot_ci  # noqa: E402,F401  (code-clustered bootstrap CI)

# Train subjects that survive preprocessing: code/n_subjects of MEDS_BIRTH in codes.parquet (the same
# denominator as METHOD_A_GRID_PLAN.md).  The 142,171 "eligible" subjects are a subset of these.
N_TRAIN_SUBJECTS = 228_945
KEYS = ["vocab_index", "horizon_days"]
PANEL_FILE = {"held_out": "panel_metrics.parquet", "tuning": "tuning_panel_metrics.parquet"}

PBIN_EDGES = (0.01, 0.05, 0.10)
PBIN_LABELS = ("<1%", "1-5%", "5-10%", ">=10%")
MAIN_CATS = ("LAB", "MEDICATION", "DIAGNOSIS", "PROCEDURE", "INFUSION", "FLUID_OUTPUT", "DRG")


def evaluable() -> pl.Expr:
    """The task filter every analysis in experiments/ uses: >= 10 positives and >= 10 negatives."""
    return (pl.col("n_pos") >= 10) & ((pl.col("n") - pl.col("n_pos")) >= 10)


def pbin_expr(col: str = "pp") -> pl.Expr:
    e = pl.when(pl.col(col) < PBIN_EDGES[0]).then(pl.lit(PBIN_LABELS[0]))
    for edge, lab in zip(PBIN_EDGES[1:], PBIN_LABELS[1:-1], strict=True):
        e = e.when(pl.col(col) < edge).then(pl.lit(lab))
    return e.otherwise(pl.lit(PBIN_LABELS[-1]))


def pbin_order() -> pl.Expr:
    return pl.col("pbin").replace_strict({b: i for i, b in enumerate(PBIN_LABELS)}, return_dtype=pl.Int32)


# --------------------------------------------------------------------------------------- taxonomy
def category(code: str) -> str:
    head = code.split("//", 1)[0]
    if head.startswith("INFUSION_"):
        return "INFUSION"
    if head == "SUBJECT_FLUID_OUTPUT":
        return "FLUID_OUTPUT"
    return head if head in MAIN_CATS else "OTHER"


def family(code: str) -> str:
    """The clinical concept a code belongs to: one lab / infusion / output with all its value bins, an
    ICD-3 diagnosis group, an ICD procedure group.  Codes with no finer structure are their own family."""
    if "//value_" in code:
        return code.split("//value_", 1)[0]
    p = code.split("//")
    if len(p) == 4 and p[1] == "ICD":
        x = p[3]
        if p[0] == "DIAGNOSIS":
            n = 4 if (p[2] == "9" and x.startswith("E")) else 3
        elif p[0] == "PROCEDURE":
            n = 2 if p[2] == "9" else 3
        else:
            return code
        return "//".join(p[:3] + [x[:n]])
    return code


_ICD9 = [(1, 139, "infectious"), (140, 239, "neoplasm"), (240, 279, "endocrine"), (280, 289, "blood"),
         (290, 319, "mental"), (320, 389, "nervous/sense"), (390, 459, "circulatory"), (460, 519, "respiratory"),
         (520, 579, "digestive"), (580, 629, "genitourinary"), (630, 679, "pregnancy"), (680, 709, "skin"),
         (710, 739, "musculoskeletal"), (740, 759, "congenital"), (760, 779, "perinatal"),
         (780, 799, "symptoms"), (800, 999, "injury")]
_ICD10 = {"A": "infectious", "B": "infectious", "C": "neoplasm", "E": "endocrine", "F": "mental", "G": "nervous/sense",
          "H": "nervous/sense", "I": "circulatory", "J": "respiratory", "K": "digestive", "L": "skin",
          "M": "musculoskeletal", "N": "genitourinary", "O": "pregnancy", "P": "perinatal", "Q": "congenital",
          "R": "symptoms", "S": "injury", "T": "injury", "V": "external", "W": "external", "X": "external",
          "Y": "external", "Z": "health factors"}


def icd_chapter(code: str) -> str | None:
    """ICD-9 and ICD-10 diagnosis codes mapped to one shared chapter name (None for other codes)."""
    p = code.split("//")
    if len(p) != 4 or p[0] != "DIAGNOSIS" or p[1] != "ICD" or not p[3]:
        return None
    x = p[3]
    if p[2] == "10":
        if x[0] == "D":
            return "neoplasm" if x[1:2].isdigit() and int(x[1]) <= 4 else "blood"
        return _ICD10.get(x[0], "other")
    if x[0] == "V":
        return "health factors"
    if x[0] == "E":
        return "external"
    try:
        n = int(x[:3])
    except ValueError:
        return "other"
    return next((name for lo, hi, name in _ICD9 if lo <= n <= hi), "other")


# ---------------------------------------------------------------------------------------- metrics
def hanley_mcneil_se(auc, n_pos, n_neg):
    """Hanley & McNeil (1982) standard error of an AUROC, assuming independent rows."""
    a, p, q = (np.asarray(v, dtype=float) for v in (auc, n_pos, n_neg))
    q1, q2 = a / (2 - a), 2 * a**2 / (1 + a)
    var = (a * (1 - a) + (p - 1) * (q1 - a**2) + (q - 1) * (q2 - a**2)) / (p * q)
    return np.sqrt(np.clip(var, 0, None))


def binormal_auprc(auroc, prevalence, n_grid: int = 4001):
    """Average precision implied by an AUROC at a given prevalence, under the equal-variance binormal
    model (negatives ~ N(0, 1), positives ~ N(d, 1), AUROC = Phi(d / sqrt 2)).

    It answers: with this ranking quality, what AUPRC would the base rate alone allow?  An observed AUPRC
    below it means the positives are ranked worse at the top than the ROC curve suggests."""
    from scipy.stats import norm

    a = np.clip(np.asarray(auroc, float), 0.5, 0.99999)
    p = np.asarray(prevalence, float)
    d = np.sqrt(2) * norm.ppf(a)
    out = np.empty_like(a)
    t = np.linspace(-12, 18, n_grid)
    for lo in range(0, a.size, 2000):
        dd, pp = d[lo:lo + 2000, None], p[lo:lo + 2000, None]
        tpr = norm.sf(t[None, :] - dd)                      # decreasing in t
        fpr = norm.sf(t)[None, :]
        prec = pp * tpr / np.maximum(pp * tpr + (1 - pp) * fpr, 1e-300)
        dtpr = -np.diff(tpr, axis=1)                         # recall gained as the threshold drops
        out[lo:lo + 2000] = (0.5 * (prec[:, 1:] + prec[:, :-1]) * dtpr).sum(1) / np.maximum(tpr[:, 0] - tpr[:, -1], 1e-12)
    return out


def derived_metrics() -> list[pl.Expr]:
    """Prevalence-normalised versions of the panel metrics (``p`` = task prevalence).

    * auprc_norm   (AUPRC - p) / (1 - p): 0 = random, 1 = perfect.
    * recall_top{1,5}: share of the positives found in the top 1% / 5% of scores (= prec * k / p);
      random = k, ceiling min(1, k / p).  For rare tasks this is the 'does it find the cases' number.
    * bss          Brier skill score vs predicting the prevalence: 1 - Brier / (p (1 - p)).
    * cal_log_ratio  log(mean prediction / prevalence): calibration in the large, 0 = calibrated.
    """
    p = pl.col("prevalence")
    return [
        ((pl.col("auprc") - p) / (1 - p)).alias("auprc_norm"),
        (pl.col("auprc") / p).alias("auprc_lift"),
        (pl.col("prec_top1") * 0.01 / p).clip(upper_bound=1.0).alias("recall_top1"),
        (pl.col("prec_top5") * 0.05 / p).clip(upper_bound=1.0).alias("recall_top5"),
        (1 - pl.col("brier") / (p * (1 - p))).alias("bss"),
        (pl.col("mean_pred") / p).log().alias("cal_log_ratio"),
        (pl.col("auroc").clip(1e-4, 1 - 1e-4) / (1 - pl.col("auroc").clip(1e-4, 1 - 1e-4))).log().alias("logit_auroc"),
    ]


# -------------------------------------------------------------------------------------- regression
def cluster_wls(y, X, w, groups, names):
    """Weighted least squares with a code-clustered (CR1) sandwich covariance.

    Returns a dict name -> (coef, se).  Rows with a non-finite y / X / w are dropped."""
    y, X, w = np.asarray(y, float), np.asarray(X, float), np.asarray(w, float)
    ok = np.isfinite(y) & np.isfinite(X).all(1) & np.isfinite(w) & (w > 0)
    y, X, w, g = y[ok], X[ok], w[ok], np.asarray(groups)[ok]
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ Xw.T @ yw
    u = (yw - Xw @ beta)[:, None] * Xw
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, inv, u)
    n, k = X.shape
    c = G / (G - 1) * (n - 1) / (n - k) if G > 1 else 1.0
    V = c * XtX_inv @ (S.T @ S) @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return {nm: (float(b), float(s)) for nm, b, s in zip(names, beta, se, strict=True)} | {"_n": (int(n), int(G))}


def design(df: pl.DataFrame, cont: list[str], cats: list[str]) -> tuple[np.ndarray, list[str]]:
    """Intercept + continuous columns + treatment-coded dummies (first level of each categorical dropped)."""
    cols, names = [np.ones(df.height)], ["intercept"]
    for c in cont:
        cols.append(df[c].to_numpy().astype(float))
        names.append(c)
    for c in cats:
        levels = sorted(df[c].unique().drop_nulls().to_list())
        for lev in levels[1:]:
            cols.append((df[c] == lev).to_numpy().astype(float))
            names.append(f"{c}={lev}")
    return np.column_stack(cols), names


def fmt(v, nd: int = 4, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
