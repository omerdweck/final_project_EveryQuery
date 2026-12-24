"""Visual dashboard of the Method A grid's prediction results (one self-contained HTML file).

    EveryQuery/.venv/bin/python experiments/sampling_pipeline/grid_dashboard.py
    -> experiments/sampling/grid/dashboard.html   (open it; it reloads itself every 2 minutes)

Rebuilt at the end of every grid GPU job; run it by hand (or under `watch -n 300`) for fresher training curves.

Per stage (1M / 5M / 10M, and the earlier rho runs at 5M):
  * a table of every run: realized multiplier, Table 7 mean AUROC vs its Reference / the paper / XGBoost, and the
    tuning-panel macro deltas for rare (< 1%) and non-rare codes;
  * the m x r grid as a heatmap (selectable metric);
  * Δ macro AUROC by training-prevalence bin, run x bin;
  * Table 7 task by task for one run, against its Reference and XGBoost;
  * the training loss of one run against its Reference.
Deltas are paired on the same tuning-panel tasks (code x horizon).  Prevalence = code_n_subjects / 228,945
training subjects (approximate; the sampler's exact prevalence differs slightly).  The second Reference seed
(REF_N<N>_s2, or 00_baseline_lseed2 at 5M) is the noise yardstick.
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml

PROJECT = Path(__file__).resolve().parents[2]
SAMPLING = PROJECT / "experiments" / "sampling"
GRID = SAMPLING / "grid"
RESULTS = PROJECT / "data" / "v3.1" / "results"
XGB_DIR = PROJECT / "experiments" / "baselines" / "xgboost" / "results"
DEN = 228_945
BINS = [("<1%", 0, 0.01), ("1–5%", 0.01, 0.05), ("5–10%", 0.05, 0.10), ("≥10%", 0.10, 9)]
PAPER = 0.8489
OUT = GRID / "dashboard.html"


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def tuning_panel(exp: Path) -> pl.DataFrame | None:
    f = exp / "results" / "tuning_panel_metrics.parquet"
    if not f.exists():
        return None
    return pl.read_parquet(f).select("horizon_days", "vocab_index", "code_n_subjects", "auroc", "auprc", "brier")


def panel_deltas(run: pl.DataFrame, ref: pl.DataFrame) -> dict:
    j = run.join(ref.select("horizon_days", "vocab_index", pl.col("auroc").alias("r_auroc"),
                            pl.col("auprc").alias("r_auprc"), pl.col("brier").alias("r_brier")),
                 on=["horizon_days", "vocab_index"], how="inner").drop_nulls(["auroc", "r_auroc"])
    num = ["auroc", "r_auroc", "auprc", "r_auprc", "brier", "r_brier"]
    j = j.with_columns([pl.col(c).fill_nan(None) for c in num]).drop_nulls(["auroc", "r_auroc"])
    j = j.with_columns((pl.col("code_n_subjects") / DEN).alias("prev"))
    out = {}

    def agg(df: pl.DataFrame) -> dict:
        if df.height == 0:
            return {}
        return {"n": df.height,
                "d_auroc": float((df["auroc"] - df["r_auroc"]).mean()),
                "d_auprc": float((df["auprc"] - df["r_auprc"]).mean()),
                "d_brier": float((df["brier"] - df["r_brier"]).mean()),
                "auroc": float(df["auroc"].mean()), "auprc": float(df["auprc"].mean())}

    for name, lo, hi in BINS:
        out[name] = agg(j.filter((pl.col("prev") >= lo) & (pl.col("prev") < hi)))
    out["rare"] = out["<1%"]
    out["nonrare"] = agg(j.filter(pl.col("prev") >= 0.01))
    return out


def table7(exp: Path) -> dict[str, float]:
    f = exp / "results" / "table7_tasks.csv"
    if not f.exists():
        return {}
    with f.open() as fh:
        return {r["task"]: float(r["our_auroc"]) for r in csv.DictReader(fh)}


def xgb_by_task() -> dict[str, float]:
    """Table 7 task -> XGBoost AUROC, matched through Arm 0's AUROC (identical in both result files)."""
    base = table7(SAMPLING / "00_baseline")
    x = pl.read_parquet(XGB_DIR / "eq_vs_xgb.parquet").select("eq_auroc", "xgb_auroc")
    by = {round(a, 9): b for a, b in x.iter_rows()}
    return {t: by[round(a, 9)] for t, a in base.items() if round(a, 9) in by}


def paper_by_task() -> dict[str, float]:
    with (SAMPLING / "00_baseline" / "results" / "table7_tasks.csv").open() as fh:
        return {r["task"]: float(r["paper_auroc_everyquery"]) for r in csv.DictReader(fh)}


def train_curve(exp_name: str, max_pts: int = 160) -> dict:
    dirs = sorted((RESULTS / exp_name).glob("*/*"))
    if not dirs:
        return {}
    m = sorted(dirs[-1].glob("loggers/lightning_logs/version_*/metrics.csv"))
    if not m:
        return {}
    pts, tl = [], []
    with m[-1].open() as fh:
        for r in csv.DictReader(fh):
            if r.get("train/loss_step"):
                pts.append((int(r["step"]), float(r["train/loss_step"])))
            if r.get("tuning/loss") and r.get("step") and int(r["step"]) > 0:
                tl.append((int(r["step"]), float(r["tuning/loss"])))
    if len(pts) > max_pts:  # mean over equal chunks: a readable curve
        k = math.ceil(len(pts) / max_pts)
        pts = [(pts[i + len(pts[i:i + k]) - 1][0], sum(p[1] for p in pts[i:i + k]) / len(pts[i:i + k]))
               for i in range(0, len(pts), k)]
    return {"train": pts, "tuning": tl, "done": (dirs[-1] / "best_model.ckpt").exists()}


def find(x, key):
    if isinstance(x, dict):
        if key in x:
            return x[key]
        for v in x.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def run_record(exp: Path, ref: Path, ref_panel, ref_t7, xgb, paper, n_prompts: int) -> dict:
    run = load_yaml(exp / "run.yaml")
    rid = exp.name
    rec = {"id": rid, "title": run.get("title", rid), "is_ref": exp == ref}
    m = re.match(r"A_N\w+_m(\d+)_r(\d+)", rid)
    if m:
        rec["m"], rec["r"] = int(m.group(1)), int(m.group(2))
    rep = exp / "results" / "sampling_report.json"
    if rep.exists():
        mm = find(json.loads(rep.read_text()), "multiplier_mode")
        if mm:
            rec["m_real"] = mm.get("realized_aggregate_m")
            rec["anchor_share"] = mm.get("realized_anchor_share")
    t7 = table7(exp)
    if t7:
        rec["t7"] = sum(t7.values()) / len(t7)
        rec["t7_tasks"] = t7
        if ref_t7 and exp != ref:
            rec["t7_dref"] = rec["t7"] - sum(ref_t7.values()) / len(ref_t7)
        common = [t for t in t7 if t in xgb]
        rec["t7_dxgb"] = sum(t7[t] - xgb[t] for t in common) / len(common) if common else None
        rec["t7_dpaper"] = sum(t7[t] - paper[t] for t in t7 if t in paper) / len(t7)
        rec["wins_xgb"] = sum(t7[t] > xgb[t] for t in common)
    p = tuning_panel(exp)
    if p is not None and ref_panel is not None and exp != ref:
        rec["panel"] = panel_deltas(p, ref_panel)
    rec["curve"] = train_curve(run.get("exp_name", ""))
    rec["total_steps"] = n_prompts * 2 // 96
    g = exp / "results" / "gpu.txt"
    rec["gpu"] = g.read_text().split("\t")[0].replace("NVIDIA GeForce ", "") if g.exists() else None
    if (exp / "results" / "table7_tasks.csv").exists():
        rec["status"] = "evaluated"
    elif rec["curve"].get("done"):
        rec["status"] = "trained, eval running"
    elif rec["curve"].get("train"):
        rec["status"] = "training"
    elif (exp / "results" / "realized_train.summary.json").exists():
        rec["status"] = "labels ready"
    else:
        rec["status"] = "queued"
    return rec


def stage_runs(nlabel: str) -> tuple[list[Path], Path, Path | None, int]:
    if nlabel == "rho":
        runs = sorted(p for p in SAMPLING.glob("0*") if (p / "run.yaml").exists())
        return runs, SAMPLING / "00_baseline", SAMPLING / "00_baseline_lseed2", 5_000_000
    lst = GRID / f"_stage_{nlabel}" / "runs.txt"
    n = {"1M": 1_000_000, "5M": 5_000_000, "10M": 10_000_000}[nlabel]
    if not lst.exists():
        return [], Path(), None, n
    runs = [Path(p) for p in lst.read_text().split()]
    if nlabel == "5M":
        return [SAMPLING / "00_baseline", SAMPLING / "00_baseline_lseed2"] + runs, SAMPLING / "00_baseline", \
            SAMPLING / "00_baseline_lseed2", n
    return runs, runs[0], runs[1] if len(runs) > 1 and runs[1].name.endswith("_s2") else None, n


def build() -> dict:
    xgb, paper = xgb_by_task(), paper_by_task()
    data = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "stages": {}, "xgb": xgb, "paper": paper,
            "bins": [b[0] for b in BINS], "paper_mean": PAPER,
            "xgb_mean": sum(xgb.values()) / len(xgb) if xgb else None}
    for nl in ("1M", "5M", "10M", "rho"):
        runs, ref, noise, n = stage_runs(nl)
        if not runs:
            continue
        ref_panel, ref_t7 = tuning_panel(ref), table7(ref)
        recs = [run_record(e, ref, ref_panel, ref_t7, xgb, paper, n) for e in runs if (e / "run.yaml").exists()]
        data["stages"][nl] = {"ref": ref.name, "noise": noise.name if noise else None, "runs": recs,
                              "label": {"rho": "Earlier ρ runs (5M)"}.get(nl, f"N = {nl}")}
    return data


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="120">
<title>Method A grid: prediction results</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e4e4e4;--axis:#bdbdbd;--s1:#257de0;--s2:#f47230;--s3:#8c8c8c;--neg:#ec4647;--pos:#257de0;--mid:#efefef;
 --neg-ink:#b3261e;--pos-ink:#1757ac}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
 --surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--axis:#555555;--s1:#338ced;--s2:#e76624;
 --s3:#8c8c8c;--neg:#eb6263;--pos:#338ced;--mid:#383838;--neg-ink:#f28b8b;--pos-ink:#84b9f3}}
body{margin:0;background:var(--surface-1)}
.viz-root{font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary);background:var(--surface-1);
 max-width:1180px;margin:0 auto;padding:20px 24px 60px}
h1{font-size:20px;margin:0 0 2px}h2{font-size:15px;margin:28px 0 4px}.sub{color:var(--text-secondary);font-size:12.5px;margin:0 0 10px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:14px 0}
button,select{font:inherit;font-size:13px;color:var(--text-primary);background:var(--surface-2);border:1px solid var(--grid);
 border-radius:6px;padding:4px 10px;cursor:pointer}button[aria-pressed=true]{border-color:var(--s1);box-shadow:inset 0 0 0 1px var(--s1)}
table{border-collapse:collapse;font-size:12.5px;width:100%}th{color:var(--text-secondary);font-weight:500;text-align:right;
 border-bottom:1px solid var(--axis);padding:4px 6px;white-space:nowrap}th:first-child,td:first-child{text-align:left}
td{padding:4px 6px;border-bottom:1px solid var(--grid);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.ref td{font-weight:600}tr.noise td{color:var(--text-secondary)}.pos{color:var(--pos-ink)}.neg{color:var(--neg-ink)}
.muted{color:var(--text-secondary)}.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:9}
svg text{fill:var(--text-secondary);font-size:11px}svg .lab{fill:var(--text-primary)}.legend{display:flex;gap:14px;font-size:12px;
 color:var(--text-secondary);margin:4px 0}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.cards{display:flex;gap:12px;flex-wrap:wrap}.card{background:var(--surface-2);border-radius:8px;padding:10px 14px;min-width:150px}
.card .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.card .k{font-size:12px;color:var(--text-secondary)}
</style></head>
<body><div class="viz-root">
<h1>Method A grid: prediction results</h1>
<p class="sub">Updated <span id="gen"></span>. The page reloads every 2 minutes; the data is rebuilt after every finished run
(or by running grid_dashboard.py). Deltas: run minus its Reference of the same N, on the same tuning-panel tasks.</p>
<div class="row" id="stages"></div>
<div class="cards" id="cards"></div>

<h2>All runs</h2>
<p class="sub">Table 7 = the paper's 38 ICU tasks (mean AUROC). Rare = codes with training prevalence &lt; 1%, non-rare ≥ 1%
(tuning panel, macro over code × horizon). The second Reference seed is the noise yardstick (grey row).</p>
<div id="tbl"></div>

<h2>m × r grid</h2>
<div class="row"><label class="muted" for="metric">Metric</label><select id="metric">
<option value="rare.d_auroc">Δ macro AUROC, rare (&lt;1%)</option><option value="rare.d_auprc">Δ macro AUPRC, rare (&lt;1%)</option>
<option value="nonrare.d_auroc">Δ macro AUROC, non-rare (≥1%)</option><option value="t7_dref">Δ Table 7 mean AUROC</option>
</select><span class="muted" id="noiseNote"></span></div>
<div id="heat"></div>

<h2>Δ macro AUROC by training prevalence</h2>
<p class="sub">Each cell: mean AUROC change vs the Reference over the panel tasks in that prevalence bin. Blue = better, red = worse.</p>
<div id="bins"></div>

<h2>Table 7 task by task</h2>
<div class="row"><label class="muted" for="t7run">Run</label><select id="t7run"></select></div>
<div class="legend"><span><i class="sw" style="background:var(--s1)"></i>selected run</span>
<span><i class="sw" style="background:var(--s3)"></i>Reference</span><span><i class="sw" style="background:var(--s2)"></i>XGBoost</span></div>
<div id="t7"></div>

<h2>Training loss</h2>
<div class="row"><label class="muted" for="lrun">Run</label><select id="lrun"></select></div>
<div class="legend"><span><i class="sw" style="background:var(--s1)"></i>selected run</span>
<span><i class="sw" style="background:var(--s3)"></i>Reference</span></div>
<div id="curve"></div>
<div class="tip" id="tip"></div>
</div>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s), tip = $('#tip');
const f4 = v => v == null || isNaN(v) ? '–' : v.toFixed(4);
const sg = v => v == null || isNaN(v) ? '–' : (v > 0 ? '+' : '') + v.toFixed(4);
const cls = v => v == null ? 'muted' : v > 0 ? 'pos' : v < 0 ? 'neg' : '';
const get = (o, path) => path.split('.').reduce((a, k) => a == null ? null : a[k], o);
function showTip(e, html) { tip.innerHTML = html; tip.style.display = 'block';
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8); tip.style.left = x + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }
function hideTip() { tip.style.display = 'none'; }
function css(v) { return getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(v).trim(); }
function mix(a, b, t) { const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), A = p(a), B = p(b);
  return '#' + A.map((x, i) => Math.round(x + (B[i] - x) * t).toString(16).padStart(2, '0')).join(''); }
function divColor(v, lim) { if (v == null) return null; const t = Math.min(1, Math.abs(v) / lim);
  return mix(css('--mid'), v >= 0 ? css('--pos') : css('--neg'), t); }
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e); return e; }

let stage = Object.keys(D.stages)[0];
$('#gen').textContent = D.generated;
function stages() { const r = $('#stages'); r.innerHTML = '';
  for (const k in D.stages) { const b = document.createElement('button'); b.textContent = D.stages[k].label;
    b.setAttribute('aria-pressed', k === stage); b.onclick = () => { stage = k; render(); }; r.appendChild(b); } }

function cards(S) { const runs = S.runs, ev = runs.filter(r => r.status === 'evaluated').length,
  tr = runs.filter(r => r.status === 'training').length, ref = runs.find(r => r.is_ref);
  const best = runs.filter(r => !r.is_ref && r.panel && r.panel.rare.d_auroc != null).sort((a, b) => b.panel.rare.d_auroc - a.panel.rare.d_auroc)[0];
  $('#cards').innerHTML = [
    ['evaluated', `${ev} / ${runs.length}`], ['training now', tr],
    ['Reference Table 7', f4(ref && ref.t7)], ['paper / XGBoost', `${D.paper_mean.toFixed(4)} / ${f4(D.xgb_mean)}`],
    ['best Δ rare AUROC', best ? `${sg(best.panel.rare.d_auroc)}` : '–', best ? best.id : '']
  ].map(([k, v, s]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div>${s ? `<div class="k">${s}</div>` : ''}</div>`).join(''); }

function table(S) {
  let h = '<table><tr><th>run</th><th>status</th><th>m real</th><th>Table 7</th><th>Δ ref</th><th>Δ paper</th><th>Δ XGB</th><th>tasks &gt; XGB</th>' +
    '<th>Δ AUROC rare</th><th>Δ AUROC non-rare</th><th>Δ AUPRC rare</th><th>Δ Brier</th><th>gpu</th></tr>';
  for (const r of S.runs) { const p = r.panel || {}, ra = p.rare || {}, nr = p.nonrare || {};
    const rowc = r.is_ref ? 'ref' : r.id === S.noise ? 'noise' : '';
    const st = r.status === 'training' && r.curve.train && r.curve.train.length ?
      `training ${Math.round(100 * r.curve.train[r.curve.train.length - 1][0] / r.total_steps)}%` : r.status;
    h += `<tr class="${rowc}"><td>${r.id}${r.is_ref ? ' (Reference)' : r.id === S.noise ? ' (noise)' : ''}</td><td class="muted">${st}</td>
      <td>${r.m_real ? '×' + r.m_real.toFixed(2) : '–'}</td><td>${f4(r.t7)}</td><td class="${cls(r.t7_dref)}">${sg(r.t7_dref)}</td>
      <td class="${cls(r.t7_dpaper)}">${sg(r.t7_dpaper)}</td><td class="${cls(r.t7_dxgb)}">${sg(r.t7_dxgb)}</td>
      <td>${r.wins_xgb == null ? '–' : r.wins_xgb + '/38'}</td>
      <td class="${cls(ra.d_auroc)}">${sg(ra.d_auroc)}</td><td class="${cls(nr.d_auroc)}">${sg(nr.d_auroc)}</td>
      <td class="${cls(ra.d_auprc)}">${sg(ra.d_auprc)}</td><td class="${cls(nr.d_brier == null ? null : -nr.d_brier)}">${nr.d_brier == null ? '–' : (nr.d_brier > 0 ? '+' : '') + nr.d_brier.toExponential(1)}</td>
      <td class="muted">${r.gpu || '–'}</td></tr>`; }
  $('#tbl').innerHTML = h + '</table>'; }

function heat(S) {
  const metric = $('#metric').value, box = $('#heat'); box.innerHTML = '';
  const runs = S.runs.filter(r => r.m != null);
  if (!runs.length) { box.innerHTML = '<p class="muted">No m × r runs in this stage.</p>'; $('#noiseNote').textContent = ''; return; }
  const noise = S.runs.find(r => r.id === S.noise), nv = noise ? Math.abs(get(noise, metric) ?? NaN) : NaN;
  $('#noiseNote').textContent = isNaN(nv) ? '' : `noise (second Reference seed): ±${nv.toFixed(4)}`;
  const ms = [2, 5, 10], rs = [1, 2, 3, 5, 10], cw = 116, ch = 52, L = 70, T = 26;
  const vals = runs.map(r => get(r, metric)).filter(v => v != null), lim = Math.max(0.002, ...vals.map(Math.abs));
  const svg = el('svg', {width: L + rs.length * cw + 10, height: T + ms.length * ch + 30, role: 'img',
    'aria-label': 'm by r heatmap'}, box);
  rs.forEach((r, j) => el('text', {x: L + j * cw + cw / 2, y: 16, 'text-anchor': 'middle'}, svg).textContent = `r = ${r}%`);
  ms.forEach((m, i) => { el('text', {x: L - 10, y: T + i * ch + ch / 2 + 4, 'text-anchor': 'end'}, svg).textContent = `m = ×${m}`;
    rs.forEach((r, j) => { const run = runs.find(x => x.m === m && x.r === r), x = L + j * cw, y = T + i * ch;
      const feasible = (m < 10 && [1, 5, 10].includes(r)) || (m === 10 && r <= 3);
      const v = run ? get(run, metric) : null;
      const rect = el('rect', {x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 4,
        fill: v != null ? divColor(v, lim) : css('--surface-2'), stroke: feasible ? 'none' : css('--grid')}, svg);
      const t = el('text', {x: x + cw / 2, y: y + ch / 2 + 4, 'text-anchor': 'middle', class: 'lab'}, svg);
      t.textContent = !feasible ? 'not in grid' : v != null ? sg(v) : run ? run.status : '–';
      if (!feasible || v == null) t.setAttribute('class', '');
      if (run) [rect, t].forEach(e => { e.onmousemove = ev => showTip(ev, `<b>${run.id}</b><br>${$('#metric').selectedOptions[0].text}: ${sg(v)}` +
        `${run.m_real ? `<br>realized m ×${run.m_real.toFixed(2)}` : ''}<br>status: ${run.status}`); e.onmouseleave = hideTip; }); }); });
  const lg = el('g', {}, svg), y0 = T + ms.length * ch + 12;
  [-lim, 0, lim].forEach((v, k) => { el('rect', {x: L + k * 120, y: y0, width: 12, height: 12, rx: 2, fill: divColor(v, lim)}, lg);
    el('text', {x: L + k * 120 + 18, y: y0 + 10}, lg).textContent = (k === 0 ? 'worse ' : k === 2 ? 'better ' : 'no change ') + (k === 1 ? '' : sg(v)); });
}

function bins(S) {
  const box = $('#bins'); box.innerHTML = ''; const runs = S.runs.filter(r => r.panel);
  if (!runs.length) { box.innerHTML = '<p class="muted">No evaluated runs yet.</p>'; return; }
  const cw = 130, ch = 26, L = 170, T = 22, vals = runs.flatMap(r => D.bins.map(b => (r.panel[b] || {}).d_auroc)).filter(v => v != null);
  const lim = Math.max(0.002, ...vals.map(Math.abs));
  const svg = el('svg', {width: L + D.bins.length * cw + 10, height: T + runs.length * ch + 6, role: 'img', 'aria-label': 'delta AUROC by prevalence bin'}, box);
  D.bins.forEach((b, j) => el('text', {x: L + j * cw + cw / 2, y: 14, 'text-anchor': 'middle'}, svg).textContent = b);
  runs.forEach((r, i) => { const y = T + i * ch;
    el('text', {x: L - 10, y: y + ch / 2 + 4, 'text-anchor': 'end', class: r.id === S.noise ? '' : 'lab'}, svg).textContent = r.id + (r.id === S.noise ? ' (noise)' : '');
    D.bins.forEach((b, j) => { const c = r.panel[b] || {}, v = c.d_auroc;
      const rect = el('rect', {x: L + j * cw + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 3, fill: v != null ? divColor(v, lim) : css('--surface-2')}, svg);
      const t = el('text', {x: L + j * cw + cw / 2, y: y + ch / 2 + 4, 'text-anchor': 'middle', class: 'lab'}, svg); t.textContent = sg(v);
      [rect, t].forEach(e => { e.onmousemove = ev => showTip(ev, `<b>${r.id}</b>, prevalence ${b}<br>Δ AUROC ${sg(v)}<br>Δ AUPRC ${sg(c.d_auprc)}` +
        `<br>macro AUROC ${f4(c.auroc)}<br>${c.n || 0} code × horizon tasks`); e.onmouseleave = hideTip; }); }); });
}

function t7(S) {
  const sel = $('#t7run'), box = $('#t7'), keep = sel.value;
  const runs = S.runs.filter(r => r.t7_tasks);
  sel.innerHTML = runs.map(r => `<option ${r.id === keep ? 'selected' : ''}>${r.id}</option>`).join('');
  box.innerHTML = '';
  if (!runs.length) { box.innerHTML = '<p class="muted">No Table 7 results in this stage yet.</p>'; return; }
  const run = runs.find(r => r.id === sel.value) || runs[0], ref = S.runs.find(r => r.is_ref);
  const tasks = Object.keys(run.t7_tasks).sort((a, b) => ((D.xgb[b] ?? 0) - run.t7_tasks[b]) - ((D.xgb[a] ?? 0) - run.t7_tasks[a]));
  const W = 1120, L = 330, R = 70, rh = 17, T = 22, lo = 0.6, hi = 1.0, X = v => L + (v - lo) / (hi - lo) * (W - L - R);
  const svg = el('svg', {width: W, height: T + tasks.length * rh + 10, role: 'img', 'aria-label': 'Table 7 per task'}, box);
  for (let v = lo; v <= hi + 1e-9; v += 0.05) { el('line', {x1: X(v), x2: X(v), y1: T - 6, y2: T + tasks.length * rh, stroke: css('--grid')}, svg);
    el('text', {x: X(v), y: 12, 'text-anchor': 'middle'}, svg).textContent = v.toFixed(2); }
  tasks.forEach((t, i) => { const y = T + i * rh + rh / 2, a = run.t7_tasks[t], b = ref && ref.t7_tasks ? ref.t7_tasks[t] : null, x = D.xgb[t];
    el('text', {x: L - 8, y: y + 4, 'text-anchor': 'end', class: 'lab'}, svg).textContent = t.replace(/^t\d+__/, '').replace(/__/g, ' · ').slice(0, 52);
    const pts = [a, b, x].filter(v => v != null);
    el('line', {x1: X(Math.min(...pts)), x2: X(Math.max(...pts)), y1: y, y2: y, stroke: css('--axis'), 'stroke-width': 2}, svg);
    [[b, '--s3'], [x, '--s2'], [a, '--s1']].forEach(([v, c]) => { if (v == null) return;
      el('circle', {cx: X(Math.max(lo, v)), cy: y, r: 4.5, fill: css(c), stroke: css('--surface-1'), 'stroke-width': 2}, svg); });
    const hit = el('rect', {x: 0, y: y - rh / 2, width: W, height: rh, fill: 'transparent'}, svg);
    hit.onmousemove = ev => showTip(ev, `<b>${t}</b><br>${run.id}: ${f4(a)}<br>Reference: ${f4(b)} (Δ ${sg(b == null ? null : a - b)})` +
      `<br>XGBoost: ${f4(x)} (Δ ${sg(x == null ? null : a - x)})<br>paper: ${f4(D.paper[t])}`); hit.onmouseleave = hideTip; });
}

function curve(S) {
  const sel = $('#lrun'), box = $('#curve'), keep = sel.value;
  const runs = S.runs.filter(r => r.curve && r.curve.train && r.curve.train.length);
  sel.innerHTML = runs.map(r => `<option ${r.id === keep ? 'selected' : ''}>${r.id}</option>`).join('');
  box.innerHTML = '';
  if (!runs.length) { box.innerHTML = '<p class="muted">No training has started in this stage yet.</p>'; return; }
  const run = runs.find(r => r.id === sel.value) || runs[0], ref = S.runs.find(r => r.is_ref);
  const series = [[ref && ref !== run ? ref : null, '--s3'], [run, '--s1']].filter(s => s[0] && s[0].curve.train);
  const all = series.flatMap(([r]) => r.curve.train), W = 1120, H = 260, L = 56, R = 20, T = 12, B = 30;
  const total = run.total_steps, ys = all.map(p => p[1]).sort((a, b) => a - b);
  const y0 = ys[Math.floor(ys.length * 0.02)] * 0.98, y1 = ys[Math.floor(ys.length * 0.98)] * 1.02;
  const X = s => L + s / total * (W - L - R), Y = v => T + (1 - (Math.min(Math.max(v, y0), y1) - y0) / (y1 - y0)) * (H - T - B);
  const svg = el('svg', {width: W, height: H, role: 'img', 'aria-label': 'training loss'}, box);
  for (let k = 0; k <= 4; k++) { const v = y0 + (y1 - y0) * k / 4;
    el('line', {x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: css('--grid')}, svg);
    el('text', {x: L - 6, y: Y(v) + 4, 'text-anchor': 'end'}, svg).textContent = v.toFixed(3); }
  for (let k = 0; k <= 4; k++) el('text', {x: X(total * k / 4), y: H - 10, 'text-anchor': 'middle'}, svg).textContent = `${(25 * k)}%`;
  series.forEach(([r, c]) => { el('polyline', {points: r.curve.train.map(p => `${X(p[0])},${Y(p[1])}`).join(' '), fill: 'none',
    stroke: css(c), 'stroke-width': 2, 'stroke-linejoin': 'round'}, svg);
    r.curve.tuning.forEach(p => el('circle', {cx: X(p[0]), cy: Y(p[1]), r: 4, fill: css(c), stroke: css('--surface-1'), 'stroke-width': 2}, svg)); });
  const vline = el('line', {y1: T, y2: H - B, stroke: css('--axis'), visibility: 'hidden'}, svg);
  svg.onmousemove = ev => { const bx = svg.getBoundingClientRect(), s = (ev.clientX - bx.left - L) / (W - L - R) * total;
    if (s < 0 || s > total) { hideTip(); vline.setAttribute('visibility', 'hidden'); return; }
    vline.setAttribute('x1', X(s)); vline.setAttribute('x2', X(s)); vline.setAttribute('visibility', 'visible');
    const near = r => { let b = null; for (const p of r.curve.train) if (!b || Math.abs(p[0] - s) < Math.abs(b[0] - s)) b = p; return b; };
    showTip(ev, `step ≈ ${Math.round(s).toLocaleString()} (${Math.round(100 * s / total)}%)` + series.map(([r]) => { const p = near(r);
      return `<br>${r.id}: ${p ? p[1].toFixed(4) : '–'}`; }).join('') + '<br><span class="muted">dots: tuning loss per epoch</span>'); };
  svg.onmouseleave = () => { hideTip(); vline.setAttribute('visibility', 'hidden'); };
}

function render() { const S = D.stages[stage]; stages(); cards(S); table(S); heat(S); bins(S); t7(S); curve(S); }
$('#metric').onchange = () => heat(D.stages[stage]); $('#t7run').onchange = () => t7(D.stages[stage]); $('#lrun').onchange = () => curve(D.stages[stage]);
render();
</script></body></html>
"""


def main() -> None:
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
