#!/usr/bin/env python3
"""
velocity_analysis_v3.py -- exploratory: four models of the merging velocity, human and mouse,
fitted on the full data (0% dropout; the Monte Carlo dropout layers are not used).
Same data, window and loss as velocity_analysis_v2.py (least squares on the linear scale over
E0 <= E <= --eps_max, x = E - E0, E0 = --eps_min), so model 2 is exactly the v2 model.

Definitions: x = E - E0; c(E) = 1 at E = P, 2P, 3P, ... (P = --period) and 0 elsewhere;
c1(E) = 1 at E = P only (the first spike) and 0 elsewhere.

    1  Single exponential
           v = V0 e^{-f x}
    2  Two exponentials + spikes (v2)
           v = V0 e^{-f x} + e^{-g x} (A + B c)
    3  + free first spike
           v = V0 e^{-f x} + e^{-g x} (A + B c + B1 c1)
    4  + free first spike + own spike decay
           v = V0 e^{-f x} + A e^{-g x} + e^{-h x} (B c + B1 c1)

Constraints: g > f in models 2-4, h > f in model 4. V0, A, B, B1 are linear and solved in closed
form for every set of rates; only the rates (f, g, h) are searched (coarse grid, then 3 zoom rounds).
first_spike_factor = 1 + B1/B: the height of the first spike relative to what the other spikes
would predict (1 = no correction, 0 = first spike absent).

Outputs (in --out_dir):
    velocity_v3_<tag>.html   per species: data, the four fits, relative errors, metrics, and a
                             sticky key with the name and equation of every model
    velocity_v3_<tag>.csv    parameters and metrics, one row per species x model

Terminal: the model list with equations, the fitted parameters and a comparison table.
AIC/BIC assume independent Gaussian errors, which is not true for noiseless data: use them as a
ranking that penalises the extra parameters, not as a test.

Put this file next to velocity_analysis_v2.py (it imports from it).

Usage:
    python velocity_analysis_v3.py
    python velocity_analysis_v3.py --peaks 3,6,9,12 --head_max 15 --models single,two,two_b1,two_b1_h
"""

import os
import csv
import json
import argparse
import numpy as np

from velocity_analysis_v2 import (HERE, NPZ_PREFIX, SPECIES, find_mc_dir, velocity_trials,
                                  spike_comb, r_squared, clean)

F_RANGE, G_RANGE = (-4.0, -0.3), (-2.5, 0.7)      # log10 search ranges of the rates (same as v2)


# --------------------------------------------------------------------------- #
# Models: design matrices for a batch of rate vectors, shape (m, k_linear, n_bins)
# --------------------------------------------------------------------------- #
def _exp(rates, x):
    return np.exp(-np.outer(rates, x))


def basis_single(p, x, c, c1):
    return np.stack([_exp(p[0], x)], axis=1)


def basis_two(p, x, c, c1):
    Ef, Eg = _exp(p[0], x), _exp(p[1], x)
    return np.stack([Ef, Eg, Eg * c], axis=1)


def basis_two_b1(p, x, c, c1):
    Ef, Eg = _exp(p[0], x), _exp(p[1], x)
    return np.stack([Ef, Eg, Eg * c, Eg * c1], axis=1)


def basis_two_b1_h(p, x, c, c1):
    Ef, Eg, Eh = _exp(p[0], x), _exp(p[1], x), _exp(p[2], x)
    return np.stack([Ef, Eg, Eh * c, Eh * c1], axis=1)


MODELS = {
    "single": dict(
        name="1 · Single exponential", color="#64748b", basis=basis_single,
        eq="v(E) = V₀ e^(−f x)", eq_html="v(E) = V<sub>0</sub> e<sup>−f x</sup>", constraint="",
        nl=["f"], lin=["V0"], ranges=[F_RANGE], valid=lambda p: np.ones(p[0].shape, bool),
        n_coarse=400, n_zoom=40),
    "two": dict(
        name="2 · Two exponentials + spikes (v2)", color="#dc2626", basis=basis_two,
        eq="v(E) = V₀ e^(−f x) + e^(−g x) (A + B c)",
        eq_html="v(E) = V<sub>0</sub> e<sup>−f x</sup> + e<sup>−g x</sup> (A + B c)", constraint="g > f",
        nl=["f", "g"], lin=["V0", "A", "B"], ranges=[F_RANGE, G_RANGE],
        valid=lambda p: p[1] > p[0], n_coarse=120, n_zoom=40),
    "two_b1": dict(
        name="3 · + free first spike", color="#0d9488", basis=basis_two_b1,
        eq="v(E) = V₀ e^(−f x) + e^(−g x) (A + B c + B₁ c₁)",
        eq_html="v(E) = V<sub>0</sub> e<sup>−f x</sup> + e<sup>−g x</sup> (A + B c + B<sub>1</sub> c<sub>1</sub>)",
        constraint="g > f",
        nl=["f", "g"], lin=["V0", "A", "B", "B1"], ranges=[F_RANGE, G_RANGE],
        valid=lambda p: p[1] > p[0], n_coarse=120, n_zoom=40),
    "two_b1_h": dict(
        name="4 · + free first spike + own spike decay", color="#9333ea", basis=basis_two_b1_h,
        eq="v(E) = V₀ e^(−f x) + A e^(−g x) + e^(−h x) (B c + B₁ c₁)",
        eq_html="v(E) = V<sub>0</sub> e<sup>−f x</sup> + A e<sup>−g x</sup> + e<sup>−h x</sup> (B c + B<sub>1</sub> c<sub>1</sub>)",
        constraint="g > f, h > f",
        nl=["f", "g", "h"], lin=["V0", "A", "B", "B1"], ranges=[F_RANGE, G_RANGE, G_RANGE],
        valid=lambda p: (p[1] > p[0]) & (p[2] > p[0]), n_coarse=45, n_zoom=17),
}


# --------------------------------------------------------------------------- #
# Fitting: variable projection on a rate grid
# --------------------------------------------------------------------------- #
def _solve(spec, params, x, y, c, c1):
    """For a batch of rate vectors: SSE and closed-form linear coefficients."""
    D = spec["basis"](params, x, c, c1)
    G = D @ D.transpose(0, 2, 1)
    r = D @ y
    tr = np.trace(G, axis1=1, axis2=2)
    G = G + (1e-12 * tr[:, None, None] + 1e-300) * np.eye(G.shape[1])
    beta = np.linalg.solve(G, r[..., None])[..., 0]
    return float(y @ y) - (beta * r).sum(-1), beta


def _grid_sse(spec, axes, x, y, c, c1, chunk=3000):
    mesh = np.meshgrid(*axes, indexing="ij")
    flat = [m.ravel() for m in mesh]
    sse = np.empty(flat[0].size)
    for s in range(0, sse.size, chunk):
        sse[s:s + chunk] = _solve(spec, [a[s:s + chunk] for a in flat], x, y, c, c1)[0]
    sse[~spec["valid"](flat) | ~np.isfinite(sse)] = np.inf
    return sse.reshape(mesh[0].shape)


def fit_model(spec, x, y, c, c1, zoom_rounds=3):
    axes = [np.logspace(lo, hi, spec["n_coarse"]) for lo, hi in spec["ranges"]]
    best_sse, best_p = np.inf, None
    for _ in range(zoom_rounds + 1):
        sse = _grid_sse(spec, axes, x, y, c, c1)
        idx = np.unravel_index(int(np.argmin(sse)), sse.shape)
        if sse[idx] < best_sse:
            best_sse, best_p = sse[idx], [float(a[i]) for a, i in zip(axes, idx)]
        axes = [np.geomspace(a[max(i - 1, 0)], a[min(i + 1, a.size - 1)], spec["n_zoom"])
                for a, i in zip(axes, idx)]
    pv = [np.array([v]) for v in best_p]
    beta = _solve(spec, pv, x, y, c, c1)[1][0]
    model = beta @ spec["basis"](pv, x, c, c1)[0]
    edge = [n for n, v, (lo, hi) in zip(spec["nl"], best_p, spec["ranges"])
            if v <= 10 ** lo * 1.05 or v >= 10 ** hi / 1.05]
    return dict(nl=dict(zip(spec["nl"], best_p)), lin=dict(zip(spec["lin"], map(float, beta))),
                edge=edge), model


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _rms(a):
    a = a[np.isfinite(a)]
    return float(np.sqrt((a ** 2).mean())) if a.size else np.nan


def compute_metrics(e, y, m, k, fit, peaks, head_max):
    n = y.size
    res = y - m
    sse = float((res ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(y != 0, 100.0 * res / y, np.nan)
    r2_log = np.nan
    if np.all(y > 0) and np.all(m > 0):
        ly, lm = np.log(y), np.log(m)
        r2_log = 1 - float(((ly - lm) ** 2).sum()) / float(((ly - ly.mean()) ** 2).sum())
    out = dict(k=k, r2=r_squared(y, m), r2_log=r2_log, rel_rms=_rms(rel),
               rel_rms_head=_rms(rel[e <= head_max]),
               aic=float(n * np.log(sse / n) + 2 * k) if sse > 0 else np.nan,
               bic=float(n * np.log(sse / n) + k * np.log(n)) if sse > 0 else np.nan,
               first_spike_factor=np.nan, peaks={})
    lin = fit["lin"]
    if "B1" in lin and lin.get("B"):
        out["first_spike_factor"] = 1 + lin["B1"] / lin["B"]
    for P in peaks:
        i = int(np.argmin(np.abs(e - P)))
        out["peaks"][f"{P:g}"] = float(rel[i]) if abs(e[i] - P) <= 0.5 else np.nan
    return out, rel


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyse(args):
    keys = [k for k in args.models if k in MODELS]
    species, fits = {}, []
    pct = int(args.dropout)
    for sp, name in SPECIES.items():
        path = os.path.join(args.mc_dir, NPZ_PREFIX + sp + ".npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue
        d = np.load(path)
        kc, kn = f"{args.chrom}__drop{pct:02d}__counts_trials", f"{args.chrom}__drop{pct:02d}__n_sites"
        if kc not in d.files:
            print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout, skipping")
            continue
        eps = d["eps"].astype(np.float64)
        step = eps[1] - eps[0] if eps.size > 1 else eps[0]
        win = (eps >= args.eps_min) & (eps <= args.eps_max)
        if win.sum() < 8:
            print(f"[!] {sp}: too few eps bins inside the window, skipping")
            continue
        e = eps[win]
        x = e - args.eps_min
        comb = spike_comb(e, args.period, step)
        c1 = comb * (np.round(e / args.period) == 1)
        use = [k for k in keys if "B1" not in MODELS[k]["lin"] or c1.sum() > 0]
        if len(use) < len(keys):
            print(f"[!] {sp}: E = {args.period:g} is not inside the window, models with B1 skipped")
        n0 = int(d[kn])
        y = velocity_trials(d[kc].astype(np.float64), n0, step).mean(axis=0)[win]
        models = {}
        for key in use:
            spec = MODELS[key]
            print(f"  [{sp}] fitting model {spec['name']} ...", flush=True)
            fit, m = fit_model(spec, x, y, comb, c1)
            if fit["edge"]:
                print(f"  [!] {sp} {key}: {', '.join(fit['edge'])} at the edge of its search range")
            k_par = len(spec["nl"]) + len(spec["lin"])
            met, rel = compute_metrics(e, y, m, k_par, fit, args.peaks, args.head_max)
            models[key] = {"model": m.tolist(), "rel": rel.tolist(),
                           "params": {**fit["nl"], **fit["lin"]}, "metrics": met}
            fits.append(dict(species=sp, model=key, model_name=spec["name"], n0=n0, **fit["nl"], **fit["lin"],
                             k=k_par, first_spike_factor=met["first_spike_factor"], r2=met["r2"],
                             r2_log=met["r2_log"], rel_rms_pct=met["rel_rms"],
                             rel_rms_head_pct=met["rel_rms_head"], aic=met["aic"], bic=met["bic"],
                             **{f"relerr_E{p}_pct": v for p, v in met["peaks"].items()}))
        species[sp] = {"name": name, "pct": pct, "eps": e.tolist(), "data": y.tolist(),
                       "model_keys": use, "models": models}
    if not fits:
        raise SystemExit("No data loaded. Check --mc_dir and --chrom.")
    return species, fits


def print_report(species, args):
    print("\nModels (x = E - E0; c = 1 at E = P, 2P, 3P, ...; c1 = 1 at E = P only):")
    for k in args.models:
        s = MODELS[k]
        print(f"  {s['name']}\n      {s['eq']}" + (f"    [{s['constraint']}]" if s["constraint"] else ""))
    for sp, S in species.items():
        keys = S["model_keys"]
        print(f"\n=== {S['name']} ===")
        for k in keys:
            print(f"{MODELS[k]['name']}:\n    " + "  ".join(f"{n} = {v:.4g}" for n, v in S["models"][k]["params"].items()))
        best = min(S["models"][k]["metrics"]["aic"] for k in keys)
        pk = [f"{P:g}" for P in args.peaks]
        print(f"\nrel err % = (data - model)/data, positive = model too LOW; head = E <= {args.head_max:g} bp")
        print(f"{'model':<42s} {'k':>2s} {'R2':>8s} {'R2 log':>8s} {'RMS %':>7s} {'head %':>7s} "
              + " ".join(f"{'E=' + p:>7s}" for p in pk) + f" {'dAIC':>9s} {'1st-spk':>8s}")
        for k in keys:
            m = S["models"][k]["metrics"]
            print(f"{MODELS[k]['name']:<42s} {m['k']:>2d} {m['r2']:>8.4f} {m['r2_log']:>8.4f} {m['rel_rms']:>7.2f} "
                  f"{m['rel_rms_head']:>7.2f} " + " ".join(f"{m['peaks'][p]:>7.2f}" for p in pk)
                  + f" {m['aic'] - best:>9.1f} {m['first_spike_factor']:>8.2f}")
    print("\ndAIC is relative to the best model (0 = best); 1st-spk = 1 + B1/B (0 = first spike absent).")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Merging velocity: model comparison</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }
  h1 { font-size:20px; margin:0 0 14px; }
  .bar { display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
  .toggle { display:inline-flex; background:#f1f5f9; padding:4px; border-radius:8px; border:1px solid #e2e8f0; }
  .toggle button { border:none; background:transparent; padding:7px 14px; font-size:14px; font-weight:600; color:#475569; border-radius:6px; cursor:pointer; }
  .toggle button.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(0,0,0,.1); }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:10px; margin-bottom:14px; }
  #key { position:sticky; top:0; z-index:10; padding:10px 14px; box-shadow:0 2px 8px rgba(15,23,42,.08); }
  #key .m { display:flex; align-items:baseline; gap:8px; font-size:13px; line-height:1.7; }
  #key .m b { min-width:300px; }
  #key .eq { font-family:ui-monospace,Menlo,monospace; font-size:13px; }
  #key .cons { color:#64748b; font-size:12px; }
  #key .defs { margin-top:6px; padding-top:6px; border-top:1px solid #e2e8f0; font-size:12px; color:#475569; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; flex:none; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .grid .card { margin-bottom:0; }
  .pfit { width:100%; height:310px; }
  .prel { width:100%; height:200px; }
  @media (max-width:1100px){ .grid { grid-template-columns:1fr; } }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th, td { padding:6px 8px; border-bottom:1px solid #e2e8f0; text-align:right; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  td.params { text-align:left; white-space:normal; font-family:ui-monospace,Menlo,monospace; font-size:12px; color:#334155; }
  .best { font-weight:700; }
  .note { font-size:12px; color:#64748b; margin:8px 2px 0; }
</style>
</head>
<body>
<h1>Merging velocity: model comparison</h1>
<div class="card" id="key"></div>
<div class="bar">
  <div class="toggle" id="species"></div>
  <div class="toggle" id="yscale"><button class="active" data-v="linear">Linear y</button><button data-v="log">Log y</button></div>
  <div class="toggle" id="range"><button class="active" data-v="full">Full range</button><button data-v="zoom" id="zoomBtn">Zoom</button></div>
</div>
<div class="card"><div id="tbl"></div>
  <p class="note">rel. error = (data &minus; model)/data, positive = model too low; head = E &le; <span id="hm"></span> bp.
  &Delta;AIC is relative to the best model (0 = best; it assumes independent Gaussian errors, so use it as a ranking).
  1st spike = 1 + B<sub>1</sub>/B (1 = no correction, 0 = first spike absent).</p></div>
<div class="grid" id="grid"></div>
<script>
const D = __DATA__, CFG = __CFG__, M = CFG.models;
let sp = Object.keys(D)[0], yscale = 'linear', range = 'full';
const f = (x, d) => (x === null || x === undefined || !isFinite(x)) ? 'n/a' : x.toFixed(d);
const g3 = x => (x === null || !isFinite(x)) ? 'n/a' : Number(x).toPrecision(3);
document.getElementById('hm').textContent = CFG.head_max;

function key(){
  let h = '';
  D[sp].model_keys.forEach(k => {
    h += '<div class="m"><span class="sw" style="background:' + M[k].color + '"></span><b>' + M[k].name + '</b><span class="eq">' + M[k].eq_html + '</span>' +
         (M[k].constraint ? '<span class="cons">(' + M[k].constraint + ')</span>' : '') + '</div>';
  });
  h += '<div class="defs">x = E &minus; E<sub>0</sub> (E<sub>0</sub> = ' + CFG.eps_min + ' bp) &nbsp;·&nbsp; c(E) = 1 at E = ' + CFG.period + ', ' + (2 * CFG.period) + ', ' + (3 * CFG.period) +
       ', … bp and 0 elsewhere &nbsp;·&nbsp; c<sub>1</sub>(E) = 1 at E = ' + CFG.period + ' bp only (the first spike) and 0 elsewhere &nbsp;·&nbsp; V<sub>0</sub>, A, B, B<sub>1</sub> are amplitudes; f, g, h are decay rates (1/bp)</div>';
  document.getElementById('key').innerHTML = h;
}
function buttons(){
  const t = document.getElementById('species'); t.innerHTML = '';
  Object.keys(D).forEach(k => { const b = document.createElement('button'); b.textContent = D[k].name;
    b.className = k === sp ? 'active' : ''; b.onclick = () => { sp = k; buttons(); render(); }; t.appendChild(b); });
}
document.querySelectorAll('#yscale button').forEach(b => b.onclick = () => {
  yscale = b.dataset.v; document.querySelectorAll('#yscale button').forEach(x => x.classList.toggle('active', x === b)); render(); });

function table(S){
  const keys = S.model_keys, best = Math.min(...keys.map(k => S.models[k].metrics.aic));
  let h = '<table><tr><th>Model</th><th>k</th><th>R²</th><th>R² (log)</th><th>rel. RMS %</th><th>head RMS %</th>';
  CFG.peaks.forEach(P => h += '<th>E=' + P + ' %</th>');
  h += '<th>ΔAIC</th><th>1st spike</th><th style="text-align:left">Fitted parameters</th></tr>';
  keys.forEach(k => {
    const R = S.models[k], m = R.metrics;
    h += '<tr><td><span class="sw" style="background:' + M[k].color + '"></span>' + M[k].name + '</td><td>' + m.k + '</td><td>' + f(m.r2, 4) +
         '</td><td>' + f(m.r2_log, 4) + '</td><td>' + f(m.rel_rms, 2) + '</td><td>' + f(m.rel_rms_head, 2) + '</td>';
    CFG.peaks.forEach(P => h += '<td>' + f(m.peaks[String(P)], 2) + '</td>');
    h += '<td class="' + (m.aic === best ? 'best' : '') + '">' + f(m.aic - best, 1) + '</td><td>' + f(m.first_spike_factor, 2) + '</td>' +
         '<td class="params">' + Object.keys(R.params).map(n => n + '=' + g3(R.params[n])).join(', ') + '</td></tr>';
  });
  document.getElementById('tbl').innerHTML = h + '</table>';
}

document.getElementById('zoomBtn').textContent = 'Zoom (E ≤ ' + CFG.zoom_max + ' bp)';
document.querySelectorAll('#range button').forEach(b => b.onclick = () => {
  range = b.dataset.v; document.querySelectorAll('#range button').forEach(x => x.classList.toggle('active', x === b)); render(); });

function render(){
  const S = D[sp];
  key(); table(S);
  const ix = S.eps.map((e, i) => i).filter(i => range === 'full' || S.eps[i] <= CFG.zoom_max);
  const X = ix.map(i => S.eps[i]), Y = ix.map(i => S.data[i]);
  const pos = a => yscale === 'log' ? a.map(v => v > 0 ? v : null) : a;
  const cfg = {responsive:true, displayModeBar:false};
  // common relative-error range, set by the two-exponential variants (the single exponential is clipped to it)
  const refKeys = S.model_keys.filter(k => k !== 'single').length ? S.model_keys.filter(k => k !== 'single') : S.model_keys;
  let rmax = 0; refKeys.forEach(k => ix.forEach(i => { const v = S.models[k].rel[i]; if (v !== null && isFinite(v)) rmax = Math.max(rmax, Math.abs(v)); }));
  rmax = Math.max(1, Math.ceil(rmax * 1.1));
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  S.model_keys.forEach(k => {
    const R = S.models[k], m = R.metrics, c = document.createElement('div'); c.className = 'card';
    c.innerHTML = '<div class="pfit" id="fit_' + k + '"></div><div class="prel" id="rel_' + k + '"></div>'; grid.appendChild(c);
    const mod = ix.map(i => R.model[i]), rel = ix.map(i => R.rel[i]);
    const maxabs = Math.max(...rel.filter(v => v !== null && isFinite(v)).map(Math.abs));
    Plotly.newPlot('fit_' + k, [
      {x:X, y:pos(Y), mode:'lines+markers', name:'data', line:{color:'#1e3a8a', width:1.8}, marker:{size:range === 'zoom' ? 5 : 0}},
      {x:X, y:pos(mod), mode:'lines', name:'model', line:{color:M[k].color, width:2.5, dash:'dash'}}
    ], {title:{text:'<b>' + M[k].name + '</b><br><span style="font-size:12px">' + S.name + ' · R² = ' + f(m.r2, 4) + ' · rel. RMS = ' + f(m.rel_rms, 2) + '%</span>', font:{size:14}},
        xaxis:{gridcolor:'#f1f5f9'}, yaxis:{title:'Merges / bp', type:yscale, gridcolor:'#f1f5f9'},
        margin:{l:60, r:15, t:60, b:25}, hovermode:'x unified', legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.85)'}}, cfg);
    const shapes = CFG.peaks.filter(P => range === 'full' || P <= CFG.zoom_max).map(P => ({type:'line', xref:'x', yref:'paper', x0:P, x1:P, y0:0, y1:1, line:{color:'#cbd5e1', width:1, dash:'dot'}}));
    Plotly.newPlot('rel_' + k, [{x:X, y:rel, mode:'lines+markers', name:'rel. error', line:{color:M[k].color, width:1.5}, marker:{size:4}, showlegend:false}],
      {title:{text:'relative error, % (max |err| = ' + f(maxabs, 1) + '%' + (maxabs > rmax ? ', plot clipped to ±' + rmax + '%' : '') + ')', font:{size:12}},
       xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'},
       yaxis:{title:'%', gridcolor:'#f1f5f9', range:[-rmax, rmax], zeroline:true, zerolinecolor:'#64748b'},
       shapes:shapes, margin:{l:60, r:15, t:32, b:40}, hovermode:'x unified'}, cfg);
  });
}
buttons(); render();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Exploratory: four models of the merging velocity (human, mouse)")
    ap.add_argument("--mc_dir", default=find_mc_dir(), help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=os.path.abspath(os.path.join(HERE, "..", "Results")), help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--dropout", type=int, default=0, help="Dropout layer in percent (default: 0 = full data)")
    ap.add_argument("--eps_min", type=float, default=2.0, help="Window start and anchor E0 in bp (default: 2)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Window end in bp (default: 200)")
    ap.add_argument("--period", type=float, default=3.0, help="Spacing of the spikes in bp (default: 3)")
    ap.add_argument("--models", default=",".join(MODELS),
                    help=f"Comma-separated subset of {','.join(MODELS)} (default: all four)")
    ap.add_argument("--peaks", default="3,6,9,12", help="E values whose relative error is reported (default: 3,6,9,12)")
    ap.add_argument("--head_max", type=float, default=15.0, help="Head region for the RMS error, in bp (default: 15)")
    ap.add_argument("--zoom_max", type=float, default=40.0, help="Upper limit of the zoom panel in bp (default: 40)")
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in args.models if m not in MODELS]
    if bad:
        raise SystemExit(f"Unknown model(s): {', '.join(bad)}. Choose from {', '.join(MODELS)}.")
    args.peaks = [float(p) for p in args.peaks.split(",") if p.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    species, fits = analyse(args)
    print_report(species, args)

    tag = f"{args.chrom}_eps_{args.eps_min:g}_{args.eps_max:g}bp" + (f"_drop{args.dropout:02d}" if args.dropout else "")
    html_path = os.path.join(args.out_dir, f"velocity_v3_{tag}.html")
    csv_path = os.path.join(args.out_dir, f"velocity_v3_{tag}.csv")
    cfg = {"peaks": args.peaks, "zoom_max": args.zoom_max, "head_max": args.head_max,
           "eps_min": args.eps_min, "period": args.period,
           "models": {k: {n: MODELS[k][n] for n in ("name", "color", "eq_html", "constraint")} for k in MODELS}}
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(PAGE.replace("__DATA__", json.dumps(clean(species))).replace("__CFG__", json.dumps(cfg)))
    fields = []
    for r in fits:
        fields += [k for k in r if k not in fields]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(fits)
    print(f"\nSaved:\n  {html_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
