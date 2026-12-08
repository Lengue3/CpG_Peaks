#!/usr/bin/env python3
"""
velocity_analysis.py -- merging velocity vs Monte Carlo dropout, all analyses in one script.

Model (fitted per species and dropout layer, on the trial-mean velocity):

    v(E) = V0 * exp(-f * (E - E0))          E0 = --eps_min (default 2 bp)

  * V0 is the model velocity AT E0 (merges / bp); f is the decay rate (1/bp).
  * Least squares on the LINEAR scale over E0 <= E <= --eps_max, i.e. the fit minimises the same
    squared error that is reported as RMSE.
  * Metrics (same window, same model):
        rmse / mse           root mean / mean squared error of data vs model (merges / bp)
        rel_rmse             rmse / mean(model)  (dimensionless, comparable across N0 and species)
        r2                   1 - SSE/SST on the linear scale
        amp_<p>bp            data - model at E = p bp  (p = 3, 6, 9, 12);  rel_<p>bp = amp / model
        f_sd_trials, V0_sd_trials   SD of the same fit applied to every Monte Carlo trial
        V0_over_poisson      V0 / (N0 * f * exp(-f*E0));  1 for a memoryless (Poisson) CpG process

Outputs (in --out_dir; the analysis runs once, every output uses the same numbers):
    velocity_analysis_<tag>.csv        one row per species x dropout layer
    rate_vs_dropout_<tag>.html         f vs dropout, all species
    amplitudes_vs_dropout_<tag>.html   RMSE and peak deviations vs dropout, all species
    velocity_fit_<tag>.html            per species: data vs model per layer, f / V0 / R2 vs N0
    velocity_deviation_<tag>.html      per species: data vs model per layer, RMSE / peaks vs dropout

Usage:
    python velocity_analysis.py                       # everything, all species
    python velocity_analysis.py -s human mouse -d amp rate
    python velocity_analysis.py --eps_min 2 --eps_max 200 --chrom pooled
"""

import os
import csv
import json
import argparse
import colorsys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

NPZ_PREFIX = "mc_dropout_cores_repeats_masked_"
DEFAULT_EPS_MIN = 2.0     # window start AND anchor E0 of the model
DEFAULT_EPS_MAX = 200.0
PEAKS = (3, 6, 9, 12)     # bp positions at which the deviation from the model is reported
DASHBOARDS = ("rate", "amp", "fit", "deviation")

SPECIES_PALETTE = [
    "#2563eb", "#16a34a", "#dc2626", "#ca8a04", "#9333ea", "#0d9488", "#ea580c", "#0284c7",
    "#e11d48", "#059669", "#7c3aed", "#b45309", "#c026d3", "#0891b2", "#65a30d", "#4f46e5",
]
LAYER_PALETTE = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]
PEAK_COLORS = ["#2563eb", "#16a34a", "#ca8a04", "#dc2626"]


# =========================================================================== #
# Files / species
# =========================================================================== #
def generate_golden_ratio_color(idx):
    hue = (idx * 0.618033988749895) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.45, 0.75)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def find_mc_dir(script_dir=HERE):
    candidates = [os.path.abspath(os.path.join(script_dir, *([".."] * k), "multi_species_all_chr_local"))
                  for k in (1, 2, 3)]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def discover_species(mc_dir, selected_species=None):
    """Find available species; colours are assigned deterministically in alphabetical order."""
    available = []
    if os.path.exists(mc_dir):
        for fname in os.listdir(mc_dir):
            if fname.startswith(NPZ_PREFIX) and fname.endswith(".npz"):
                available.append(fname[len(NPZ_PREFIX):-len(".npz")])
    keys = available if (not selected_species or "all" in selected_species) else selected_species
    meta = {}
    for idx, sp in enumerate(sorted(keys)):
        color = SPECIES_PALETTE[idx] if idx < len(SPECIES_PALETTE) else generate_golden_ratio_color(idx)
        meta[sp] = {"name": sp.replace("_", " ").title(), "color": color}
    return meta


def file_tag(args):
    return f"{args.chrom}_eps_{args.eps_min:g}_{args.eps_max:g}bp"


# =========================================================================== #
# Velocity, model, metrics
# =========================================================================== #
def velocity_trials(counts_trials, n0, step):
    """v(E) = (N(E - step) - N(E)) / step for every trial; the first bin starts from n0 clusters."""
    prev = np.concatenate([np.full((counts_trials.shape[0], 1), n0), counts_trials[:, :-1]], axis=1)
    return (prev - counts_trials) / step


_F_COARSE = np.logspace(-4, -0.3, 400)   # candidate decay rates, 1/bp


def fit_anchored(eps, v, e0):
    """Least-squares fit of v(E) = V0 * exp(-f * (E - e0)) on the linear scale.

    For a fixed f the best V0 is closed-form, so only f is searched (coarse log grid, then a
    fine grid around the best cell). Deterministic, no starting guess, no scipy needed.
    """
    bad = dict(V0=np.nan, f=np.nan, r2=np.nan, mse=np.nan, rmse=np.nan, rel_rmse=np.nan)
    eps, v = np.asarray(eps, float), np.asarray(v, float)
    ok = np.isfinite(v)
    x, y = eps[ok] - e0, v[ok]
    if x.size < 3 or not np.any(y > 0):
        return bad
    yy = float(y @ y)

    def profile(fs):
        G = np.exp(-np.outer(fs, x))
        gg, gy = (G * G).sum(axis=1), G @ y
        return yy - gy ** 2 / gg, gy / gg          # (SSE, best V0) for every f

    sse, _ = profile(_F_COARSE)
    i = int(np.argmin(sse))
    fine = np.linspace(_F_COARSE[max(i - 1, 0)], _F_COARSE[min(i + 1, _F_COARSE.size - 1)], 400)
    sse, v0s = profile(fine)
    j = int(np.argmin(sse))
    f, V0 = float(fine[j]), float(v0s[j])

    model = V0 * np.exp(-f * x)
    res = y - model
    mse = float(res @ res) / y.size
    sst = float(((y - y.mean()) ** 2).sum())
    return dict(V0=V0, f=f, r2=(1 - mse * y.size / sst) if sst > 0 else np.nan,
                mse=mse, rmse=mse ** 0.5, rel_rmse=mse ** 0.5 / float(model.mean()))


def peak_deviations(eps, v, model, peaks=PEAKS, tol=0.5):
    out = {}
    for p in peaks:
        d = r = np.nan
        if eps.size:
            i = int(np.argmin(np.abs(eps - p)))
            if abs(eps[i] - p) <= tol and np.isfinite(model[i]) and model[i] > 0:
                d = float(v[i] - model[i])
                r = d / float(model[i])
        out[f"amp_{p}bp"], out[f"rel_{p}bp"] = d, r
    return out


def _sd(vals):
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    return float(a.std()) if a.size > 1 else np.nan


def analyse_layer(eps, vt, e0, n0):
    """eps: window grid (n,), vt: trials x n velocities inside the window. Returns (metrics, model)."""
    v_mean = vt.mean(axis=0)
    m = fit_anchored(eps, v_mean, e0)
    ok = np.isfinite(m["f"])
    model = m["V0"] * np.exp(-m["f"] * (eps - e0)) if ok else np.full(eps.size, np.nan)
    m.update(peak_deviations(eps, v_mean, model))
    trials = [fit_anchored(eps, vt[t], e0) for t in range(vt.shape[0])]
    m["V0_sd_trials"] = _sd([t["V0"] for t in trials])
    m["f_sd_trials"] = _sd([t["f"] for t in trials])
    # For a memoryless (Poisson) CpG process v(E) = N0 * f * exp(-f E), so V0 = N0 * f * exp(-f E0).
    m["n0_times_f"] = n0 * m["f"] if ok else np.nan
    m["V0_over_poisson"] = m["V0"] / (n0 * m["f"] * np.exp(-m["f"] * e0)) if ok and m["f"] > 0 else np.nan
    return m, model


def iter_layers(args, species_cfg):
    """Yield one dict per (species, dropout layer) with curves (full eps grid) and fit metrics."""
    for sp, meta in species_cfg.items():
        path = os.path.join(args.mc_dir, NPZ_PREFIX + sp + ".npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue
        d = np.load(path)
        eps = d["eps"].astype(np.float64)
        step = eps[1] - eps[0] if eps.size > 1 else eps[0]
        if abs(eps[0] - step) > 1e-9:
            print(f"[!] {sp}: eps[0]={eps[0]:g} != step={step:g}; the first-bin velocity assumes "
                  f"the grid starts one step above 0")
        win = (eps >= args.eps_min) & (eps <= args.eps_max)
        if win.sum() < 3:
            print(f"[!] {sp}: fewer than 3 eps bins inside [{args.eps_min:g}, {args.eps_max:g}], skipping")
            continue
        for pct in sorted(int(p) for p in d["dropout_pct"]):
            kc = f"{args.chrom}__drop{pct:02d}__counts_trials"
            kn = f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in d.files:
                print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout")
                continue
            n0 = int(d[kn])
            vt = velocity_trials(d[kc].astype(np.float64), n0, step)
            m, model_win = analyse_layer(eps[win], vt[:, win], args.eps_min, n0)
            model = np.full(eps.size, np.nan)
            model[win] = model_win
            yield dict(species=sp, name=meta["name"], color=meta["color"], pct=pct, n0=n0,
                       n_trials=vt.shape[0], eps=eps, win=win, v_mean=vt.mean(axis=0),
                       v_sd=vt.std(axis=0), model=model, m=m)


def collect(args):
    """Run the analysis once. Returns (csv_rows, dashboard_data incl. curves)."""
    rows, species = [], {}
    for L in iter_layers(args, discover_species(args.mc_dir, args.species)):
        row = {"species": L["species"], "species_name": L["name"], "chrom": args.chrom,
               "dropout_pct": L["pct"], "n0": L["n0"], "n_trials": L["n_trials"],
               "eps_min": args.eps_min, "eps_max": float(L["eps"][L["win"]].max())}
        row.update(L["m"])
        rows.append(row)

        S = species.setdefault(L["species"], {"name": L["name"], "color": L["color"], "layers": []})
        S.setdefault("eps", L["eps"])
        S["layers"].append({"pct": L["pct"], "n0": L["n0"], **L["m"],
                            "v_mean": L["v_mean"], "v_sd": L["v_sd"], "model": L["model"]})
    if not rows:
        raise SystemExit("No data loaded. Check --mc_dir, --species and --chrom.")
    data = {"chrom": args.chrom, "eps_min": args.eps_min, "eps_max": rows[0]["eps_max"],
            "peaks": list(PEAKS), "layer_palette": LAYER_PALETTE, "peak_colors": PEAK_COLORS,
            "species": species}
    return rows, data


def without_curves(data):
    """Copy of the dashboard data without the (large) velocity curves, for the dot-plot pages."""
    out = {k: v for k, v in data.items() if k != "species"}
    out["species"] = {k: {"name": S["name"], "color": S["color"],
                          "layers": [{kk: vv for kk, vv in L.items() if kk not in ("v_mean", "v_sd", "model")}
                                     for L in S["layers"]]}
                      for k, S in data["species"].items()}
    return out


def to_jsonable(o):
    """numpy -> plain python; NaN/inf -> None (null in JSON)."""
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# =========================================================================== #
# HTML shell shared by all dashboards
# =========================================================================== #
CSS = r"""
  :root { --bg:#f8fafc; --card:#fff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --blue:#2563eb; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; }
  .header { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 24px; margin-bottom:16px; }
  h1 { font-size:21px; margin:0 0 6px; } .sub { font-size:14px; color:var(--muted); }
  .controls { display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-top:14px; }
  .toggle { display:inline-flex; background:#f1f5f9; padding:4px; border-radius:8px; border:1px solid var(--border); }
  .toggle button { border:none; background:transparent; padding:7px 14px; font-size:13px; font-weight:600; color:var(--muted); border-radius:6px; cursor:pointer; }
  .toggle button.active { background:var(--card); color:var(--text); box-shadow:0 1px 2px rgba(0,0,0,.1); }
  .tabs { display:flex; gap:8px; border-bottom:2px solid var(--border); margin-bottom:16px; flex-wrap:wrap; }
  .tab { border:none; background:transparent; padding:10px 20px; font-size:14px; font-weight:600; color:var(--muted); cursor:pointer; border-bottom:3px solid transparent; }
  .tab.active { color:var(--blue); border-bottom-color:var(--blue); background:#eff6ff; border-radius:6px 6px 0 0; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .grid3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:14px; }
  .grid3 .card, .grid .card { margin-bottom:0; }
  .panel { height:300px; width:100%; } .chart { height:380px; width:100%; } .big { height:550px; width:100%; }
  .summary { display:grid; grid-template-columns:1fr 1fr 1fr; gap:14px; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th,td { padding:6px 10px; text-align:right; border-bottom:1px solid var(--border); }
  th:first-child,td:first-child { text-align:left; } th { background:#f1f5f9; color:var(--muted); font-weight:600; }
  .legend { display:flex; gap:18px; font-size:13px; color:var(--muted); flex-wrap:wrap; }
  .sw { display:inline-block; width:22px; height:0; border-top:3px solid; vertical-align:middle; margin-right:6px; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
  @media (max-width:1300px){ .grid3{grid-template-columns:1fr 1fr;} }
  @media (max-width:1000px){ .grid,.grid3,.summary{grid-template-columns:1fr;} }
"""

MODEL_SUB = ("Model: v(&epsilon;) = V<sub>0</sub> &middot; e<sup>&minus;f&middot;(&epsilon;&minus;E<sub>0</sub>)</sup>, "
             "E<sub>0</sub> = <span id=\"e0\"></span> bp, least-squares fit on the linear scale over "
             "<span id=\"window\"></span> (trial-mean velocity of each dropout layer).")

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>__CSS__</style>
</head>
<body>
<div class="header">
  <h1>__H1__ &mdash; <span id="chrom"></span></h1>
  <div class="sub">__SUB__</div>
  __CONTROLS__
</div>
__BODY__
<script>
const D = __DATA__;
const CFG = {responsive:true, displayModeBar:false};
const fmt = (x,d=4) => (x===null||x===undefined||!isFinite(x)) ? 'n/a' : Number(x).toPrecision(d);
document.getElementById('chrom').textContent = D.chrom;
document.getElementById('window').textContent = D.eps_min + ' to ' + D.eps_max + ' bp';
document.getElementById('e0').textContent = D.eps_min;
__JS__
</script>
</body>
</html>
"""


def write_page(path, title, h1, body, js, data, controls=""):
    html = (PAGE.replace("__TITLE__", title).replace("__CSS__", CSS).replace("__H1__", h1)
            .replace("__SUB__", MODEL_SUB).replace("__CONTROLS__", controls).replace("__BODY__", body)
            .replace("__JS__", js).replace("__DATA__", json.dumps(to_jsonable(data))))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)


# ---- page 1: rate f vs dropout (all species) ------------------------------- #
RATE_BODY = '<div class="card"><div id="plot" class="big"></div></div>\n<div class="card"><div id="table"></div></div>'

RATE_JS = r"""
const traces = []; let rows = '';
Object.keys(D.species).forEach(k => {
  const S = D.species[k], Ls = S.layers;
  traces.push({
    x: Ls.map(L=>L.pct), y: Ls.map(L=>L.f), mode:'markers+lines', name:S.name, cliponaxis:false,
    error_y: {type:'data', array:Ls.map(L=>L.f_sd_trials), visible:true, thickness:1, width:3, color:S.color},
    marker:{size:11, color:S.color, symbol:'circle', line:{color:'#ffffff', width:1.5}},
    line:{color:S.color, width:2, dash:'dot'},
    text: Ls.map(L => '<b>'+S.name+'</b><br>Dropout: '+L.pct+'%<br>f: '+fmt(L.f,5)+' ± '+fmt(L.f_sd_trials,2)+' (trial SD)'
      +'<br>V0: '+fmt(L.V0,5)+'<br>R²: '+fmt(L.r2,3)+'<br>RMSE / model: '+fmt(L.rel_rmse,3)+'<br>N0: '+L.n0.toLocaleString()),
    hoverinfo:'text'
  });
  Ls.forEach(L => { rows += '<tr><td><span class="dot" style="background:'+S.color+'"></span>'+S.name+'</td><td>'+L.pct+'%</td><td>'
    +fmt(L.f,5)+'</td><td>'+fmt(L.f_sd_trials,2)+'</td><td>'+fmt(L.V0,5)+'</td><td>'+fmt(L.r2,3)+'</td><td>'+fmt(L.rel_rmse,3)
    +'</td><td>'+L.n0.toLocaleString()+'</td></tr>'; });
});
const maxPct = Math.max(...Object.values(D.species).flatMap(S => S.layers.map(L => L.pct)));
Plotly.newPlot('plot', traces, {
  xaxis:{title:{text:'Dropout (%)', font:{size:14}}, gridcolor:'#f1f5f9', range:[0, maxPct], dtick:10, zeroline:false},
  yaxis:{title:{text:'Rate f (1/bp)', font:{size:14}}, gridcolor:'#f1f5f9', zerolinecolor:'#cbd5e1'},
  margin:{l:70,r:40,t:30,b:60}, hovermode:'closest', showlegend:true,
  legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.9)', bordercolor:'#e2e8f0', borderwidth:1}
}, CFG);
document.getElementById('table').innerHTML = '<table><thead><tr><th>Species</th><th>Dropout</th><th>Rate f (1/bp)</th><th>f SD (trials)</th>'
  +'<th>V0 (merges/bp)</th><th>R²</th><th>RMSE / model</th><th>N0</th></tr></thead><tbody>'+rows+'</tbody></table>';
"""

# ---- page 2: RMSE and peak deviations vs dropout (all species) ------------- #
AMP_CONTROLS = ('<div class="controls"><div class="toggle" id="mode">'
                '<button class="active" data-v="abs">Absolute (merges / bp)</button>'
                '<button data-v="rel">Relative to model</button></div></div>')

AMP_BODY = '<div class="grid3" id="grid"></div>\n<div class="card"><div id="table"></div></div>'

AMP_JS = r"""
const PANELS = [{id:'rmse', title:'RMSE of data vs model', abs:'rmse', rel:'rel_rmse', absT:'RMSE (merges / bp)', relT:'RMSE / mean model'}]
  .concat(D.peaks.map(p => ({id:'p'+p, title:'Deviation at '+p+' bp', abs:'amp_'+p+'bp', rel:'rel_'+p+'bp',
                             absT:'Δv at '+p+' bp (merges / bp)', relT:'Δv / model at '+p+' bp'})));
let mode = 'abs';
document.querySelectorAll('#mode button').forEach(b => b.onclick = () => {
  mode = b.dataset.v; document.querySelectorAll('#mode button').forEach(x => x.classList.toggle('active', x===b)); render();
});
const maxPct = Math.max(...Object.values(D.species).flatMap(S => S.layers.map(L => L.pct)));

function render(){
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  PANELS.forEach(P => {
    const div = document.createElement('div'); div.className = 'card'; div.innerHTML = '<div class="chart" id="'+P.id+'"></div>'; grid.appendChild(div);
    const key = P[mode], xt = mode === 'abs' ? P.absT : P.relT;
    const traces = Object.keys(D.species).map(k => {
      const S = D.species[k];
      return {x:S.layers.map(L=>L.pct), y:S.layers.map(L=>L[key]), mode:'markers+lines', name:S.name, cliponaxis:false,
        marker:{size:10, color:S.color, line:{color:'#fff', width:1.5}}, line:{color:S.color, width:2, dash:'dot'},
        text:S.layers.map(L => '<b>'+S.name+'</b><br>Dropout: '+L.pct+'%<br>'+xt+': '+fmt(L[key],4)+'<br>f: '+fmt(L.f,5)+'<br>R²: '+fmt(L.r2,3)),
        hoverinfo:'text'};
    });
    Plotly.newPlot(P.id, traces, {
      title:{text:'<b>'+P.title+'</b>', font:{size:14}},
      xaxis:{title:{text:'Dropout (%)', font:{size:12}}, gridcolor:'#f1f5f9', range:[0, maxPct], dtick:10, zeroline:false},
      yaxis:{title:{text:xt, font:{size:12}}, gridcolor:'#f1f5f9', zerolinecolor:'#cbd5e1'},
      margin:{l:65,r:30,t:40,b:50}, hovermode:'closest', showlegend:true,
      legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.85)', bordercolor:'#e2e8f0', borderwidth:1}
    }, CFG);
  });
}

let rows = '';
Object.keys(D.species).forEach(k => {
  const S = D.species[k];
  S.layers.forEach(L => {
    rows += '<tr><td><span class="dot" style="background:'+S.color+'"></span>'+S.name+'</td><td>'+L.pct+'%</td><td>'+fmt(L.rmse,4)+'</td><td>'+fmt(L.rel_rmse,3)+'</td>'
      + D.peaks.map(p => '<td>'+fmt(L['amp_'+p+'bp'],4)+'</td>').join('') + '<td>'+fmt(L.f,5)+'</td><td>'+fmt(L.r2,3)+'</td></tr>';
  });
});
document.getElementById('table').innerHTML = '<table><thead><tr><th>Species</th><th>Dropout</th><th>RMSE</th><th>RMSE / model</th>'
  + D.peaks.map(p => '<th>Δv '+p+' bp</th>').join('') + '<th>f (1/bp)</th><th>R²</th></tr></thead><tbody>'+rows+'</tbody></table>';
render();
"""

# ---- pages 3 and 4: tabbed per-species pages (data vs model for every layer) #
TABBED_CONTROLS = r"""<div class="controls">
    <div class="toggle" id="yscale"><button class="active" data-v="linear">Linear y</button><button data-v="log">Log y</button></div>
    <div class="legend">
      <span><span class="sw" style="border-color:#2563eb"></span>Data (trial mean, &plusmn;1 SD band)</span>
      <span><span class="sw" style="border-color:#dc2626;border-top-style:dashed"></span>Fitted model</span>
      <span><span class="sw" style="border-color:#94a3b8;border-top-width:10px;opacity:.4"></span>Fit window</span>
      <span><span class="sw" style="border-color:#64748b;border-top-style:dotted"></span>3, 6, 9, 12 bp</span>
    </div>
  </div>"""

TABBED_BODY = r"""<div class="tabs" id="tabs"></div>
<div class="grid" id="grid"></div>
<div class="card"><div class="summary">
  <div id="s1" class="panel"></div><div id="s2" class="panel"></div><div id="s3" class="panel"></div>
</div></div>
<div class="card"><div id="table"></div></div>"""

TABBED_JS = r"""
let sp = Object.keys(D.species)[0], yscale = 'linear';
function tabs(){
  const t = document.getElementById('tabs'); t.innerHTML = '';
  Object.keys(D.species).forEach(k => {
    const b = document.createElement('button'); b.className = 'tab' + (k===sp?' active':''); b.textContent = D.species[k].name;
    b.onclick = () => { sp = k; tabs(); render(); }; t.appendChild(b);
  });
}
document.querySelectorAll('#yscale button').forEach(b => b.onclick = () => {
  yscale = b.dataset.v; document.querySelectorAll('#yscale button').forEach(x => x.classList.toggle('active', x===b)); render();
});
function renderLayers(S, titleFn){
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  const lg = yscale === 'log', pos = x => (x === null || (lg && !(x > 0))) ? null : x;
  const shapes = [{type:'rect', xref:'x', yref:'paper', x0:D.eps_min, x1:D.eps_max, y0:0, y1:1, fillcolor:'rgba(148,163,184,0.15)', line:{width:0}, layer:'below'}]
    .concat(D.peaks.map(p => ({type:'line', xref:'x', yref:'paper', x0:p, x1:p, y0:0, y1:1, line:{color:'rgba(100,116,139,0.45)', width:1, dash:'dot'}})));
  S.layers.forEach((L, i) => {
    const col = D.layer_palette[i % D.layer_palette.length], div = document.createElement('div');
    div.className = 'card'; div.innerHTML = '<div class="panel" id="p'+i+'"></div>'; grid.appendChild(div);
    const up = L.v_mean.map((m,j)=>pos(m+L.v_sd[j])), lo = L.v_mean.map((m,j)=>lg ? pos(m-L.v_sd[j]) : Math.max(m-L.v_sd[j],0));
    const vm = L.v_mean.map(pos), md = L.model.map(pos);
    const pv = L.v_mean.filter((v,j)=>v>0 && S.eps[j]>=D.eps_min);
    const yr = lg && pv.length ? [Math.log10(Math.min(...pv))-0.15, Math.log10(Math.max(...pv))+0.15] : undefined;
    const tr = [];
    if (Math.max(...L.v_sd) > 0) {
      tr.push({x:S.eps, y:up, mode:'lines', line:{width:0}, hoverinfo:'skip', showlegend:false});
      tr.push({x:S.eps, y:lo, mode:'lines', line:{width:0}, fill:'tonexty', fillcolor:'rgba(37,99,235,0.18)', hoverinfo:'skip', showlegend:false});
    }
    tr.push({x:S.eps, y:vm, mode:'lines', name:'data', line:{color:col, width:2}, hovertemplate:'eps %{x} bp<br>v %{y:,.1f}<extra>data</extra>'});
    tr.push({x:S.eps, y:md, mode:'lines', name:'model', line:{color:'#dc2626', width:2, dash:'dash'}, connectgaps:false, hovertemplate:'eps %{x} bp<br>model %{y:,.1f}<extra>fit</extra>'});
    Plotly.newPlot('p'+i, tr, {
      title:{text:titleFn(L), font:{size:12}},
      xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'}, yaxis:{title:'Merging velocity (merges / bp)', type:yscale, range:yr, gridcolor:'#f1f5f9'},
      shapes:shapes, margin:{l:60,r:15,t:40,b:45}, showlegend:false, hovermode:'x unified'
    }, CFG);
  });
}
const sumLayout = (t, xt, yt, xlog, ylog) => ({title:{text:'<b>'+t+'</b>', font:{size:13}},
  xaxis:{title:xt, type:xlog?'log':'linear', gridcolor:'#f1f5f9'}, yaxis:{title:yt, type:ylog?'log':'linear', gridcolor:'#f1f5f9'},
  margin:{l:60,r:15,t:40,b:45}, showlegend:true});
function render(){ const S = D.species[sp]; renderLayers(S, layerTitle); renderSummary(S); }
"""

# ---- page 3: summaries vs N0 ------------------------------------------------ #
FIT_JS = r"""
const layerTitle = L => '<b>'+L.pct+'% loss</b> — N0 = '+L.n0.toLocaleString()+'  |  f = '+fmt(L.f)+'   V0 = '+fmt(L.V0,5)+'   R² = '+fmt(L.r2,3);

function renderSummary(S){
  const n0 = S.layers.map(L=>L.n0), pct = S.layers.map(L=>L.pct);
  const line = (y, name) => ({x:n0, y:y, mode:'lines+markers', text:pct.map(p=>p+'% loss'), marker:{size:8, color:D.layer_palette},
    line:{color:'#475569', width:1}, hovertemplate:'%{text}<br>N0 %{x:,}<br>'+name+' %{y:.5g}<extra></extra>'});
  const xt = 'N0 (CpGs at start)';
  Plotly.newPlot('s1', [line(S.layers.map(L=>L.f),'f')], sumLayout('Fitted rate f vs N0', xt, 'f (1/bp)', true, true), CFG);
  Plotly.newPlot('s2', [line(S.layers.map(L=>L.V0),'V0')], sumLayout('Fitted V0 (velocity at E0) vs N0', xt, 'V0 (merges / bp)', true, true), CFG);
  Plotly.newPlot('s3', [line(S.layers.map(L=>L.r2),'R2')], sumLayout('Fit quality vs N0', xt, 'R² (linear scale)', true, false), CFG);
  let h = '<table><tr><th>Dropout</th><th>N0</th><th>f (1/bp)</th><th>f SD (trials)</th><th>V0</th><th>N0 × f</th>'
        + '<th>V0 / Poisson</th><th>R²</th><th>RMSE</th><th>RMSE / model</th></tr>';
  S.layers.forEach(L => { h += '<tr><td>'+L.pct+'%</td><td>'+L.n0.toLocaleString()+'</td><td>'+fmt(L.f,4)+'</td><td>'+fmt(L.f_sd_trials,2)+'</td><td>'+fmt(L.V0,5)
    +'</td><td>'+fmt(L.n0_times_f,5)+'</td><td>'+fmt(L.V0_over_poisson,4)+'</td><td>'+fmt(L.r2,3)+'</td><td>'+fmt(L.rmse,4)+'</td><td>'+fmt(L.rel_rmse,3)+'</td></tr>'; });
  document.getElementById('table').innerHTML = h + '</table>';
}
tabs(); render();
"""

# ---- page 4: summaries vs dropout ------------------------------------------- #
DEV_JS = r"""
const layerTitle = L => '<b>'+L.pct+'% loss</b> — N0 = '+L.n0.toLocaleString()+'  |  RMSE = '+fmt(L.rmse,4)+' ('+fmt(100*L.rel_rmse,3)+'% of model)  |  R² = '+fmt(L.r2,3);

function renderSummary(S){
  const pct = S.layers.map(L=>L.pct), xt = 'Dropout (%)';
  const line = (y, name, color) => ({x:pct, y:y, mode:'lines+markers', name:name, marker:{size:8}, line:{color:color, width:2}});
  Plotly.newPlot('s1', [line(S.layers.map(L=>L.f),'f','#2563eb')], sumLayout('Fitted rate f vs dropout', xt, 'f (1/bp)'), CFG);
  Plotly.newPlot('s2', D.peaks.map((p,i) => line(S.layers.map(L=>L['amp_'+p+'bp']), 'Peak '+p+' bp', D.peak_colors[i])),
                 sumLayout('Peak deviations (Δv = data − model) vs dropout', xt, 'Δv (merges / bp)'), CFG);
  Plotly.newPlot('s3', [line(S.layers.map(L=>L.rmse),'RMSE','#0d9488')], sumLayout('RMSE of data vs model vs dropout', xt, 'RMSE (merges / bp)'), CFG);
  let h = '<table><tr><th>Species</th><th>Dropout</th><th>RMSE</th><th>RMSE / model</th>'
        + D.peaks.map(p => '<th>Δv '+p+' bp</th>').join('') + '<th>f (1/bp)</th><th>V0</th><th>R²</th></tr>';
  S.layers.forEach(L => { h += '<tr><td>'+S.name+'</td><td>'+L.pct+'%</td><td>'+fmt(L.rmse,4)+'</td><td>'+fmt(L.rel_rmse,3)+'</td>'
    + D.peaks.map(p => '<td>'+fmt(L['amp_'+p+'bp'],4)+'</td>').join('')
    + '<td>'+fmt(L.f,6)+'</td><td>'+fmt(L.V0,5)+'</td><td>'+fmt(L.r2,3)+'</td></tr>'; });
  document.getElementById('table').innerHTML = h + '</table>';
}
tabs(); render();
"""


# =========================================================================== #
# Main
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description="Merging velocity vs Monte Carlo dropout: fit, deviations, dashboards")
    ap.add_argument("-s", "--species", nargs="+", default=["all"], help="Species to analyze (default: all available)")
    ap.add_argument("-d", "--dashboards", nargs="+", default=["all"], choices=list(DASHBOARDS) + ["all"],
                    help="rate: f vs dropout | amp: RMSE & peaks vs dropout | fit: per-species, vs N0 | "
                         "deviation: per-species, vs dropout (default: all)")
    ap.add_argument("--mc_dir", default=find_mc_dir(), help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=os.path.abspath(os.path.join(HERE, "..", "Results")), help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=DEFAULT_EPS_MIN,
                    help="Window start in bp AND anchor E0 where V0 is defined (default: 2)")
    ap.add_argument("--eps_max", type=float, default=DEFAULT_EPS_MAX, help="Window end in bp (default: 200)")
    args = ap.parse_args()
    wanted = set(DASHBOARDS) if "all" in args.dashboards else set(args.dashboards)
    os.makedirs(args.out_dir, exist_ok=True)

    rows, data = collect(args)
    flat = without_curves(data)
    tag = file_tag(args)
    out = lambda stem, ext: os.path.join(args.out_dir, f"{stem}_{tag}.{ext}")

    csv_path = out("velocity_analysis", "csv")
    write_csv(csv_path, rows)
    written = [csv_path]

    if "rate" in wanted:
        p = out("rate_vs_dropout", "html")
        write_page(p, "Rate vs Dropout Dashboard", "Rate (f) vs Dropout Percentage", RATE_BODY, RATE_JS, flat)
        written.append(p)
    if "amp" in wanted:
        p = out("amplitudes_vs_dropout", "html")
        write_page(p, "Amplitudes vs Dropout Dashboard", "Deviation from model vs Dropout Percentage",
                   AMP_BODY, AMP_JS, flat, controls=AMP_CONTROLS)
        written.append(p)
    if "fit" in wanted:
        p = out("velocity_fit", "html")
        write_page(p, "Velocity Fit Dashboard", "Merging velocity vs fitted exponential",
                   TABBED_BODY, TABBED_JS + FIT_JS, data, controls=TABBED_CONTROLS)
        written.append(p)
    if "deviation" in wanted:
        p = out("velocity_deviation", "html")
        write_page(p, "Velocity Deviation Dashboard", "Merging velocity & deviation from model",
                   TABBED_BODY, TABBED_JS + DEV_JS, data, controls=TABBED_CONTROLS)
        written.append(p)

    print(f"{'Species':<15s} {'Drop':>5s} {'N0':>10s} {'f (1/bp)':>10s} {'f SD':>9s} {'V0':>9s} {'R2':>6s} "
          f"{'RMSE':>9s} {'RMSE/mdl':>9s} " + " ".join(f"{'dv'+str(p)+'bp':>9s}" for p in PEAKS) + f" {'V0/Pois':>8s}")
    print("-" * 140)
    for r in rows:
        print(f"{r['species']:<15s} {r['dropout_pct']:>4d}% {r['n0']:>10,} {r['f']:>10.6f} {r['f_sd_trials']:>9.6f} "
              f"{r['V0']:>9.1f} {r['r2']:>6.3f} {r['rmse']:>9.1f} {r['rel_rmse']:>9.3f} "
              + " ".join(f"{r[f'amp_{p}bp']:>9.1f}" for p in PEAKS) + f" {r['V0_over_poisson']:>8.3f}")
    print("\nSaved:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
