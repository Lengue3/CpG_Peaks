#!/usr/bin/env python3
"""
Fit merging velocity v(eps) = a * exp(-f * eps) in every Monte Carlo dropout layer 
of every species, and build an interactive HTML dashboard that overlays the fitted model.
"""

import os
import json
import csv
import argparse
import colorsys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MASTER_PALETTE = [
    "#2563eb",  # Blue
    "#16a34a",  # Green
    "#dc2626",  # Red
    "#ca8a04",  # Amber/Yellow
    "#9333ea",  # Purple
    "#0d9488",  # Teal
    "#ea580c",  # Orange
    "#0284c7",  # Sky Blue
    "#e11d48",  # Rose
    "#059669",  # Emerald
    "#7c3aed",  # Violet
    "#b45309",  # Dark Amber
    "#c026d3",  # Fuchsia
    "#0891b2",  # Cyan
    "#65a30d",  # Lime
    "#4f46e5",  # Indigo
]

PALETTE = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]

def generate_golden_ratio_color(idx):
    hue = (idx * 0.618033988749895) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.45, 0.75)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

def find_mc_dir(script_dir):
    candidates = [
        os.path.abspath(os.path.join(script_dir, "..", "multi_species_all_chr_local")),
        os.path.abspath(os.path.join(script_dir, "..", "..", "multi_species_all_chr_local")),
        os.path.abspath(os.path.join(script_dir, "..", "..", "..", "multi_species_all_chr_local")),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]

def discover_species(mc_dir, selected_species=None):
    """Discover available species and assign colors deterministically in alphabetical order."""
    available = {}
    if os.path.exists(mc_dir):
        for fname in os.listdir(mc_dir):
            if fname.startswith("mc_dropout_cores_repeats_masked_") and fname.endswith(".npz"):
                sp_key = fname.replace("mc_dropout_cores_repeats_masked_", "").replace(".npz", "")
                available[sp_key] = fname
                
    if not selected_species or "all" in selected_species:
        target_keys = list(available.keys())
    else:
        target_keys = selected_species

    sorted_species = sorted(target_keys)

    species_meta = {}
    for idx, sp_key in enumerate(sorted_species):
        name = sp_key.replace("_", " ").title()
        color = MASTER_PALETTE[idx] if idx < len(MASTER_PALETTE) else generate_golden_ratio_color(idx)
        species_meta[sp_key] = {"name": name, "color": color}
            
    return species_meta

def velocity_trials(counts_trials, n0, step):
    prev = np.concatenate([np.full((counts_trials.shape[0], 1), n0), counts_trials[:, :-1]], axis=1)
    return (prev - counts_trials) / step

def fit_exp(eps, v):
    ok = v > 0
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan
    x, y = eps[ok], np.log(v[ok])
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res, ss_tot = ((y - pred) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return float(np.exp(intercept)), float(-slope), float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

def main():
    default_mc = find_mc_dir(SCRIPT_DIR)
    default_out = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "Results"))

    ap = argparse.ArgumentParser(description="Fit v(eps) = a*exp(-f*eps) per Monte Carlo layer and build dashboard")
    ap.add_argument("-s", "--species", nargs="+", default=["all"], help="Species to analyze (default: all available)")
    ap.add_argument("--mc_dir", default=default_mc, help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=default_out, help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to fit (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=2.0, help="Lower end of the fit window in bp (default: 2)")
    ap.add_argument("--eps_max", type=float, default=None, help="Upper end of the fit window in bp (default: max)")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    species_dict = discover_species(args.mc_dir, args.species)

    rows, payload, eps_ref = [], {}, None
    for sp, sp_meta in species_dict.items():
        sp_name = sp_meta["name"]
        path = os.path.join(args.mc_dir, f"mc_dropout_cores_repeats_masked_{sp}.npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue

        d = np.load(path)
        eps = d["eps"].astype(np.float64)
        step = eps[1] - eps[0] if len(eps) > 1 else eps[0]
        eps_ref = eps if eps_ref is None else eps_ref
        hi = args.eps_max if args.eps_max is not None else np.inf
        win = (eps >= args.eps_min) & (eps <= hi)
        layers = []
        for pct in [int(p) for p in d["dropout_pct"]]:
            kc, kn = f"{args.chrom}__drop{pct:02d}__counts_trials", f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in d.files:
                print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout")
                continue
            n0 = int(d[kn])
            vt = velocity_trials(d[kc].astype(np.float64), n0, step)
            v_mean, v_sd = vt.mean(axis=0), vt.std(axis=0)
            a, f, r2 = fit_exp(eps[win], v_mean[win])
            trial_fits = np.array([fit_exp(eps[win], vt[t, win]) for t in range(vt.shape[0])])
            i2 = int(np.argmin(np.abs(eps - 2)))
            rows.append({
                "species": sp, "chrom": args.chrom, "dropout_pct": pct, "n0": n0, "n_trials": vt.shape[0],
                "a": a, "f": f, "r2_ln": r2,
                "a_sd_trials": np.nanstd(trial_fits[:, 0]), "f_sd_trials": np.nanstd(trial_fits[:, 1]),
                "v_at_2bp": v_mean[i2], "n0_times_f": n0 * f, "a_over_n0_times_f": a / (n0 * f) if f > 0 else np.nan,
                "eps_min": args.eps_min, "eps_max": float(eps[win].max()),
            })
            layers.append({
                "pct": pct, "n0": n0, "a": a, "f": f, "r2": r2,
                "v_mean": v_mean.tolist(), "v_sd": v_sd.tolist(),
                "model": (a * np.exp(-f * eps)).tolist() if np.isfinite(a) else None,
            })
        payload[sp] = {"name": sp_name, "color": sp_meta["color"], "layers": layers}

    if not rows:
        raise SystemExit("No data found: nothing to fit")

    csv_path = os.path.join(out_dir, f"velocity_fit_{args.chrom}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    data = {"chrom": args.chrom, "eps": eps_ref.tolist(), "eps_min": args.eps_min,
            "eps_max": float(rows[0]["eps_max"]), "palette": PALETTE, "species": payload}
    html_path = os.path.join(out_dir, f"velocity_fit_{args.chrom}_dashboard.html")
    with open(html_path, "w") as fh:
        fh.write(HTML_TEMPLATE.replace("__DATA__", json.dumps(data)))

    for r in rows:
        print(f"{r['species']:15s} drop {r['dropout_pct']:2d}%  N0={r['n0']:>9,}  f={r['f']:.5f} (sd {r['f_sd_trials']:.5f})  "
              f"a={r['a']:.1f}  v(2bp)={r['v_at_2bp']:.1f}  N0*f={r['n0_times_f']:.1f}  R2(ln v)={r['r2_ln']:.3f}")
    print(f"\nSaved CSV  : {csv_path}\nSaved HTML : {html_path}")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Velocity Fit Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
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
  .panel { height:300px; width:100%; }
  .summary { display:grid; grid-template-columns:1fr 1fr 1fr; gap:14px; }
  .summary .panel { height:300px; }
  table { border-collapse:collapse; width:100%; font-size:13px; } th,td { padding:6px 10px; text-align:right; border-bottom:1px solid var(--border); } th:first-child,td:first-child { text-align:left; }
  .legend { display:flex; gap:18px; font-size:13px; color:var(--muted); margin-top:10px; flex-wrap:wrap; }
  .sw { display:inline-block; width:22px; height:0; border-top:3px solid; vertical-align:middle; margin-right:6px; }
  @media (max-width:1100px){ .grid,.summary{grid-template-columns:1fr;} }
</style>
</head>
<body>
<div class="header">
  <h1>Merging velocity vs fitted exponential &mdash; <span id="chrom"></span></h1>
  <div class="sub">Model: v(&epsilon;) = a &middot; e<sup>&minus;f&middot;&epsilon;</sup>, fitted to the Monte Carlo mean velocity over the fit window.</div>
  <div class="controls">
    <div class="toggle" id="yscale"><button class="active" data-v="linear">Linear y</button><button data-v="log">Log y</button></div>
    <div class="legend">
      <span><span class="sw" style="border-color:#2563eb"></span>Real data (mean of trials, &plusmn;1 SD band)</span>
      <span><span class="sw" style="border-color:#dc2626;border-top-style:dashed"></span>Fitted model</span>
      <span><span class="sw" style="border-color:#94a3b8;border-top-width:10px;opacity:.4"></span>Fit window</span>
    </div>
  </div>
</div>
<div class="tabs" id="tabs"></div>
<div class="grid" id="grid"></div>
<div class="card"><div class="summary">
  <div id="s-f" class="panel"></div><div id="s-a" class="panel"></div><div id="s-r2" class="panel"></div>
</div></div>
<div class="card"><div id="table"></div></div>
<script>
const D = __DATA__;
let sp = Object.keys(D.species)[0], yscale = 'linear';
const fmt = (x,d=4) => (x===null||!isFinite(x)) ? 'n/a' : Number(x).toPrecision(d);
document.getElementById('chrom').textContent = D.chrom;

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

function render(){
  const S = D.species[sp], grid = document.getElementById('grid'); grid.innerHTML = '';
  S.layers.forEach((L, i) => {
    const col = D.palette[i % D.palette.length], div = document.createElement('div');
    div.className = 'card'; div.innerHTML = '<div class="panel" id="p'+i+'"></div>'; grid.appendChild(div);
    const lg = yscale==='log', pos = x => (lg && !(x>0)) ? null : x;
    const up = L.v_mean.map((m,j)=>pos(m+L.v_sd[j])), lo = L.v_mean.map((m,j)=>lg ? pos(m-L.v_sd[j]) : Math.max(m-L.v_sd[j],0));
    const vm = L.v_mean.map(pos), md = L.model ? L.model.map(pos) : null;
    const pv = L.v_mean.filter((v,j)=>v>0 && D.eps[j]>=D.eps_min), yr = lg && pv.length ? [Math.log10(Math.min(...pv))-0.15, Math.log10(Math.max(...pv))+0.15] : undefined;
    const tr = [];
    if (Math.max(...L.v_sd) > 0) {
      tr.push({x:D.eps, y:up, mode:'lines', line:{width:0}, hoverinfo:'skip', showlegend:false});
      tr.push({x:D.eps, y:lo, mode:'lines', line:{width:0}, fill:'tonexty', fillcolor:'rgba(37,99,235,0.18)', hoverinfo:'skip', showlegend:false});
    }
    tr.push(
      {x:D.eps, y:vm, mode:'lines', name:'data', line:{color:col, width:2}, hovertemplate:'eps %{x} bp<br>v %{y:,.1f}<extra>data</extra>'}
    );
    if (L.model) tr.push({x:D.eps, y:md, mode:'lines', name:'model', line:{color:'#dc2626', width:2, dash:'dash'}, hovertemplate:'eps %{x} bp<br>model %{y:,.1f}<extra>fit</extra>'});
    Plotly.newPlot('p'+i, tr, {
      title:{text:'<b>'+L.pct+'% loss</b> \u2014 N0 = '+L.n0.toLocaleString()+'  |  f = '+fmt(L.f)+'   a = '+fmt(L.a,5)+'   R\u00b2(ln v) = '+fmt(L.r2,3), font:{size:12}},
      xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'}, yaxis:{title:'Merging velocity (merges / bp)', type:yscale, range:yr, gridcolor:'#f1f5f9'},
      shapes:[{type:'rect', xref:'x', yref:'paper', x0:D.eps_min, x1:D.eps_max, y0:0, y1:1, fillcolor:'rgba(148,163,184,0.15)', line:{width:0}, layer:'below'}],
      margin:{l:60,r:15,t:40,b:45}, showlegend:false, hovermode:'x unified'
    }, {responsive:true, displayModeBar:false});
  });
  const pct = S.layers.map(L=>L.pct), n0 = S.layers.map(L=>L.n0);
  const line = (y, name) => ({x:n0, y:y, mode:'lines+markers', text:pct.map(p=>p+'% loss'), marker:{size:8, color:D.palette}, line:{color:'#475569', width:1}, hovertemplate:'%{text}<br>N0 %{x:,}<br>'+name+' %{y:.5g}<extra></extra>'});
  const lay = (t, yt) => ({title:{text:'<b>'+t+'</b>', font:{size:13}}, xaxis:{title:'N0 (CpGs at start)', type:'log', gridcolor:'#f1f5f9'}, yaxis:{title:yt, type:'log', gridcolor:'#f1f5f9'}, margin:{l:60,r:15,t:40,b:45}, showlegend:false});
  Plotly.newPlot('s-f', [line(S.layers.map(L=>L.f),'f')], lay('Fitted rate f vs N0','f (1/bp)'), {responsive:true, displayModeBar:false});
  Plotly.newPlot('s-a', [line(S.layers.map(L=>L.a),'a')], lay('Fitted amplitude a vs N0','a (merges / bp)'), {responsive:true, displayModeBar:false});
  const r2 = line(S.layers.map(L=>L.r2),'R2');
  Plotly.newPlot('s-r2', [r2], Object.assign(lay('Fit quality vs N0','R² of ln v'), {yaxis:{title:'R² of ln v', gridcolor:'#f1f5f9'}}), {responsive:true, displayModeBar:false});
  let h = '<table><tr><th>Dropout</th><th>N0</th><th>f (1/bp)</th><th>a</th><th>N0 &times; f</th><th>a / (N0 &times; f)</th><th>R&sup2; (ln v)</th></tr>';
  S.layers.forEach(L => { h += '<tr><td>'+L.pct+'%</td><td>'+L.n0.toLocaleString()+'</td><td>'+fmt(L.f,4)+'</td><td>'+fmt(L.a,5)+'</td><td>'+fmt(L.n0*L.f,5)+'</td><td>'+fmt(L.a/(L.n0*L.f),4)+'</td><td>'+fmt(L.r2,3)+'</td></tr>'; });
  document.getElementById('table').innerHTML = h + '</table>';
}
tabs(); render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()