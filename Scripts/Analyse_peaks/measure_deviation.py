#!/usr/bin/env python3
"""
Fit merging velocity v(eps) = a * exp(-f * eps) per Monte Carlo dropout layer,
quantify peak amplitude deviations (at 3, 6, 9, 12 bp and mean absolute deviation),
and export detailed/summary CSV tables along with an interactive HTML dashboard.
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

def get_peak_deviation(eps_sub, v_mean, v_model, target_eps):
    if len(eps_sub) == 0:
        return np.nan
    idx = np.argmin(np.abs(eps_sub - target_eps))
    if np.abs(eps_sub[idx] - target_eps) > 0.5:
        return np.nan
    return float(v_mean[idx] - v_model[idx])

def main():
    default_mc = find_mc_dir(SCRIPT_DIR)
    default_out = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "Results"))

    ap = argparse.ArgumentParser(description="Fit exponential velocity model and extract peak amplitudes")
    ap.add_argument("-s", "--species", nargs="+", default=["all"], help="Species to analyze (default: all available)")
    ap.add_argument("--mc_dir", default=default_mc, help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=default_out, help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=0.0, help="Lower boundary for fit window in bp (default: 0)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Upper boundary for fit window in bp (default: 200)")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    species_dict = discover_species(args.mc_dir, args.species)

    detailed_rows, summary_rows, payload, eps_ref = [], [], {}, None

    for sp, sp_meta in species_dict.items():
        sp_name = sp_meta["name"]
        path = os.path.join(args.mc_dir, f"mc_dropout_cores_repeats_masked_{sp}.npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue

        d = np.load(path)
        eps_full = d["eps"].astype(np.float64)
        step = eps_full[1] - eps_full[0] if len(eps_full) > 1 else eps_full[0]

        region_mask = (eps_full >= args.eps_min) & (eps_full <= args.eps_max)
        eps_sub = eps_full[region_mask]
        eps_ref = eps_sub if eps_ref is None else eps_ref

        layers = []
        for pct in [int(p) for p in d["dropout_pct"]]:
            kc = f"{args.chrom}__drop{pct:02d}__counts_trials"
            kn = f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in d.files:
                print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout")
                continue

            n0 = int(d[kn])
            vt_full = velocity_trials(d[kc].astype(np.float64), n0, step)
            vt_sub = vt_full[:, region_mask]
            v_mean = vt_sub.mean(axis=0)
            v_sd = vt_sub.std(axis=0)

            a, f, r2 = fit_exp(eps_sub, v_mean)
            trial_fits = np.array([fit_exp(eps_sub, vt_sub[t, :]) for t in range(vt_sub.shape[0])])

            v_model = a * np.exp(-f * eps_sub) if np.isfinite(a) else np.zeros_like(v_mean)

            deviations = v_mean - v_model
            mean_abs_dev = float(np.mean(np.abs(deviations)))

            amp_3bp = get_peak_deviation(eps_sub, v_mean, v_model, 3.0)
            amp_6bp = get_peak_deviation(eps_sub, v_mean, v_model, 6.0)
            amp_9bp = get_peak_deviation(eps_sub, v_mean, v_model, 9.0)
            amp_12bp = get_peak_deviation(eps_sub, v_mean, v_model, 12.0)

            detailed_rows.append({
                "species": sp, "chrom": args.chrom, "dropout_pct": pct, "n0": n0, "n_trials": vt_sub.shape[0],
                "a": a, "f": f, "r2_ln": r2,
                "a_sd_trials": np.nanstd(trial_fits[:, 0]), "f_sd_trials": np.nanstd(trial_fits[:, 1]),
                "mean_abs_dev": mean_abs_dev,
                "amp_peak_3bp": amp_3bp, "amp_peak_6bp": amp_6bp, "amp_peak_9bp": amp_9bp, "amp_peak_12bp": amp_12bp,
                "eps_min": float(eps_sub.min()), "eps_max": float(eps_sub.max()),
            })

            summary_rows.append({
                "Species": sp,
                "chr": args.chrom,
                "dropout_pct": pct,
                "mean_amplitude": mean_abs_dev,
                "amp_peak_3bp": amp_3bp,
                "amp_peak_6bp": amp_6bp,
                "amp_peak_9bp": amp_9bp,
                "rate": f,
            })

            layers.append({
                "pct": pct, "n0": n0, "a": a, "f": f, "r2": r2,
                "v_mean": v_mean.tolist(), "v_sd": v_sd.tolist(),
                "model": v_model.tolist() if np.isfinite(a) else None,
                "mean_abs_dev": mean_abs_dev,
                "amp_3bp": amp_3bp, "amp_6bp": amp_6bp, "amp_9bp": amp_9bp, "amp_12bp": amp_12bp,
            })

        payload[sp] = {"name": sp_name, "color": sp_meta["color"], "layers": layers}

    if not detailed_rows:
        raise SystemExit("No data found: nothing to fit")

    emin_str = f"{args.eps_min:g}"
    emax_str = f"{args.eps_max:g}"
    base_tag = f"{args.chrom}_eps_{emin_str}_{emax_str}bp"

    detailed_csv_path = os.path.join(out_dir, f"velocity_fit_{base_tag}.csv")
    with open(detailed_csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(detailed_rows[0].keys()))
        w.writeheader()
        w.writerows(detailed_rows)

    summary_csv_path = os.path.join(out_dir, f"velocity_peaks_summary_{base_tag}.csv")
    with open(summary_csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    data = {
        "chrom": args.chrom,
        "eps": eps_ref.tolist(),
        "eps_min": float(eps_ref.min()),
        "eps_max": float(eps_ref.max()),
        "palette": PALETTE,
        "species": payload,
    }

    html_path = os.path.join(out_dir, f"velocity_fit_{base_tag}.html")
    with open(html_path, "w") as fh:
        fh.write(HTML_TEMPLATE.replace("__DATA__", json.dumps(data)))

    print(f"\nSaved Detailed CSV : {detailed_csv_path}")
    print(f"Saved Summary CSV  : {summary_csv_path}")
    print(f"Saved Dashboard HTML: {html_path}\n")

    print(f"{'Species':<15s} {'Chr':<6s} {'Drop':<6s} {'Mean Amp':>10s} {'Peak 3bp':>10s} {'Peak 6bp':>10s} {'Peak 9bp':>10s} {'Rate (f)':>10s}")
    print("-" * 81)
    for r in summary_rows:
        print(f"{r['Species']:<15s} {r['chr']:<6s} {r['dropout_pct']:<6d} {r['mean_amplitude']:>10.1f} {r['amp_peak_3bp']:>10.1f} {r['amp_peak_6bp']:>10.1f} {r['amp_peak_9bp']:>10.1f} {r['rate']:>10.6f}")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Velocity Fit & Peak Amplitude Dashboard</title>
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
  <h1>Merging Velocity &amp; Peak Amplitude Dashboard &mdash; <span id="chrom"></span></h1>
  <div class="sub">Model: v(&epsilon;) = a &middot; e<sup>&minus;f&middot;&epsilon;</sup> fitted over window <span id="window-range"></span>. Peak deviations measured at &epsilon; = 3, 6, 9, 12 bp.</div>
  <div class="controls">
    <div class="toggle" id="yscale"><button class="active" data-v="linear">Linear y</button><button data-v="log">Log y</button></div>
    <div class="legend">
      <span><span class="sw" style="border-color:#2563eb"></span>Real data (mean of trials, &plusmn;1 SD band)</span>
      <span><span class="sw" style="border-color:#dc2626;border-top-style:dashed"></span>Fitted baseline model</span>
      <span><span class="sw" style="border-color:#94a3b8;border-top-width:10px;opacity:.4"></span>Fit window</span>
    </div>
  </div>
</div>
<div class="tabs" id="tabs"></div>
<div class="grid" id="grid"></div>
<div class="card"><div class="summary">
  <div id="s-f" class="panel"></div><div id="s-peaks" class="panel"></div><div id="s-r2" class="panel"></div>
</div></div>
<div class="card"><div id="table"></div></div>
<script>
const D = __DATA__;
let sp = Object.keys(D.species)[0], yscale = 'linear';
const fmt = (x,d=4) => (x===null||!isFinite(x)) ? 'n/a' : Number(x).toPrecision(d);
document.getElementById('chrom').textContent = D.chrom;
document.getElementById('window-range').textContent = `(${D.eps_min} to ${D.eps_max} bp)`;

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
    const pv = L.v_mean.filter((v,j)=>v>0), yr = lg && pv.length ? [Math.log10(Math.min(...pv))-0.15, Math.log10(Math.max(...pv))+0.15] : undefined;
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
      title:{text:'<b>'+L.pct+'% loss</b> \u2014 N0 = '+L.n0.toLocaleString()+'  |  Mean|Dev| = '+fmt(L.mean_abs_dev,4)+'  |  R\u00b2 = '+fmt(L.r2,3), font:{size:12}},
      xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'}, yaxis:{title:'Merging velocity (merges / bp)', type:yscale, range:yr, gridcolor:'#f1f5f9'},
      shapes:[{type:'rect', xref:'x', yref:'paper', x0:D.eps_min, x1:D.eps_max, y0:0, y1:1, fillcolor:'rgba(148,163,184,0.15)', line:{width:0}, layer:'below'}],
      margin:{l:60,r:15,t:40,b:45}, showlegend:false, hovermode:'x unified'
    }, {responsive:true, displayModeBar:false});
  });
  const pct = S.layers.map(L=>L.pct), n0 = S.layers.map(L=>L.n0);
  const line = (y, name, color='#475569') => ({x:pct, y:y, mode:'lines+markers', text:pct.map(p=>p+'% loss'), marker:{size:8, color:D.palette}, line:{color:color, width:2}, hovertemplate:'Dropout %{x}%<br>'+name+' %{y:.5g}<extra></extra>'});
  const lay = (t, yt) => ({title:{text:'<b>'+t+'</b>', font:{size:13}}, xaxis:{title:'Dropout (%)', gridcolor:'#f1f5f9'}, yaxis:{title:yt, gridcolor:'#f1f5f9'}, margin:{l:60,r:15,t:40,b:45}, showlegend:true});

  Plotly.newPlot('s-f', [line(S.layers.map(L=>L.f),'f','#2563eb')], lay('Fitted rate f vs Dropout','f (1/bp)'), {responsive:true, displayModeBar:false});
  
  const peakTraces = [
    {x:pct, y:S.layers.map(L=>L.amp_3bp), mode:'lines+markers', name:'Peak 3bp', line:{color:'#2563eb'}},
    {x:pct, y:S.layers.map(L=>L.amp_6bp), mode:'lines+markers', name:'Peak 6bp', line:{color:'#16a34a'}},
    {x:pct, y:S.layers.map(L=>L.amp_9bp), mode:'lines+markers', name:'Peak 9bp', line:{color:'#ca8a04'}},
    {x:pct, y:S.layers.map(L=>L.amp_12bp), mode:'lines+markers', name:'Peak 12bp', line:{color:'#dc2626'}}
  ];
  Plotly.newPlot('s-peaks', peakTraces, lay('Peak Amplitudes (&Delta;v) vs Dropout','&Delta;v (merges / bp)'), {responsive:true, displayModeBar:false});
  
  const r2 = line(S.layers.map(L=>L.r2),'R2','#0d9488');
  Plotly.newPlot('s-r2', [r2], Object.assign(lay('Fit quality R² vs Dropout','R² of ln v'), {yaxis:{title:'R² of ln v', gridcolor:'#f1f5f9'}}), {responsive:true, displayModeBar:false});

  let h = '<table><tr><th>Species</th><th>chr</th><th>Dropout</th><th>Mean Amplitude</th><th>Peak 3bp</th><th>Peak 6bp</th><th>Peak 9bp</th><th>Rate (f)</th></tr>';
  S.layers.forEach(L => { 
    h += '<tr><td>'+sp+'</td><td>'+D.chrom+'</td><td>'+L.pct+'%</td><td>'+fmt(L.mean_abs_dev,4)+'</td><td>'+fmt(L.amp_3bp,4)+'</td><td>'+fmt(L.amp_6bp,4)+'</td><td>'+fmt(L.amp_9bp,4)+'</td><td>'+fmt(L.f,6)+'</td></tr>'; 
  });
  document.getElementById('table').innerHTML = h + '</table>';
}
tabs(); render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()