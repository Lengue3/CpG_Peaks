#!/usr/bin/env python3
"""
Fit the merging velocity of a chromosome with v(eps) = a * exp(-f * eps)
restricted to the specified epsilon region in every Monte Carlo dropout layer
of every species, and build an HTML dashboard for visual inspection.

Input : mc_dropout_cores_repeats_masked_<species>.npz
Output: <out_dir>/velocity_fit_<chrom>_eps_<eps_min>_<eps_max>bp.csv
        <out_dir>/velocity_fit_<chrom>_eps_<eps_min>_<eps_max>bp.html
"""
import os
import json
import csv
import argparse
import numpy as np

# Default locations, relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_MC_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, "..", "multi_species_all_chr_local"))
DEFAULT_OUT_DIR = os.path.join(ANALYSIS_DIR, "Results")

SPECIES = {"human": "Human (GRCh38)", "mouse": "Mouse (mm39)", "macaque": "Macaque (rheMac10)"}
PALETTE = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]


def velocity_trials(counts_trials, n0, step):
    prev = np.concatenate([np.full((counts_trials.shape[0], 1), n0), counts_trials[:, :-1]], axis=1)
    return (prev - counts_trials) / step


def fit_exp(eps, v):
    """Fit v = a * exp(-f * eps) by linear least squares on ln v. Returns (a, f, r2_ln)."""
    ok = v > 0
    if ok.sum() < 3:
        return np.nan, np.nan, np.nan
    x, y = eps[ok], np.log(v[ok])
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res, ss_tot = ((y - pred) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return float(np.exp(intercept)), float(-slope), float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description="Fit exponential velocity model on a custom epsilon region")
    ap.add_argument("--mc_dir", default=DEFAULT_MC_DIR, help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--chrom", default="chr1", help="Chromosome to analyze (default: chr1)")
    ap.add_argument("--eps_min", type=float, default=0.0, help="Lower boundary for fit window in bp (default: 0)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Upper boundary for fit window in bp (default: 200)")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    rows, payload, eps_ref = [], {}, None

    for sp, sp_name in SPECIES.items():
        path = os.path.join(args.mc_dir, f"mc_dropout_cores_repeats_masked_{sp}.npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue

        d = np.load(path)
        eps_full = d["eps"].astype(np.float64)
        step = eps_full[1] - eps_full[0] if len(eps_full) > 1 else eps_full[0]

        # Region mask: restrict exploratory region strictly to [eps_min, eps_max]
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

            # Calculate velocity across full array to preserve accurate N(0) baseline
            vt_full = velocity_trials(d[kc].astype(np.float64), n0, step)

            # Grab only the requested region
            vt_sub = vt_full[:, region_mask]
            v_mean = vt_sub.mean(axis=0)
            v_sd = vt_sub.std(axis=0)

            # Fit exponential model on sliced region
            a, f, r2 = fit_exp(eps_sub, v_mean)
            trial_fits = np.array([fit_exp(eps_sub, vt_sub[t, :]) for t in range(vt_sub.shape[0])])

            # Nearest index to 2 bp within the sliced region
            i2_idx = np.argmin(np.abs(eps_sub - 2.0)) if len(eps_sub) > 0 else 0
            v_2bp = v_mean[i2_idx] if len(v_mean) > 0 else np.nan

            rows.append({
                "species": sp, "chrom": args.chrom, "dropout_pct": pct, "n0": n0, "n_trials": vt_sub.shape[0],
                "a": a, "f": f, "r2_ln": r2,
                "a_sd_trials": np.nanstd(trial_fits[:, 0]), "f_sd_trials": np.nanstd(trial_fits[:, 1]),
                "v_at_2bp": v_2bp, "n0_times_f": n0 * f, "a_over_n0_times_f": a / (n0 * f) if f > 0 else np.nan,
                "eps_min": float(eps_sub.min()), "eps_max": float(eps_sub.max()),
            })

            layers.append({
                "pct": pct, "n0": n0, "a": a, "f": f, "r2": r2,
                "v_mean": v_mean.tolist(), "v_sd": v_sd.tolist(),
                "model": (a * np.exp(-f * eps_sub)).tolist() if np.isfinite(a) else None,
            })

        payload[sp] = {"name": sp_name, "layers": layers}

    if not rows:
        raise SystemExit("No data found: nothing to fit")

    # Dynamic filename construction based on selected min/max epsilon parameters
    emin_str = f"{args.eps_min:g}"
    emax_str = f"{args.eps_max:g}"
    base_filename = f"velocity_fit_{args.chrom}_eps_{emin_str}_{emax_str}bp"

    csv_path = os.path.join(out_dir, f"{base_filename}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    data = {
        "chrom": args.chrom, 
        "eps": eps_ref.tolist(), 
        "eps_min": float(eps_ref.min()),
        "eps_max": float(eps_ref.max()), 
        "palette": PALETTE, 
        "species": payload
    }

    html_path = os.path.join(out_dir, f"{base_filename}.html")
    with open(html_path, "w") as fh:
        fh.write(HTML_TEMPLATE.replace("__DATA__", json.dumps(data)))

    for r in rows:
        print(f"{r['species']:8s} drop {r['dropout_pct']:2d}%  N0={r['n0']:>9,}  f={r['f']:.5f} (sd {r['f_sd_trials']:.5f})  "
              f"a={r['a']:.1f}  v(2bp)={r['v_at_2bp']:.1f}  N0*f={r['n0_times_f']:.1f}  R2(ln v)={r['r2_ln']:.3f}")

    print(f"\nSaved {csv_path}\nSaved {html_path}")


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
  .tabs { display:flex; gap:8px; border-bottom:2px solid var(--border); margin-bottom:16px; }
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
  <div class="sub">Model: v(&epsilon;) = a &middot; e<sup>&minus;f&middot;&epsilon;</sup>, fitted over window <span id="window-range"></span>.</div>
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
