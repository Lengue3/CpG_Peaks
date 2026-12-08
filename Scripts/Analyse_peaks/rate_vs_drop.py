#!/usr/bin/env python3
"""
Generate an interactive HTML dashboard plotting Rate (f) vs Dropout % for each species.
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

def generate_golden_ratio_color(idx):
    """Generate distinct, high-contrast HSL color using Golden Ratio hue distribution."""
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

    ap = argparse.ArgumentParser(description="Plot Rate (f) vs Dropout % scatter dashboard colored by species")
    ap.add_argument("-s", "--species", nargs="+", default=["all"], help="Species to analyze (default: all available)")
    ap.add_argument("--mc_dir", default=default_mc, help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=default_out, help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=0.0, help="Lower boundary for fit window in bp (default: 0)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Upper boundary for fit window in bp (default: 200)")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    species_config = discover_species(args.mc_dir, args.species)

    records = []
    dashboard_payload = {}

    for sp_key, sp_meta in species_config.items():
        path = os.path.join(args.mc_dir, f"mc_dropout_cores_repeats_masked_{sp_key}.npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp_key}")
            continue

        d = np.load(path)
        eps_full = d["eps"].astype(np.float64)
        step = eps_full[1] - eps_full[0] if len(eps_full) > 1 else eps_full[0]

        region_mask = (eps_full >= args.eps_min) & (eps_full <= args.eps_max)
        eps_sub = eps_full[region_mask]

        sp_dots = []
        for pct in [int(p) for p in d["dropout_pct"]]:
            kc = f"{args.chrom}__drop{pct:02d}__counts_trials"
            kn = f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in d.files:
                continue

            n0 = int(d[kn])
            vt_full = velocity_trials(d[kc].astype(np.float64), n0, step)
            vt_sub = vt_full[:, region_mask]
            v_mean = vt_sub.mean(axis=0)

            a, f, r2 = fit_exp(eps_sub, v_mean)

            record = {
                "Species": sp_key,
                "Species_Name": sp_meta["name"],
                "chr": args.chrom,
                "dropout_pct": pct,
                "n0": n0,
                "rate": f,
                "amplitude_a": a,
                "r2_ln": r2,
                "eps_min": float(eps_sub.min()),
                "eps_max": float(eps_sub.max()),
            }
            records.append(record)

            sp_dots.append({
                "dropout_pct": pct,
                "rate": f,
                "a": a,
                "r2": r2,
                "n0": n0
            })

        dashboard_payload[sp_key] = {
            "name": sp_meta["name"],
            "color": sp_meta["color"],
            "dots": sp_dots
        }

    if not records:
        raise SystemExit("No data loaded. Check mc_dir and chromosome parameters.")

    emin_str = f"{args.eps_min:g}"
    emax_str = f"{args.eps_max:g}"
    base_tag = f"{args.chrom}_eps_{emin_str}_{emax_str}bp"

    csv_path = os.path.join(out_dir, f"rate_vs_dropout_{base_tag}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    html_data = {
        "chrom": args.chrom,
        "eps_min": args.eps_min,
        "eps_max": args.eps_max,
        "species": dashboard_payload
    }

    html_path = os.path.join(out_dir, f"rate_vs_dropout_{base_tag}.html")
    with open(html_path, "w") as fh:
        fh.write(HTML_TEMPLATE.replace("__DATA__", json.dumps(html_data)))

    print(f"Saved CSV  : {csv_path}")
    print(f"Saved HTML : {html_path}\n")

    print(f"{'Species':<15s} {'Chr':<6s} {'Dropout (%)':<12s} {'Rate (f)':>12s} {'Amplitude (a)':>14s} {'R²':>8s}")
    print("-" * 73)
    for r in records:
        print(f"{r['Species']:<15s} {r['chr']:<6s} {r['dropout_pct']:<12d} {r['rate']:>12.6f} {r['amplitude_a']:>14.1f} {r['r2_ln']:>8.3f}")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rate vs Dropout Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  :root { --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; }
  .header { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 24px; margin-bottom:16px; }
  h1 { font-size:22px; margin:0 0 6px; } .sub { font-size:14px; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  .chart-container { height:550px; width:100%; }
  table { border-collapse:collapse; width:100%; font-size:13px; margin-top:8px; } 
  th,td { padding:8px 12px; text-align:right; border-bottom:1px solid var(--border); } 
  th:first-child,td:first-child { text-align:left; }
  th { background:#f1f5f9; color:var(--muted); font-weight:600; }
  .dot-legend { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
</style>
</head>
<body>

<div class="header">
  <h1>Rate (f) vs Dropout Percentage &mdash; <span id="chrom"></span></h1>
  <div class="sub">Dot plot depicting exponential decay rate (f) on X-axis vs Dropout % on Y-axis. Window: <span id="window"></span></div>
</div>

<div class="card">
  <div id="plot" class="chart-container"></div>
</div>

<div class="card">
  <div id="table-container"></div>
</div>

<script>
const D = __DATA__;
document.getElementById('chrom').textContent = D.chrom;
document.getElementById('window').textContent = `[${D.eps_min} to ${D.eps_max} bp]`;

const traces = [];
let tableRowsHtml = '';

Object.keys(D.species).forEach(spKey => {
  const sp = D.species[spKey];
  const xRates = sp.dots.map(d => d.rate);
  const yDropouts = sp.dots.map(d => d.dropout_pct);
  const textHover = sp.dots.map(d => 
    `<b>${sp.name}</b><br>` +
    `Dropout: ${d.dropout_pct}%<br>` +
    `Rate (f): ${d.rate ? d.rate.toFixed(6) : 'N/A'}<br>` +
    `Amplitude (a): ${d.a ? d.a.toFixed(1) : 'N/A'}<br>` +
    `R²: ${d.r2 ? d.r2.toFixed(3) : 'N/A'}<br>` +
    `N0: ${d.n0.toLocaleString()}`
  );

  traces.push({
    x: xRates,
    y: yDropouts,
    mode: 'markers+lines',
    name: sp.name,
    marker: {
      size: 11,
      color: sp.color,
      symbol: 'circle',
      line: { color: '#ffffff', width: 1.5 }
    },
    line: {
      color: sp.color,
      width: 2,
      dash: 'dot'
    },
    text: textHover,
    hoverinfo: 'text'
  });

  sp.dots.forEach(d => {
    tableRowsHtml += `<tr>
      <td><span class="dot-legend" style="background:${sp.color}"></span>${sp.name}</td>
      <td>${d.dropout_pct}%</td>
      <td>${d.rate ? d.rate.toFixed(6) : 'N/A'}</td>
      <td>${d.a ? d.a.toFixed(1) : 'N/A'}</td>
      <td>${d.r2 ? d.r2.toFixed(3) : 'N/A'}</td>
      <td>${d.n0.toLocaleString()}</td>
    </tr>`;
  });
});

const layout = {
  xaxis: {
    title: { text: 'Rate f (1/bp)', font: { size: 14, color: '#0f172a' } },
    gridcolor: '#f1f5f9',
    zerolinecolor: '#cbd5e1'
  },
  yaxis: {
    title: { text: 'Dropout (%)', font: { size: 14, color: '#0f172a' } },
    gridcolor: '#f1f5f9',
    range: [-5, 75],
    dtick: 10
  },
  margin: { l: 60, r: 30, t: 30, b: 60 },
  hovermode: 'closest',
  showlegend: true,
  legend: {
    x: 1,
    xanchor: 'right',
    y: 1,
    bgcolor: 'rgba(255,255,255,0.9)',
    bordercolor: '#e2e8f0',
    borderwidth: 1
  }
};

Plotly.newPlot('plot', traces, layout, { responsive: true, displayModeBar: false });

document.getElementById('table-container').innerHTML = `
  <table>
    <thead>
      <tr>
        <th>Species</th>
        <th>Dropout (%)</th>
        <th>Rate f (1/bp)</th>
        <th>Amplitude (a)</th>
        <th>R² (ln v)</th>
        <th>Initial Sites (N0)</th>
      </tr>
    </thead>
    <tbody>
      ${tableRowsHtml}
    </tbody>
  </table>
`;
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()