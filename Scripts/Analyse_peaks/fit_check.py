#!/usr/bin/env python3
"""
fit_check.py -- is the two-exponential fit badly off at the initial spikes? (full data, 0% dropout)

Re-fits the two-exponential model of velocity_analysis_v2.py (same functions, same window, same
fitting) on the trial-mean velocity of one dropout layer and checks the fit against the
trial-to-trial noise:

    SEM(E) = std over trials of v(E) / sqrt(n_trials)
    z(E)   = (data - model) / SEM          (|z| >> 1 means the gap is larger than the noise)
    rel(E) = (data - model) / data         (how big the gap is, in %)

Outputs (in --out_dir):
    fit_check_<tag>.html   per species: fit, z-scores and relative error (spike points marked)
    fit_check_<tag>.csv    table at the requested peaks (E, data, model, SEM, rel. error, z)

Terminal: fitted parameters, the peak table and a spike vs non-spike summary.

Put this file next to velocity_analysis_v2.py (it imports from it).

Usage:
    python fit_check.py
    python fit_check.py --peaks 3,6,9,12,15 --dropout 0 --chrom pooled
"""

import os
import csv
import json
import argparse
import numpy as np

from velocity_analysis_v2 import (HERE, NPZ_PREFIX, SPECIES, find_mc_dir, velocity_trials,
                                  spike_comb, fit_single, fit_two, clean)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def residual_stats(data, model, sem):
    """Per-bin absolute residual, relative error (%) and z-score (nan where undefined)."""
    res = data - model
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(data != 0, 100.0 * res / data, np.nan)
        z = np.where(sem > 0, res / sem, np.nan)
    return res, rel, z


def summarise(mask, rel, z):
    if mask.sum() == 0:
        return dict(n=0, mean_rel=np.nan, mean_z=np.nan, rms_z=np.nan)
    zz = z[mask]
    zz = zz[np.isfinite(zz)]
    return dict(n=int(mask.sum()),
                mean_rel=float(np.nanmean(rel[mask])),
                mean_z=float(zz.mean()) if zz.size else np.nan,
                rms_z=float(np.sqrt((zz ** 2).mean())) if zz.size else np.nan)


def check_species(sp, args):
    path = os.path.join(args.mc_dir, NPZ_PREFIX + sp + ".npz")
    if not os.path.exists(path):
        print(f"[!] {path} not found, skipping {sp}")
        return None
    d = np.load(path)
    eps = d["eps"].astype(np.float64)
    step = eps[1] - eps[0] if eps.size > 1 else eps[0]
    win = (eps >= args.eps_min) & (eps <= args.eps_max)
    if win.sum() < 6:
        print(f"[!] {sp}: fewer than 6 eps bins inside the window, skipping")
        return None
    pct = int(args.dropout)
    kc, kn = f"{args.chrom}__drop{pct:02d}__counts_trials", f"{args.chrom}__drop{pct:02d}__n_sites"
    if kc not in d.files:
        print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout, skipping")
        return None

    n0 = int(d[kn])
    vt = velocity_trials(d[kc].astype(np.float64), n0, step)[:, win]      # trials x bins
    n_tr = vt.shape[0]
    data = vt.mean(axis=0)
    sem = vt.std(axis=0, ddof=1) / np.sqrt(n_tr) if n_tr > 1 else np.full(data.size, np.nan)

    e = eps[win]
    x = e - args.eps_min
    comb = spike_comb(e, args.period, step)
    p1, m1 = fit_single(x, data)
    p2, model = fit_two(x, data, comb)
    res, rel, z = residual_stats(data, model, sem)

    # table at the requested peaks
    table = []
    for P in args.peaks:
        i = int(np.argmin(np.abs(e - P)))
        if abs(e[i] - P) > 0.5 * step:
            print(f"[!] {sp}: E = {P:g} is not on the grid inside the window, skipped")
            continue
        table.append(dict(species=sp, E=float(e[i]), data=float(data[i]), model=float(model[i]),
                          sem=float(sem[i]), rel_err_pct=float(rel[i]), z=float(z[i]),
                          is_spike_point=bool(comb[i])))

    spike = comb > 0
    summary = {"spike points": summarise(spike, rel, z), "non-spike points": summarise(~spike, rel, z)}
    return dict(sp=sp, name=SPECIES[sp], n_trials=n_tr, n0=n0, p1=p1, p2=p2, table=table, summary=summary,
                plot=dict(eps=e.tolist(), data=data.tolist(), model=model.tolist(), sem=sem.tolist(),
                          z=z.tolist(), rel=rel.tolist(), spike=spike.tolist(),
                          peaks=[t["E"] for t in table]))


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def print_report(R, pct):
    p2 = R["p2"]
    print(f"\n=== {R['name']}, {pct}% dropout ({R['n_trials']} trials, n0 = {R['n0']}) ===")
    print(f"R2 single = {R['p1']['r2']:.4f} | R2 two = {p2['r2']:.4f}")
    print(f"two-exp: V0 = {p2['V0']:.4g}  f = {p2['f']:.4g}  A = {p2['A']:.4g}  g = {p2['g']:.4g}  B = {p2['B']:.4g}")
    print(f"\n{'E':>6s} {'data':>12s} {'model':>12s} {'SEM':>10s} {'rel err %':>10s} {'z':>8s}")
    for t in R["table"]:
        print(f"{t['E']:>6.0f} {t['data']:>12.1f} {t['model']:>12.1f} {t['sem']:>10.1f} "
              f"{t['rel_err_pct']:>10.2f} {t['z']:>8.2f}")
    print("\nrel err / z = (data - model)/data, (data - model)/SEM; positive = model too LOW")
    print(f"{'':<18s} {'n':>5s} {'mean rel %':>11s} {'mean z':>8s} {'RMS z':>8s}")
    for k, s in R["summary"].items():
        print(f"{k:<18s} {s['n']:>5d} {s['mean_rel']:>11.2f} {s['mean_z']:>8.2f} {s['rms_z']:>8.2f}")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Fit check: two-exponential model</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }
  h1 { font-size:20px; margin:0 0 14px; }
  .toggle { display:inline-flex; background:#f1f5f9; padding:4px; border-radius:8px; border:1px solid #e2e8f0; margin-bottom:16px; }
  .toggle button { border:none; background:transparent; padding:7px 16px; font-size:14px; font-weight:600; color:#475569; border-radius:6px; cursor:pointer; }
  .toggle button.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(0,0,0,.1); }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:10px; margin-bottom:14px; }
  .panel { width:100%; height:330px; }
  .note { font-size:13px; color:#475569; margin:0 0 14px; }
</style>
</head>
<body>
<h1>Fit check: two-exponential model (__PCT__% dropout)</h1>
<p class="note">Red markers = requested peaks, blue = other spike positions (multiples of the period), grey = the rest.
z = (data &minus; model)/SEM and relative error = (data &minus; model)/data; positive means the model is too low.</p>
<div class="toggle" id="species"></div>
<div id="out"></div>
<script>
const D = __DATA__;
let sp = Object.keys(D)[0];
function buttons(){
  const t = document.getElementById('species'); t.innerHTML = '';
  Object.keys(D).forEach(k => {
    const b = document.createElement('button'); b.textContent = D[k].name; b.className = k === sp ? 'active' : '';
    b.onclick = () => { sp = k; buttons(); render(); }; t.appendChild(b);
  });
}
const lay = (title, ytitle, extra) => Object.assign({
  title:{text:'<b>' + title + '</b>', font:{size:14}}, xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'},
  yaxis:{title:ytitle, gridcolor:'#f1f5f9', zeroline:true, zerolinecolor:'#94a3b8'},
  margin:{l:65, r:15, t:40, b:45}, hovermode:'closest', legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.85)'}
}, extra || {});
function markers(P, key){
  const cls = P.eps.map((e, i) => P.peaks.includes(e) ? 2 : (P.spike[i] ? 1 : 0));
  const sel = c => P.eps.map((e, i) => cls[i] === c ? P[key][i] : null);
  return [
    {x:P.eps, y:sel(0), mode:'markers', name:'other bins', marker:{color:'#94a3b8', size:5}},
    {x:P.eps, y:sel(1), mode:'markers', name:'spike positions', marker:{color:'#2563eb', size:7, symbol:'diamond'}},
    {x:P.eps, y:sel(2), mode:'markers', name:'requested peaks', marker:{color:'#dc2626', size:10}}
  ];
}
function render(){
  const R = D[sp], P = R.plot, out = document.getElementById('out'); out.innerHTML = '';
  ['fit', 'z', 'rel'].forEach(k => { const c = document.createElement('div'); c.className = 'card';
    c.innerHTML = '<div class="panel" id="' + k + '"></div>'; out.appendChild(c); });
  const cfg = {responsive:true, displayModeBar:false};
  const hi = P.data.map((v, i) => v + P.sem[i]), lo = P.data.map((v, i) => v - P.sem[i]);
  Plotly.newPlot('fit', [
    {x:P.eps, y:hi, mode:'lines', line:{width:0}, showlegend:false, hoverinfo:'skip'},
    {x:P.eps, y:lo, mode:'lines', line:{width:0}, fill:'tonexty', fillcolor:'rgba(30,58,138,0.18)', name:'data ± SEM', hoverinfo:'skip'},
    {x:P.eps, y:P.data, mode:'lines', name:'data', line:{color:'#1e3a8a', width:1.5}},
    {x:P.eps, y:P.model, mode:'lines', name:'two-exp model', line:{color:'#dc2626', width:2.5, dash:'dash'}}
  ], lay(R.name + ' — data vs two-exponential (R² = ' + R.p2.r2.toFixed(4) + ')', 'Merges / bp', {hovermode:'x unified'}), cfg);
  const zl = [2, -2, 3, -3].map(v => ({type:'line', xref:'paper', x0:0, x1:1, y0:v, y1:v,
    line:{color: Math.abs(v) === 3 ? '#ef4444' : '#f59e0b', width:1, dash:'dot'}}));
  Plotly.newPlot('z', markers(P, 'z'), lay('z = (data − model) / SEM', 'z', {shapes:zl}), cfg);
  Plotly.newPlot('rel', markers(P, 'rel'), lay('Relative error (data − model) / data', '% of data'), cfg);
}
buttons(); render();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Check the two-exponential fit against trial noise (human, mouse)")
    ap.add_argument("--mc_dir", default=find_mc_dir(), help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=os.path.abspath(os.path.join(HERE, "..", "Results")), help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--dropout", type=int, default=0, help="Dropout layer in percent (default: 0 = full data)")
    ap.add_argument("--eps_min", type=float, default=2.0, help="Window start and anchor E0 in bp (default: 2)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Window end in bp (default: 200)")
    ap.add_argument("--period", type=float, default=3.0, help="Spacing of the spikes in bp (default: 3)")
    ap.add_argument("--peaks", default="3,6,9,12", help="Comma-separated E values to tabulate (default: 3,6,9,12)")
    args = ap.parse_args()
    args.peaks = [float(p) for p in args.peaks.split(",") if p.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    results = {}
    for sp in SPECIES:
        R = check_species(sp, args)
        if R:
            results[sp] = R
            print_report(R, args.dropout)
    if not results:
        raise SystemExit("No data loaded. Check --mc_dir, --chrom and --dropout.")

    tag = f"{args.chrom}_drop{args.dropout:02d}_eps_{args.eps_min:g}_{args.eps_max:g}bp"
    html_path = os.path.join(args.out_dir, f"fit_check_{tag}.html")
    csv_path = os.path.join(args.out_dir, f"fit_check_{tag}.csv")
    payload = {k: {"name": R["name"], "p2": {"r2": R["p2"]["r2"]}, "plot": R["plot"]} for k, R in results.items()}
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(PAGE.replace("__DATA__", json.dumps(clean(payload))).replace("__PCT__", str(args.dropout)))
    rows = [t for R in results.values() for t in R["table"]]
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\nSaved:\n  {html_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
