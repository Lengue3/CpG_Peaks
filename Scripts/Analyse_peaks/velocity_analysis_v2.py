#!/usr/bin/env python3
"""
velocity_analysis_v2.py -- exploratory: single vs two-exponential fit of the merging velocity,
human and mouse only.

Models (fitted per species and dropout layer on the trial-mean velocity, least squares on the
linear scale over E0 <= E <= --eps_max, with x = E - E0 and E0 = --eps_min):

    single:  v(E) = V0 * exp(-f x)
    two:     v(E) = V0 * exp(-f x)  +  exp(-g x) * (A + B * comb_P(E))

  The second term is the fast exponential with periodic spikes: comb_P(E) = 1 at E = P, 2P, 3P, ...
  (--period, default 3 bp), 0 elsewhere. Smooth part (A) and spikes (B) both shrink as exp(-g x),
  so the oscillation fades out and only the slow exponential is left (g > f is enforced).

Outputs (in --out_dir):
    velocity_v2_<tag>.html   one tab per species; per dropout layer: data, both models, R2
    velocity_v2_<tag>.csv    fitted parameters and R2, one row per species x dropout layer

Usage:
    python velocity_analysis_v2.py
    python velocity_analysis_v2.py --eps_min 2 --eps_max 200 --period 3 --chrom pooled
"""

import os
import csv
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_PREFIX = "mc_dropout_cores_repeats_masked_"
SPECIES = {"human": "Human", "mouse": "Mouse"}
LAYER_COLORS = ["#1e293b", "#2563eb", "#0d9488", "#ca8a04", "#ea580c", "#dc2626", "#9333ea", "#16a34a"]


def find_mc_dir(script_dir=HERE):
    candidates = [os.path.abspath(os.path.join(script_dir, *([".."] * k), "multi_species_all_chr_local"))
                  for k in (1, 2, 3)]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


# --------------------------------------------------------------------------- #
# Velocity and fits
# --------------------------------------------------------------------------- #
def velocity_trials(counts_trials, n0, step):
    """v(E) = (N(E - step) - N(E)) / step for every trial; the first bin starts from n0 clusters."""
    prev = np.concatenate([np.full((counts_trials.shape[0], 1), n0), counts_trials[:, :-1]], axis=1)
    return (prev - counts_trials) / step


def spike_comb(eps, period, step):
    """1 at E = period, 2*period, ... (nearest grid point within half a step), 0 elsewhere."""
    k = np.round(eps / period)
    tol = 0.5 * min(step, period) * (1 - 1e-9)
    return ((k >= 1) & (np.abs(eps - k * period) <= tol)).astype(float)


def r_squared(y, model):
    sst = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - model) ** 2).sum()) / sst if sst > 0 else np.nan


def fit_single(x, y):
    """v = V0 e^{-f x}. For fixed f the best V0 is closed-form, so only f is grid-searched."""
    def profile(fs):
        G = np.exp(-np.outer(fs, x))
        gg, gy = (G * G).sum(1), G @ y
        return float(y @ y) - gy ** 2 / gg, gy / gg

    coarse = np.logspace(-4, -0.3, 400)
    sse, _ = profile(coarse)
    i = int(np.argmin(sse))
    fine = np.linspace(coarse[max(i - 1, 0)], coarse[min(i + 1, coarse.size - 1)], 400)
    sse, v0s = profile(fine)
    j = int(np.argmin(sse))
    f, V0 = float(fine[j]), float(v0s[j])
    model = V0 * np.exp(-f * x)
    return dict(V0=V0, f=f, r2=r_squared(y, model)), model


def _two_profile(fs, gs, x, y, c):
    """For every (f, g): SSE and closed-form best (V0, A, B). Pairs with g <= f get SSE = inf."""
    Ef, Eg = np.exp(-np.outer(fs, x)), np.exp(-np.outer(gs, x))
    Ec = Eg * c
    M = np.empty((fs.size, gs.size, 3, 3))
    M[..., 0, 0] = (Ef * Ef).sum(1)[:, None]
    M[..., 0, 1] = M[..., 1, 0] = Ef @ Eg.T
    M[..., 0, 2] = M[..., 2, 0] = Ef @ Ec.T
    M[..., 1, 1] = (Eg * Eg).sum(1)[None, :]
    M[..., 1, 2] = M[..., 2, 1] = (Eg * Ec).sum(1)[None, :]
    M[..., 2, 2] = (Ec * Ec).sum(1)[None, :]
    r = np.empty((fs.size, gs.size, 3))
    r[..., 0], r[..., 1], r[..., 2] = (Ef @ y)[:, None], (Eg @ y)[None, :], (Ec @ y)[None, :]
    ridge = (1e-12 * np.trace(M, axis1=-2, axis2=-1)[..., None, None] + 1e-300) * np.eye(3)
    beta = np.linalg.solve(M + ridge, r[..., None])[..., 0]
    sse = float(y @ y) - (beta * r).sum(-1)
    sse[gs[None, :] <= fs[:, None]] = np.inf
    return sse, beta


def fit_two(x, y, c):
    """v = V0 e^{-f x} + e^{-g x} (A + B c). Only f and g are grid-searched (coarse, then fine)."""
    fs, gs = np.logspace(-4, -0.3, 120), np.logspace(-2.5, 0.7, 120)
    for _ in range(2):
        sse, beta = _two_profile(fs, gs, x, y, c)
        i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
        best = (float(fs[i]), float(gs[j]), beta[i, j])
        fs = np.geomspace(fs[max(i - 1, 0)], fs[min(i + 1, fs.size - 1)], 40)
        gs = np.geomspace(gs[max(j - 1, 0)], gs[min(j + 1, gs.size - 1)], 40)
    f, g, (V0, A, B) = best[0], best[1], (float(b) for b in best[2])
    model = V0 * np.exp(-f * x) + np.exp(-g * x) * (A + B * c)
    return dict(V0=V0, f=f, A=A, g=g, B=B, r2=r_squared(y, model)), model


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyse(args):
    rows, species = [], {}
    for sp, name in SPECIES.items():
        path = os.path.join(args.mc_dir, NPZ_PREFIX + sp + ".npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue
        d = np.load(path)
        eps = d["eps"].astype(np.float64)
        step = eps[1] - eps[0] if eps.size > 1 else eps[0]
        win = (eps >= args.eps_min) & (eps <= args.eps_max)
        if win.sum() < 6:
            print(f"[!] {sp}: fewer than 6 eps bins inside the window, skipping")
            continue
        x = eps[win] - args.eps_min
        comb = spike_comb(eps[win], args.period, step)
        layers = []
        for pct in sorted(int(p) for p in d["dropout_pct"]):
            kc, kn = f"{args.chrom}__drop{pct:02d}__counts_trials", f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in d.files:
                print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout")
                continue
            n0 = int(d[kn])
            v = velocity_trials(d[kc].astype(np.float64), n0, step).mean(axis=0)[win]
            p1, m1 = fit_single(x, v)
            p2, m2 = fit_two(x, v, comb)
            rows.append({"species": sp, "dropout_pct": pct, "n0": n0,
                         "single_V0": p1["V0"], "single_f": p1["f"], "single_r2": p1["r2"],
                         "two_V0": p2["V0"], "two_f": p2["f"], "two_A": p2["A"], "two_g": p2["g"],
                         "two_B": p2["B"], "two_r2": p2["r2"]})
            layers.append({"pct": pct, "data": v.tolist(), "single": m1.tolist(), "two": m2.tolist(),
                           "r2_single": p1["r2"], "r2_two": p2["r2"]})
        if layers:
            species[sp] = {"name": name, "eps": eps[win].tolist(), "layers": layers}
    if not rows:
        raise SystemExit("No data loaded. Check --mc_dir and --chrom.")
    return rows, species


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Merging velocity: single vs two exponentials</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }
  h1 { font-size:20px; margin:0 0 14px; }
  .bar { display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }
  .toggle { display:inline-flex; background:#f1f5f9; padding:4px; border-radius:8px; border:1px solid #e2e8f0; }
  .toggle button { border:none; background:transparent; padding:7px 16px; font-size:14px; font-weight:600; color:#475569; border-radius:6px; cursor:pointer; }
  .toggle button.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(0,0,0,.1); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:10px; }
  .panel { height:340px; width:100%; }
  @media (max-width:1000px){ .grid{grid-template-columns:1fr;} }
</style>
</head>
<body>
<h1>Merging velocity: single vs two exponentials</h1>
<div class="bar">
  <div class="toggle" id="species"></div>
  <div class="toggle" id="yscale"><button class="active" data-v="linear">Linear y</button><button data-v="log">Log y</button></div>
</div>
<div class="grid" id="grid"></div>
<script>
const D = __DATA__;
let sp = Object.keys(D)[0], yscale = 'linear';
const r2 = x => (x === null || !isFinite(x)) ? 'n/a' : x.toFixed(3);

function buttons(){
  const t = document.getElementById('species'); t.innerHTML = '';
  Object.keys(D).forEach(k => {
    const b = document.createElement('button'); b.textContent = D[k].name; b.className = k === sp ? 'active' : '';
    b.onclick = () => { sp = k; buttons(); render(); }; t.appendChild(b);
  });
}
document.querySelectorAll('#yscale button').forEach(b => b.onclick = () => {
  yscale = b.dataset.v; document.querySelectorAll('#yscale button').forEach(x => x.classList.toggle('active', x === b)); render();
});

function render(){
  const S = D[sp], grid = document.getElementById('grid'); grid.innerHTML = '';
  const pos = a => yscale === 'log' ? a.map(v => v > 0 ? v : null) : a;
  const MODELS = [{key:'single', r2:'r2_single', label:'Single exponential'},
                  {key:'two', r2:'r2_two', label:'Two exponentials'}];
  S.layers.forEach((L, i) => {
    MODELS.forEach(M => {
      const id = 'p' + i + M.key, div = document.createElement('div'); div.className = 'card';
      div.innerHTML = '<div class="panel" id="' + id + '"></div>'; grid.appendChild(div);
      Plotly.newPlot(id, [
        {x:S.eps, y:pos(L.data), mode:'lines', name:'data', line:{color:'#1e3a8a', width:1.5}},
        {x:S.eps, y:pos(L[M.key]), mode:'lines', name:'model', line:{color:'#dc2626', width:2.5, dash:'dash'}}
      ], {
        title:{text:'<b>' + S.name + ', ' + L.pct + '% dropout</b> — ' + M.label + ' (R² = ' + r2(L[M.r2]) + ')', font:{size:14}},
        xaxis:{title:'Epsilon (bp)', gridcolor:'#f1f5f9'},
        yaxis:{title:'Merges / bp', type:yscale, gridcolor:'#f1f5f9'},
        legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.85)', font:{size:13}},
        margin:{l:60, r:15, t:40, b:45}, hovermode:'x unified'
      }, {responsive:true, displayModeBar:false});
    });
  });
}
buttons(); render();
</script>
</body>
</html>
"""


def clean(o):
    """NaN/inf -> None so the JSON is valid."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    return o


def main():
    ap = argparse.ArgumentParser(description="Exploratory: single vs two-exponential velocity fit (human, mouse)")
    ap.add_argument("--mc_dir", default=find_mc_dir(), help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=os.path.abspath(os.path.join(HERE, "..", "Results")), help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=2.0, help="Window start and anchor E0 in bp (default: 2)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Window end in bp (default: 200)")
    ap.add_argument("--period", type=float, default=3.0, help="Spacing of the spikes in bp (default: 3)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows, species = analyse(args)
    tag = f"{args.chrom}_eps_{args.eps_min:g}_{args.eps_max:g}bp"
    html_path = os.path.join(args.out_dir, f"velocity_v2_{tag}.html")
    csv_path = os.path.join(args.out_dir, f"velocity_v2_{tag}.csv")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(PAGE.replace("__DATA__", json.dumps(clean(species))))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'Species':<8s} {'Dropout':>8s} {'R2 single':>10s} {'R2 two':>8s}")
    for r in rows:
        print(f"{r['species']:<8s} {r['dropout_pct']:>7d}% {r['single_r2']:>10.3f} {r['two_r2']:>8.3f}")
    print(f"\nSaved:\n  {html_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
