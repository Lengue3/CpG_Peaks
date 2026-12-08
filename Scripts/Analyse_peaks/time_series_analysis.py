#!/usr/bin/env python3
"""
time_series_analysis.py -- are the spikes in the merging velocity periodic? Human and mouse only.

Steps (per species and dropout layer, on the trial-mean velocity):

  1. Smooth fit WITHOUT oscillations, least squares on the linear scale over --eps_min..--eps_max:
         smooth(E) = V0 * exp(-f x) + A * exp(-g x),   x = E - E0,  E0 = --eps_min,  g > f
     No period is assumed anywhere, so the test below is not biased toward 3 bp.
  2. Relative residual:  r(E) = v(E) / smooth(E) - 1   (fraction above / below the smooth curve).
     Slow waves left by an imperfect smooth fit are then removed by subtracting a centred running
     mean over --detrend_window bp (default 9). Without this, those slow waves dominate the residual,
     inflate the shuffle threshold and hide real short periods. Only periods shorter than the window
     can be tested, so --max_period defaults to 8 bp.
  3. Periodogram of r: how much of r is explained by a regular wave of each period
     (normalised power = share of the residual variance, on a fine grid from 2 bp to --max_period).
     Autocorrelation (ACF) of r is computed too, as a visual check.
  4. Shuffle test: r is randomly reordered --n_shuffles times (same values, rhythm destroyed) and the
     periodogram is recomputed. For each shuffle the HIGHEST power over all periods is kept; the 99th
     percentile of those maxima is the significance threshold. Comparing with the maximum over all
     periods accounts for testing many periods at once. A peak's p-value is the fraction of shuffles
     whose maximum reaches its power.

Outputs (in --out_dir):
    time_series_<tag>.html   one tab per species; per layer: fit, residual, periodogram, ACF
    time_series_<tag>.csv    one row per species x layer: significant periods, power, p-values

Usage:
    python time_series_analysis.py
    python time_series_analysis.py --eps_min 2 --eps_max 200 --detrend_window 15 --max_period 12
"""

import os
import csv
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_PREFIX = "mc_dropout_cores_repeats_masked_"
SPECIES = {"human": "Human", "mouse": "Mouse"}
ALPHA = 0.01          # significance level of the shuffle threshold
N_FREQ = 1500         # points of the periodogram grid


def find_mc_dir(script_dir=HERE):
    candidates = [os.path.abspath(os.path.join(script_dir, *([".."] * k), "multi_species_all_chr_local"))
                  for k in (1, 2, 3)]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def velocity_trials(counts_trials, n0, step):
    """v(E) = (N(E - step) - N(E)) / step for every trial; the first bin starts from n0 clusters."""
    prev = np.concatenate([np.full((counts_trials.shape[0], 1), n0), counts_trials[:, :-1]], axis=1)
    return (prev - counts_trials) / step


# --------------------------------------------------------------------------- #
# 1. Smooth two-exponential fit (no oscillations)
# --------------------------------------------------------------------------- #
def _smooth_profile(fs, gs, x, y):
    """For every (f, g): SSE and closed-form best (V0, A). Pairs with g <= f get SSE = inf."""
    Ef, Eg = np.exp(-np.outer(fs, x)), np.exp(-np.outer(gs, x))
    a, b, c = (Ef * Ef).sum(1)[:, None], Ef @ Eg.T, (Eg * Eg).sum(1)[None, :]
    p, q = (Ef @ y)[:, None], (Eg @ y)[None, :]
    det = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        V0 = (c * p - b * q) / det
        A = (a * q - b * p) / det
        sse = float(y @ y) - (V0 * p + A * q)
    sse[(gs[None, :] <= fs[:, None]) | (det <= 1e-10 * a * c) | ~np.isfinite(sse)] = np.inf
    return sse, V0, A


def fit_smooth(x, y):
    fs, gs = np.logspace(-4, -0.3, 150), np.logspace(-2.5, 0.7, 150)
    for _ in range(3):
        sse, V0, A = _smooth_profile(fs, gs, x, y)
        i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
        best = dict(V0=float(V0[i, j]), f=float(fs[i]), A=float(A[i, j]), g=float(gs[j]))
        fs = np.geomspace(fs[max(i - 1, 0)], fs[min(i + 1, fs.size - 1)], 40)
        gs = np.geomspace(gs[max(j - 1, 0)], gs[min(j + 1, gs.size - 1)], 40)
    model = best["V0"] * np.exp(-best["f"] * x) + best["A"] * np.exp(-best["g"] * x)
    sst = float(((y - y.mean()) ** 2).sum())
    best["r2"] = 1 - float(((y - model) ** 2).sum()) / sst if sst > 0 else np.nan
    return best, model


# --------------------------------------------------------------------------- #
# 3-4. Periodogram, ACF, shuffle test
# --------------------------------------------------------------------------- #
def periodogram_basis(t, step, max_period):
    freqs = np.linspace(1.0 / max_period, 0.5 / step, N_FREQ)   # cycles / bp, up to the Nyquist limit
    ph = 2 * np.pi * np.outer(freqs, t - t[0])
    return freqs, np.cos(ph), np.sin(ph)


def norm_power(D, C, S):
    """Normalised periodogram of each row of D (rows already mean-centred). Shape (rows, freqs)."""
    D = np.atleast_2d(D)
    return ((D @ C.T) ** 2 + (D @ S.T) ** 2) / (D.shape[1] * (D * D).sum(1, keepdims=True))


def acf(d, max_lag):
    c0 = float(d @ d)
    return np.array([float(d[:d.size - k] @ d[k:]) / c0 for k in range(max_lag + 1)])


def find_peaks(freqs, power, thr, df_min):
    """Local maxima above thr, keeping only the strongest within df_min of each other."""
    padded = np.concatenate([[-np.inf], power, [-np.inf]])
    loc = np.where((padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:]) & (power > thr))[0]
    kept = []
    for i in loc[np.argsort(-power[loc])]:
        if all(abs(freqs[i] - freqs[k]) > df_min for k in kept):
            kept.append(int(i))
    return kept


def running_mean(r, w):
    """Centred running mean over w points; near the edges the window shrinks to what is available."""
    k = np.ones(w)
    return np.convolve(r, k, "same") / np.convolve(np.ones_like(r), k, "same")


def analyse_layer(eps, v, e0, step, args, rng):
    x = eps - e0
    fit, smooth = fit_smooth(x, v)
    r = v / smooth - 1
    w = int(round(args.detrend_window / step))
    if w > 1:
        r = r - running_mean(r, w)
    d = r - r.mean()

    freqs, C, S = periodogram_basis(eps, step, args.max_period)
    power = norm_power(d, C, S)[0]
    shuffled = np.array([rng.permutation(d) for _ in range(args.n_shuffles)])
    null_max = norm_power(shuffled, C, S).max(axis=1)
    thr = float(np.quantile(null_max, 1 - ALPHA))

    df_min = 1.5 / (eps.size * step)          # roughly the frequency resolution of the window
    peaks = []
    for i in find_peaks(freqs, power, thr, df_min):
        p = (1 + int((null_max >= power[i]).sum())) / (args.n_shuffles + 1)
        peaks.append({"period": float(1 / freqs[i]), "power": float(power[i]), "p": p})
    return dict(fit=fit, smooth=smooth, resid=r, periods=1 / freqs, power=power, thr=thr, peaks=peaks,
                acf=acf(d, min(args.max_lag, eps.size - 2)), acf_band=2.576 / np.sqrt(eps.size))


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(args):
    rng = np.random.default_rng(args.seed)
    rows, species = [], {}
    for sp, name in SPECIES.items():
        path = os.path.join(args.mc_dir, NPZ_PREFIX + sp + ".npz")
        if not os.path.exists(path):
            print(f"[!] {path} not found, skipping {sp}")
            continue
        dat = np.load(path)
        eps_all = dat["eps"].astype(np.float64)
        step = eps_all[1] - eps_all[0] if eps_all.size > 1 else eps_all[0]
        win = (eps_all >= args.eps_min) & (eps_all <= args.eps_max)
        if win.sum() < 20:
            print(f"[!] {sp}: fewer than 20 eps bins inside the window, skipping")
            continue
        eps = eps_all[win]
        layers = []
        for pct in sorted(int(p) for p in dat["dropout_pct"]):
            kc, kn = f"{args.chrom}__drop{pct:02d}__counts_trials", f"{args.chrom}__drop{pct:02d}__n_sites"
            if kc not in dat.files:
                print(f"[!] {sp}: no {args.chrom} layer at {pct}% dropout")
                continue
            n0 = int(dat[kn])
            v = velocity_trials(dat[kc].astype(np.float64), n0, step).mean(axis=0)[win]
            R = analyse_layer(eps, v, args.eps_min, step, args, rng)
            pk = R["peaks"]
            rows.append({"species": sp, "dropout_pct": pct, "n0": n0, "smooth_r2": R["fit"]["r2"],
                         "threshold_power": R["thr"], "n_significant": len(pk),
                         "periods_bp": ";".join(f"{q['period']:.2f}" for q in pk),
                         "powers": ";".join(f"{q['power']:.4f}" for q in pk),
                         "p_values": ";".join(f"{q['p']:.4g}" for q in pk),
                         **{f"smooth_{k}": R["fit"][k] for k in ("V0", "f", "A", "g")}})
            layers.append({"pct": pct, "data": v, "smooth": R["smooth"], "resid": R["resid"],
                           "periods": R["periods"], "power": R["power"], "thr": R["thr"],
                           "peaks": pk, "acf": R["acf"], "acf_band": R["acf_band"], "r2": R["fit"]["r2"]})
            print(f"  {sp} {pct}% done")
        if layers:
            species[sp] = {"name": name, "eps": eps, "layers": layers}
    if not rows:
        raise SystemExit("No data loaded. Check --mc_dir and --chrom.")
    return rows, species


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Time series analysis of the velocity spikes</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }
  h1 { font-size:20px; margin:0 0 14px; }
  h2 { font-size:16px; margin:26px 0 4px; }
  .sig { font-size:14px; color:#475569; margin:0 0 10px; }
  .bar { display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-bottom:6px; }
  .toggle { display:inline-flex; background:#f1f5f9; padding:4px; border-radius:8px; border:1px solid #e2e8f0; }
  .toggle button { border:none; background:transparent; padding:7px 16px; font-size:14px; font-weight:600; color:#475569; border-radius:6px; cursor:pointer; }
  .toggle button.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(0,0,0,.1); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:10px; }
  .panel { height:320px; width:100%; }
  @media (max-width:1000px){ .grid{grid-template-columns:1fr;} }
</style>
</head>
<body>
<h1>Time series analysis of the velocity spikes</h1>
<div class="bar"><div class="toggle" id="species"></div></div>
<div id="layers"></div>
<script>
const D = __DATA__, CFG = {responsive:true, displayModeBar:false};
const DATA = '#1e3a8a', MODEL = '#dc2626';
let sp = Object.keys(D)[0];
const lay = (title, xt, yt, extra) => Object.assign({
  title:{text:'<b>'+title+'</b>', font:{size:14}}, xaxis:{title:xt, gridcolor:'#f1f5f9'}, yaxis:{title:yt, gridcolor:'#f1f5f9'},
  margin:{l:60, r:15, t:40, b:45}, showlegend:true, legend:{x:1, xanchor:'right', y:1, bgcolor:'rgba(255,255,255,0.85)'}, hovermode:'closest'}, extra || {});
const pfmt = p => p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3);

function buttons(){
  const t = document.getElementById('species'); t.innerHTML = '';
  Object.keys(D).forEach(k => {
    const b = document.createElement('button'); b.textContent = D[k].name; b.className = k === sp ? 'active' : '';
    b.onclick = () => { sp = k; buttons(); render(); }; t.appendChild(b);
  });
}

function render(){
  const S = D[sp], box = document.getElementById('layers'); box.innerHTML = '';
  S.layers.forEach((L, i) => {
    const sig = L.peaks.length ? 'Significant periods: ' + L.peaks.map(q => q.period.toFixed(2) + ' bp (' + pfmt(q.p) + ')').join(', ')
                               : 'No significant period';
    const sec = document.createElement('div');
    sec.innerHTML = '<h2>' + S.name + ', ' + L.pct + '% dropout</h2><div class="sig">' + sig + '</div><div class="grid">'
      + ['fit','res','per','acf'].map(k => '<div class="card"><div class="panel" id="' + k + i + '"></div></div>').join('') + '</div>';
    box.appendChild(sec);

    Plotly.newPlot('fit' + i, [
      {x:S.eps, y:L.data, mode:'lines', name:'data', line:{color:DATA, width:1.5}},
      {x:S.eps, y:L.smooth, mode:'lines', name:'smooth fit (no oscillations)', line:{color:MODEL, width:2.5, dash:'dash'}}
    ], lay('1. Smooth fit (R² = ' + (L.r2 === null ? 'n/a' : L.r2.toFixed(3)) + ')', 'Epsilon (bp)', 'Merges / bp'), CFG);

    Plotly.newPlot('res' + i, [
      {x:S.eps, y:L.resid, mode:'lines', name:'residual', line:{color:DATA, width:1.5}}
    ], lay('2. Residual (data / smooth − 1, slow waves removed)', 'Epsilon (bp)', 'Fraction above smooth', {showlegend:false}), CFG);

    const pk = L.peaks;
    Plotly.newPlot('per' + i, [
      {x:L.periods, y:L.power, mode:'lines', name:'data', line:{color:DATA, width:1.5}},
      {x:[Math.min(...L.periods), Math.max(...L.periods)], y:[L.thr, L.thr], mode:'lines', name:'99% shuffle threshold', line:{color:MODEL, width:2, dash:'dash'}},
      {x:pk.map(q => q.period), y:pk.map(q => q.power), mode:'markers+text', name:'significant', text:pk.map(q => q.period.toFixed(2) + ' bp'),
       textposition:'top center', marker:{color:MODEL, size:9}, showlegend:false}
    ], lay('3. Periodogram', 'Period (bp)', 'Share of residual variance',
           {xaxis:{title:'Period (bp)', tickvals:[2,3,4,5,6,7,8,10,12,15,20,30], gridcolor:'#f1f5f9'}}), CFG);

    const acf = L.acf.slice(1), lags = acf.map((_, k) => k + 1), last = lags[lags.length - 1];
    Plotly.newPlot('acf' + i, [
      {x:lags, y:acf, type:'bar', name:'ACF', marker:{color:DATA}},
      {x:[0.5, last + 0.5], y:[L.acf_band, L.acf_band], mode:'lines', name:'approx. 99% noise band', line:{color:MODEL, width:1.5, dash:'dash'}},
      {x:[0.5, last + 0.5], y:[-L.acf_band, -L.acf_band], mode:'lines', showlegend:false, line:{color:MODEL, width:1.5, dash:'dash'}}
    ], lay('4. Autocorrelation', 'Shift (bp)', 'Correlation', {xaxis:{title:'Shift (bp)', dtick:3, range:[0.5, last + 0.5], gridcolor:'#f1f5f9'}}), CFG);
  });
}
buttons(); render();
</script>
</body>
</html>
"""


def to_jsonable(o):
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


def main():
    ap = argparse.ArgumentParser(description="Periodicity of the velocity spikes (human, mouse)")
    ap.add_argument("--mc_dir", default=find_mc_dir(), help="Directory containing mc_dropout_*.npz files")
    ap.add_argument("-o", "--out_dir", default=os.path.abspath(os.path.join(HERE, "..", "Results")), help="Output directory")
    ap.add_argument("--chrom", default="pooled", help="Chromosome/region to analyze (default: pooled)")
    ap.add_argument("--eps_min", type=float, default=2.0, help="Window start and anchor E0 in bp (default: 2)")
    ap.add_argument("--eps_max", type=float, default=200.0, help="Window end in bp (default: 200)")
    ap.add_argument("--detrend_window", type=float, default=9.0,
                    help="Running-mean window (bp) subtracted from the residual to remove slow waves; "
                         "0 = off (default: 9)")
    ap.add_argument("--max_period", type=float, default=8.0,
                    help="Longest period tested in bp; keep it below --detrend_window (default: 8)")
    ap.add_argument("--max_lag", type=int, default=30, help="Longest ACF shift in bp (default: 30)")
    ap.add_argument("--n_shuffles", type=int, default=1000, help="Number of shuffles (default: 1000)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed, for reproducible shuffles (default: 0)")
    args = ap.parse_args()
    if args.detrend_window > 0 and args.max_period >= args.detrend_window:
        print(f"[!] --max_period {args.max_period:g} >= --detrend_window {args.detrend_window:g}: "
              f"periods that long are partly removed by the detrending and will look weaker")
    os.makedirs(args.out_dir, exist_ok=True)

    rows, species = run(args)
    tag = f"{args.chrom}_eps_{args.eps_min:g}_{args.eps_max:g}bp"
    html_path = os.path.join(args.out_dir, f"time_series_{tag}.html")
    csv_path = os.path.join(args.out_dir, f"time_series_{tag}.csv")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(PAGE.replace("__DATA__", json.dumps(to_jsonable(species))))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'Species':<8s} {'Dropout':>8s} {'Smooth R2':>10s}  Significant periods (bp, p)")
    for r in rows:
        per = r["periods_bp"].split(";") if r["periods_bp"] else []
        ps = r["p_values"].split(";") if r["p_values"] else []
        txt = ", ".join(f"{a} ({'<0.001' if float(b) < 0.001 else b})" for a, b in zip(per, ps)) or "none"
        print(f"{r['species']:<8s} {r['dropout_pct']:>7d}% {r['smooth_r2']:>10.3f}  {txt}")
    print(f"\nSaved:\n  {html_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
