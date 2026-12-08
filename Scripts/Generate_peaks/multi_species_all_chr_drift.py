#!/usr/bin/env python3
import os
import sys
import re
import gzip
import json
import argparse
import gc
import collections
import numpy as np

# Directory resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
INPUTS_DIR = os.path.join(DBSCAN_DIR, "Inputs")
OUTPUT_DIR = os.path.join(DBSCAN_DIR, "multi_species_all_chr_local")

SPECIES_DEFS = {
    "human": {
        "name": "Human (GRCh38)",
        "fasta": os.path.join(INPUTS_DIR, "human_autosomes.fa.gz"),
        "cpgi": os.path.join(DBSCAN_DIR, "Human_annotations", "cpgIslands_hg38.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Human_annotations", "repeats_hg38.bed.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 23)]
    },
    "mouse": {
        "name": "Mouse (mm39)",
        "fasta": os.path.join(INPUTS_DIR, "mouse_autosomes.fa.gz"),
        "cpgi": os.path.join(DBSCAN_DIR, "Mouse_annotations", "cpgIslands_mm39.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Mouse_annotations", "repeats_mm39.bed.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 20)]
    },
    "macaque": {
        "name": "Macaque (rheMac10)",
        "fasta": os.path.join(INPUTS_DIR, "macaque_autosomes.fa.gz"),
        "cpgi": os.path.join(DBSCAN_DIR, "Macaque_annotations", "cpgIslands_rheMac10.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Macaque_annotations", "repeats_rheMac10.bed.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 21)]
    },
    "naked_mole_rat": {
        "name": "Naked Mole-Rat (hetGla2)",
        "fasta": os.path.join(INPUTS_DIR, "naked_mole_rat_autosomes.fa.gz"),
        "cpgi": os.path.join(DBSCAN_DIR, "Naked_mole_rat_annotations", "cpgIslands_hetGla2.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Naked_mole_rat_annotations", "repeats_hetGla2.bed.gz"),
        "chrom_list": None  # Dynamically read all scaffolds directly from FASTA
    },

    "pig": {
        "name": "Pig (susScr11)",
        "fasta": os.path.join(INPUTS_DIR, "pig_autosomes.fa.gz"),
        "cpgi": os.path.join(DBSCAN_DIR, "Pig_annotations", "cpgIslands_susScr11.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Pig_annotations", "repeats_susScr11.bed.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 19)]  # Autosomes 1–18
    }
}

def safe_chrom_sort_key(chrom_str):
    """Sort chromosomes/scaffolds safely without crashing on non-numeric accession IDs."""
    clean_str = chrom_str.replace('chr', '')
    digits = re.findall(r'^\d+', clean_str)
    return (0, int(digits[0])) if digits else (1, chrom_str)

def get_chrom_or_scaffold_list(fasta_path, custom_list=None):
    """Return explicit chrom list or read all sequence headers directly from FASTA."""
    if custom_list:
        return custom_list
    
    if not os.path.exists(fasta_path):
        return []
        
    print(f"  [*] Reading scaffolds directly from {os.path.basename(fasta_path)}...")
    scaffolds = []
    open_fn = gzip.open if fasta_path.endswith('.gz') else open
    
    with open_fn(fasta_path, 'rt') as f:
        for line in f:
            if line.startswith('>'):
                raw_chrom = line[1:].split()[0]
                norm_chrom = raw_chrom if raw_chrom.startswith('chr') else f"chr{raw_chrom}"
                scaffolds.append(norm_chrom)
            
    print(f"  [+] Retained {len(scaffolds)} scaffolds/chromosomes from FASTA.")
    return scaffolds

def stream_fasta_chromosomes(fasta_path, valid_chroms):
    open_fn = gzip.open if fasta_path.endswith('.gz') else open
    curr_chrom = None
    chunks = []
    
    valid_set = set(valid_chroms)
    with open_fn(fasta_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith('>'):
                if curr_chrom and chunks and curr_chrom in valid_set:
                    yield curr_chrom, "".join(chunks)
                    chunks = []
                    gc.collect()
                raw_chrom = line[1:].split()[0]
                curr_chrom = raw_chrom if raw_chrom.startswith('chr') else f"chr{raw_chrom}"
            elif curr_chrom in valid_set:
                chunks.append(line)
        if curr_chrom and chunks and curr_chrom in valid_set:
            yield curr_chrom, "".join(chunks)
            gc.collect()

def load_all_bed_intervals(bed_path, pad_bp=0):
    chrom_intervals = collections.defaultdict(list)
    if not bed_path or not os.path.exists(bed_path):
        print(f"  [!] WARNING: BED file not found! Masking will silently fail for: {bed_path}")
        return chrom_intervals

    open_fn = gzip.open if bed_path.endswith('.gz') else open
    intervals_loaded = 0

    with open_fn(bed_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(('#', 'track', 'browser')): continue
            parts = line.split()
            if len(parts) >= 3:
                chrom = parts[0]
                norm_chrom = chrom if chrom.startswith('chr') else f"chr{chrom}"
                try:
                    start = max(0, int(parts[1]) - pad_bp)
                    end = int(parts[2]) + pad_bp
                    if start < end:
                        chrom_intervals[norm_chrom].append((start, end))
                        intervals_loaded += 1
                except ValueError:
                    continue
    if intervals_loaded > 0:
        print(f"  [+] Loaded {intervals_loaded:,} intervals from {os.path.basename(bed_path)}")
    return chrom_intervals

def merge_intervals(intervals):
    if not intervals: return np.empty((0, 2), dtype=np.int64)
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = []
    curr_start, curr_end = sorted_intervals[0]
    for s, e in sorted_intervals[1:]:
        if s <= curr_end:
            curr_end = max(curr_end, e)
        else:
            merged.append((curr_start, curr_end))
            curr_start, curr_end = s, e
    merged.append((curr_start, curr_end))
    return np.array(merged, dtype=np.int64)

def mask_positions(positions, merged_intervals):
    if len(positions) == 0 or len(merged_intervals) == 0: return positions
    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]
    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])
    return positions[~is_masked]

def extract_cpg_positions(seq, mask_softmasked=True):
    if mask_softmasked:
        return np.array([m.start() for m in re.finditer(r'CG', seq)], dtype=np.int64)
    return np.array([m.start() for m in re.finditer(r'CG', seq.upper())], dtype=np.int64)

def compute_sweep(pos, eps_range):
    n_sites = len(pos)
    if n_sites <= 1:
        return np.full(len(eps_range), n_sites, dtype=np.int64)
    gaps = np.diff(pos)
    sorted_gaps = np.sort(gaps)
    n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
    return (n_sites - n_bridged).astype(np.int64)

def run_mc_simulations_for_chrom(base_pos, dropout_rates, n_trials, eps_range):
    n_base = len(base_pos)
    results = {}
    for rate in dropout_rates:
        keep_fraction = 1.0 - rate
        k_sites = int(round(n_base * keep_fraction))
        counts_trials = np.zeros((n_trials, len(eps_range)), dtype=np.int64)

        for trial in range(n_trials):
            if rate == 0.0 or k_sites == n_base:
                sampled = base_pos
            elif k_sites == 0:
                sampled = np.array([], dtype=np.int64)
            else:
                sampled = np.random.choice(base_pos, size=k_sites, replace=False)
                sampled.sort()
            
            counts_trials[trial, :] = compute_sweep(sampled, eps_range)
            
        results[rate] = {"n_sites": k_sites, "counts_trials": counts_trials}
    return results

def compute_stats_from_counts(rate, data, eps_range):
    counts_trials = data["counts_trials"]
    mean_counts = np.mean(counts_trials, axis=0)

    step = eps_range[1] - eps_range[0] if len(eps_range) > 1 else eps_range[0]
    prev = np.concatenate(
        [np.full((counts_trials.shape[0], 1), data["n_sites"]), counts_trials[:, :-1]], axis=1
    )
    decay_trials = (prev - counts_trials) / step

    mean_decay = np.mean(decay_trials, axis=0)
    std_decay = np.std(decay_trials, axis=0)
    
    return {
        "rate_pct": int(round(rate * 100)),
        "label": f"{int(round(rate * 100))}% Loss ({data['n_sites']:,} CpGs)",
        "n_sites": data["n_sites"],
        "mean_counts": mean_counts.tolist(),
        "mean_decay": mean_decay.tolist(),
        "std_decay": std_decay.tolist(),
        "norm_decay_remaining": (mean_decay / max(data["n_sites"], 1)).tolist()
    }

def save_mc_data(out_path, eps_range, dropout_rates, n_trials, store):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    arrays = {
        "eps": np.asarray(eps_range, dtype=np.int64),
        "dropout_pct": np.array([int(round(r * 100)) for r in dropout_rates], dtype=np.int64),
        "n_trials": np.array(n_trials, dtype=np.int64),
    }
    n_curves = 0
    for scope, by_rate in store.items():
        for rate, d in by_rate.items():
            pct = int(round(rate * 100))
            arrays[f"{scope}__drop{pct:02d}__counts_trials"] = np.asarray(d["counts_trials"], dtype=np.int32)
            arrays[f"{scope}__drop{pct:02d}__n_sites"] = np.array(d["n_sites"], dtype=np.int64)
            n_curves += 1
    np.savez_compressed(out_path, **arrays)
    print(f"  [+] Saved Monte Carlo data ({n_curves} scope x dropout layers) -> {out_path}")

def build_html_dashboard(species_payload, eps_range, args, out_html_path):
    all_chroms = set()
    for sp_data in species_payload.values():
        all_chroms.update(sp_data["chrom_list"])
    sorted_chroms = sorted(list(all_chroms), key=safe_chrom_sort_key)
    
    eps_list = eps_range.tolist()
    palette = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]
    
    for sp_key in species_payload:
        for scope in ["pooled"] + sorted_chroms:
            if scope in species_payload[sp_key]["data"]:
                for i, s in enumerate(species_payload[sp_key]["data"][scope]["series"]):
                    s["color"] = palette[i % len(palette)]

    json_data = {
        "max_eps": args.max_eps,
        "n_trials": args.n_trials,
        "eps_range": eps_list,
        "species_data": species_payload
    }
    json_str = json.dumps(json_data)

    chrom_options = '<option value="pooled">Whole Genome (Pooled Autosomes)</option>'
    for c in sorted_chroms:
        chrom_options += f'<option value="{c}">{c.upper()}</option>'

    n_species = len(species_payload)
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{n_species}-Species Multi-Chromosome Drift Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{ --bg-color: #f8fafc; --card-bg: #ffffff; --border-color: #e2e8f0; --text-primary: #0f172a; --text-secondary: #475569; --blue-soft: #2563eb; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background-color: var(--bg-color); color: var(--text-primary); margin: 0; padding: 24px; }}
        .header-card {{ background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px; padding: 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .header-title {{ font-size: 22px; font-weight: 700; margin: 0 0 8px 0; }}
        .header-subtitle {{ font-size: 14px; color: var(--text-secondary); margin: 0; }}
        .controls-row {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px; margin-top: 16px; border-top: 1px solid var(--border-color); padding-top: 16px; }}
        #chrom-select {{ padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border-color); font-weight: 600; background: var(--card-bg); cursor: pointer; outline: none; min-width: 250px; }}
        .tab-bar {{ display: flex; gap: 8px; border-bottom: 2px solid var(--border-color); margin-bottom: 20px; flex-wrap: wrap; }}
        .tab-btn {{ border: none; background: transparent; padding: 10px 20px; font-size: 14px; font-weight: 600; color: var(--text-secondary); cursor: pointer; border-bottom: 3px solid transparent; transition: all 0.2s ease; }}
        .tab-btn.active {{ color: var(--blue-soft); border-bottom-color: var(--blue-soft); background: #eff6ff; border-radius: 6px 6px 0 0; }}
        .grid-layout {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
        .card {{ background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.03); }}
        .full-width {{ grid-column: span 2; }}
        .plot-box {{ width: 100%; height: 420px; }}
        .plot-box-sm {{ width: 100%; height: 380px; }}
    </style>
</head>
<body>

    <div class="header-card">
        <h1 class="header-title">Multi-Species Monte Carlo Demethylation Dashboard</h1>
        <p class="header-subtitle">Open Sea CpGs | Monte Carlo Iterations: <strong>{args.n_trials}</strong> | Epsilon: <strong>1–{args.max_eps} bp</strong></p>
        
        <div class="controls-row">
            <div>
                <label for="chrom-select" style="font-weight: 600; margin-right: 8px;">Target Region:</label>
                <select id="chrom-select" onchange="updateView()">
                    {chrom_options}
                </select>
            </div>
        </div>
    </div>

    <div class="tab-bar" id="tab-bar"></div>

    <div id="single-species-view">
        <div class="grid-layout">
            <div class="card full-width"><div id="plot-velocity-full" class="plot-box"></div></div>
            <div class="card"><div id="plot-velocity-zoom" class="plot-box-sm"></div></div>
            <div class="card"><div id="plot-velocity-norm" class="plot-box-sm"></div></div>
            <div class="card full-width"><div id="plot-counts-decay" class="plot-box"></div></div>
        </div>
    </div>

    <div id="comparison-view" style="display: none;">
        <div class="grid-layout">
            <div class="card full-width"><div id="plot-comp-baseline-zoom" class="plot-box"></div></div>
            <div class="card full-width"><div id="plot-comp-norm-zoom" class="plot-box"></div></div>
        </div>
    </div>

    <script>
        const payload = {json_str};
        const speciesKeys = Object.keys(payload.species_data);
        let currentSpecies = speciesKeys[0] || 'human';
        let currentScope = 'pooled';

        const spColors = {{ human: '#2563eb', macaque: '#0d9488', mouse: '#dc2626', naked_mole_rat: '#ca8a04' }};
        const fallbackColors = ['#2563eb', '#0d9488', '#dc2626', '#ca8a04', '#16a34a', '#9333ea', '#ea580c'];

        function initTabs() {{
            const tabBar = document.getElementById('tab-bar');
            tabBar.innerHTML = '';
            
            speciesKeys.forEach((spKey, idx) => {{
                const btn = document.createElement('button');
                btn.className = `tab-btn ${{idx === 0 ? 'active' : ''}}`;
                btn.id = `tab-${{spKey}}`;
                btn.innerText = payload.species_data[spKey].name;
                btn.onclick = () => setSpecies(spKey);
                tabBar.appendChild(btn);
            }});

            const compBtn = document.createElement('button');
            compBtn.className = 'tab-btn';
            compBtn.id = 'tab-compare';
            compBtn.innerText = 'Cross-Species Overlay';
            compBtn.onclick = () => setSpecies('compare');
            tabBar.appendChild(compBtn);
        }}

        function setSpecies(sp) {{
            currentSpecies = sp;
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(`tab-${{sp}}`).classList.add('active');
            updateView();
        }}

        function updateView() {{
            currentScope = document.getElementById('chrom-select').value;
            
            if (currentSpecies === 'compare') {{
                document.getElementById('single-species-view').style.display = 'none';
                document.getElementById('comparison-view').style.display = 'block';
                renderComparisonPlots();
            }} else {{
                document.getElementById('single-species-view').style.display = 'block';
                document.getElementById('comparison-view').style.display = 'none';
                renderSingleSpeciesPlots();
            }}
        }}

        function renderSingleSpeciesPlots() {{
            const spData = payload.species_data[currentSpecies];
            if (!spData || !spData.data[currentScope]) {{
                const msg = [{{ x: [0], y: [0], text: ['Data not available for this chromosome'], mode: 'text' }}];
                const layout = {{ xaxis: {{visible: false}}, yaxis: {{visible: false}} }};
                Plotly.newPlot('plot-velocity-full', msg, layout);
                Plotly.newPlot('plot-velocity-zoom', msg, layout);
                Plotly.newPlot('plot-velocity-norm', msg, layout);
                Plotly.newPlot('plot-counts-decay', msg, layout);
                return;
            }}

            const series = spData.data[currentScope].series;
            const scopeLabel = currentScope === 'pooled' ? 'Whole Genome' : currentScope.toUpperCase();

            const tracesFull = series.map(s => ({{
                x: payload.eps_range, y: s.mean_decay, type: 'scatter', mode: 'lines',
                name: s.label, line: {{ color: s.color, width: 2 }}, hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.1f}}<extra></extra>'
            }}));
            Plotly.newPlot('plot-velocity-full', tracesFull, {{
                title: {{ text: `<b>A. ${{spData.name}} (${{scopeLabel}}) — Merging Velocity Profile (-dN/dE)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Merged Clusters / 1 bp ΔE', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', legend: {{ orientation: 'h', y: -0.18 }}, margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});

            const tracesZoom = series.map(s => ({{
                x: payload.eps_range.slice(0, 25), y: s.mean_decay.slice(0, 25), type: 'scatter', mode: 'lines+markers',
                marker: {{ size: 4 }}, name: s.label, line: {{ color: s.color, width: 2 }}, showlegend: false, hovertemplate: 'Eps: %{{x}} bp<br>Vel: %{{y:,.1f}}<extra></extra>'
            }}));
            Plotly.newPlot('plot-velocity-zoom', tracesZoom, {{
                title: {{ text: `<b>B. Micro-Peak Collapse Zoom (1–25 bp)</b>`, font: {{ size: 13 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Merged Clusters / bp', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});

            const tracesNorm = series.map(s => ({{
                x: payload.eps_range.slice(0, 30), y: s.norm_decay_remaining.slice(0, 30), type: 'scatter', mode: 'lines',
                name: s.label, line: {{ color: s.color, width: 2 }}, showlegend: false, hovertemplate: 'Eps: %{{x}} bp<br>Rel Vel: %{{y:.4f}}<extra></extra>'
            }}));
            Plotly.newPlot('plot-velocity-norm', tracesNorm, {{
                title: {{ text: `<b>C. Relative Density (Velocity / Surviving CpGs)</b>`, font: {{ size: 13 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Merged / Surviving CpG', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});

            const tracesCounts = series.map(s => ({{
                x: payload.eps_range, y: s.mean_counts, type: 'scatter', mode: 'lines',
                name: s.label, line: {{ color: s.color, width: 2 }}, showlegend: false, hovertemplate: 'Eps: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
            }}));
            Plotly.newPlot('plot-counts-decay', tracesCounts, {{
                title: {{ text: `<b>D. Absolute Cluster Count Decay N(E)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Total Clusters (N)', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});
        }}

        function renderComparisonPlots() {{
            const scopeLabel = currentScope === 'pooled' ? 'Whole Genome' : currentScope.toUpperCase();
            const tracesBase = [], tracesNormBase = [];
            
            speciesKeys.forEach((sp, idx) => {{
                const spD = payload.species_data[sp];
                if(spD && spD.data[currentScope]) {{
                    const s0 = spD.data[currentScope].series[0];
                    const spColor = spColors[sp] || fallbackColors[idx % fallbackColors.length];
                    tracesBase.push({{
                        x: payload.eps_range.slice(0, 30), y: s0.mean_decay.slice(0, 30), type: 'scatter', mode: 'lines+markers',
                        marker: {{ size: 5 }}, name: `${{spD.name}} (${{s0.n_sites.toLocaleString()}} CpGs)`,
                        line: {{ color: spColor, width: 2.5 }}, hovertemplate: 'Eps: %{{x}} bp<br>Vel: %{{y:,.1f}}<extra></extra>'
                    }});
                    tracesNormBase.push({{
                        x: payload.eps_range.slice(0, 30), y: s0.norm_decay_remaining.slice(0, 30), type: 'scatter', mode: 'lines+markers',
                        marker: {{ size: 5 }}, name: `${{spD.name}} (Normalized)`,
                        line: {{ color: spColor, width: 2.5 }}, hovertemplate: 'Eps: %{{x}} bp<br>Rel Vel: %{{y:.4f}}<extra></extra>'
                    }});
                }}
            }});

            Plotly.newPlot('plot-comp-baseline-zoom', tracesBase, {{
                title: {{ text: `<b>Baseline Micro-Peak Geometry (${{scopeLabel}}, 0% Loss, 1–30 bp)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Merged Clusters / bp', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', legend: {{ orientation: 'h', y: -0.18 }}, margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});

            Plotly.newPlot('plot-comp-norm-zoom', tracesNormBase, {{
                title: {{ text: `<b>Relative Density Micro-Peaks (${{scopeLabel}}, Velocity / Baseline CpGs)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }}, yaxis: {{ title: 'Merged / Baseline CpG', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified', legend: {{ orientation: 'h', y: -0.18 }}, margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});
        }}

        initTabs();
        updateView();
    </script>
</body>
</html>
"""
    with open(out_html_path, "w") as f:
        f.write(html_content)
    print(f"\n[+] Multi-Species Dashboard generated at:\n  -> {out_html_path}")

def main():
    parser = argparse.ArgumentParser(description="Whole Genome Monte Carlo CpG Drift Dashboard")
    parser.add_argument("-s", "--species", nargs="+", choices=list(SPECIES_DEFS.keys()) + ["all"], default=["all"], help="Species to analyze (default: all)")
    parser.add_argument("-o", "--output_dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step size in bp")
    parser.add_argument("--n_trials", type=int, default=100, help="Monte Carlo trials per dropout rate")
    args = parser.parse_args()

    target_species = list(SPECIES_DEFS.keys()) if "all" in args.species else args.species
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)
    dropout_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    species_payload = {}

    for sp_key in target_species:
        sp_cfg = SPECIES_DEFS[sp_key]
        print(f"\n==========================================")
        print(f" Processing Species: {sp_cfg['name']}")
        print(f"==========================================")

        fasta_path = sp_cfg["fasta"]
        if not os.path.exists(fasta_path):
            print(f"  [!] Missing FASTA for {sp_key}: {fasta_path}. Skipping...")
            continue

        valid_chroms = get_chrom_or_scaffold_list(fasta_path, sp_cfg["chrom_list"])
        if not valid_chroms:
            print(f"  [!] No valid chromosomes found for {sp_key}. Skipping...")
            continue

        cpgi_dict = load_all_bed_intervals(sp_cfg["cpgi"], pad_bp=0)
        repeats_dict = load_all_bed_intervals(sp_cfg["repeats"], pad_bp=0)

        chr_results = {}
        pooled_counts = {r: np.zeros((args.n_trials, len(eps_range)), dtype=np.int64) for r in dropout_rates}
        pooled_sites = {r: 0 for r in dropout_rates}
        mc_store = {}

        print("  Streaming chromosomes and running MC simulations...")
        for chrom, seq in stream_fasta_chromosomes(fasta_path, valid_chroms):
            cpg_pos = extract_cpg_positions(seq, mask_softmasked=True)
            
            intervals = []
            intervals.extend(cpgi_dict.get(chrom, []))
            intervals.extend(repeats_dict.get(chrom, []))
            
            if intervals:
                merged = merge_intervals(intervals)
                base_positions = mask_positions(cpg_pos, merged)
            else:
                base_positions = cpg_pos
                
            n_base = len(base_positions)
            if n_base == 0: continue
            
            res_dict = run_mc_simulations_for_chrom(base_positions, dropout_rates, args.n_trials, eps_range)
            
            chr_series = []
            for rate in dropout_rates:
                rd = res_dict[rate]
                pooled_counts[rate] += rd["counts_trials"]
                pooled_sites[rate] += rd["n_sites"]
                chr_series.append(compute_stats_from_counts(rate, rd, eps_range))
            
            chr_results[chrom] = {"series": chr_series}
            mc_store[chrom] = {r: {"n_sites": res_dict[r]["n_sites"], "counts_trials": res_dict[r]["counts_trials"]} for r in dropout_rates}
            print(f"    - {chrom}: {n_base:,} Open Sea CpGs")

        pooled_series = []
        for rate in dropout_rates:
            agg_data = {"n_sites": pooled_sites[rate], "counts_trials": pooled_counts[rate]}
            if agg_data["n_sites"] > 0:
                pooled_series.append(compute_stats_from_counts(rate, agg_data, eps_range))
                
        chr_results["pooled"] = {"series": pooled_series}
        print(f"  [+] Whole Genome Pooled: {pooled_sites[0.0]:,} Baseline Open Sea CpGs")

        mc_store["pooled"] = {r: {"n_sites": pooled_sites[r], "counts_trials": pooled_counts[r]} for r in dropout_rates if pooled_sites[r] > 0}
        save_mc_data(os.path.join(args.output_dir, f"mc_dropout_cores_repeats_masked_{sp_key}.npz"),
                     eps_range, dropout_rates, args.n_trials, mc_store)

        species_payload[sp_key] = {
            "name": sp_cfg["name"],
            "chrom_list": valid_chroms,
            "data": chr_results
        }

    if not species_payload:
        print("\n[!] No species were processed. Exiting.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    species_tag = "_".join(target_species)
    out_html_path = os.path.join(args.output_dir, f"drift_dashboard_{species_tag}.html")
    build_html_dashboard(species_payload, eps_range, args, out_html_path)

if __name__ == "__main__":
    main()