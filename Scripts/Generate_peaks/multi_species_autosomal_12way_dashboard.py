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
            if not line or line.startswith(('#', 'track', 'browser')):
                continue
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
        print(f"  [+] Loaded {intervals_loaded:,} intervals from {os.path.basename(bed_path)} (pad={pad_bp}bp)")
        
    return chrom_intervals

def merge_intervals(intervals):
    if not intervals:
        return np.empty((0, 2), dtype=np.int64)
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
    if len(positions) == 0 or len(merged_intervals) == 0:
        return positions
    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]
    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])
    return positions[~is_masked]

def compute_sweep(pos, eps_range):
    pos = np.sort(pos)
    n_sites = len(pos)
    if n_sites <= 1:
        return np.full(len(eps_range), n_sites, dtype=np.int64)

    gaps = np.diff(pos)
    sorted_gaps = np.sort(gaps)
    n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
    counts = (n_sites - n_bridged).astype(np.int64)
    return counts

def compute_decay(counts, eps_range, n0):
    step = eps_range[1] - eps_range[0] if len(eps_range) > 1 else eps_range[0]
    prev = np.concatenate(([n0], counts[:-1]))
    return (prev - counts) / step

SAVE_GROUP_TITLE = "4. Cores + Repeats Masked"

def gap_histogram(pos, cap):
    hist = np.zeros(cap + 2, dtype=np.int64)
    if len(pos) > 1:
        gaps = np.diff(pos)
        hist += np.bincount(np.minimum(gaps, cap + 1), minlength=cap + 2)
    return hist

def save_dbscan_data(out_path, eps_range, hist_cap, store):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    arrays = {
        "eps": np.asarray(eps_range, dtype=np.int64),
        "hist_cap": np.array(hist_cap, dtype=np.int64),
        "mask_group": np.array(SAVE_GROUP_TITLE),
    }
    for (scope, state), d in store.items():
        arrays[f"{scope}__{state}__counts"] = np.asarray(d["counts"], dtype=np.int64)
        arrays[f"{scope}__{state}__n0"] = np.array(d["n0"], dtype=np.int64)
        arrays[f"{scope}__{state}__gap_hist"] = np.asarray(d["gap_hist"], dtype=np.int64)
    np.savez_compressed(out_path, **arrays)
    print(f"  [+] Saved DBSCAN data ({len(store)} curves) -> {out_path}")

def build_html_dashboard(species_payload, eps_range, args, out_html_path):
    all_chroms = set()
    for sp_data in species_payload.values():
        all_chroms.update(sp_data["chrom_list"])
    sorted_chroms = sorted(list(all_chroms), key=safe_chrom_sort_key)
    
    eps_list = eps_range.tolist()
    json_data = {
        "max_eps": args.max_eps,
        "eps_range": eps_list,
        "species_data": species_payload
    }
    json_str = json.dumps(json_data)

    n_species = len(species_payload)
    species_names_str = ", ".join([sp["name"] for sp in species_payload.values()])

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{n_species}-Species CpG 1D DBSCAN 12-Way Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e2e8f0;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --blue-soft: #2563eb;
            --red-unm: #dc2626;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 24px;
        }}
        .header-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .header-title {{ font-size: 22px; font-weight: 700; margin: 0 0 8px 0; }}
        .header-subtitle {{ font-size: 14px; color: var(--text-secondary); margin: 0 0 16px 0; }}
        .tab-bar {{ display: flex; gap: 8px; border-bottom: 2px solid var(--border-color); margin-bottom: 20px; flex-wrap: wrap; }}
        .tab-btn {{
            border: none; background: transparent; padding: 10px 20px; font-size: 14px;
            font-weight: 600; color: var(--text-secondary); cursor: pointer;
            border-bottom: 3px solid transparent; transition: all 0.2s ease;
        }}
        .tab-btn.active {{ color: var(--blue-soft); border-bottom-color: var(--blue-soft); background: #eff6ff; border-radius: 6px 6px 0 0; }}
        .controls-row {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px; margin-top: 12px; }}
        .left-controls {{ display: flex; gap: 16px; align-items: center; }}
        .mode-toggle {{ display: inline-flex; background: #f1f5f9; padding: 4px; border-radius: 8px; border: 1px solid var(--border-color); }}
        .mode-btn {{ border: none; background: transparent; padding: 8px 16px; font-size: 13px; font-weight: 600; color: var(--text-secondary); border-radius: 6px; cursor: pointer; }}
        .mode-btn.active {{ background: var(--card-bg); color: var(--text-primary); box-shadow: 0 1px 2px rgba(0,0,0,0.1); }}
        #chrom-select {{ padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border-color); font-weight: 600; background: var(--card-bg); cursor: pointer; outline: none; }}
        .legend-pills {{ display: flex; gap: 16px; font-size: 13px; font-weight: 500; }}
        .pill {{ display: flex; align-items: center; gap: 6px; }}
        .pill-line {{ width: 20px; height: 3px; border-radius: 2px; }}
        .grid-container {{ display: flex; flex-direction: column; gap: 20px; }}
        .row-card {{ background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px; padding: 16px 20px 8px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.03); }}
        .row-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid #f1f5f9; }}
        .row-title {{ font-size: 15px; font-weight: 700; }}
        .row-badge {{ font-size: 12px; background: #f1f5f9; color: var(--text-secondary); padding: 4px 10px; border-radius: 6px; border: 1px solid var(--border-color); }}
        .plots-wrapper {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
        .plot-box {{ width: 100%; height: 280px; }}
    </style>
</head>
<body>

    <div class="header-card">
        <h1 class="header-title">Comparative Mammalian 12-Way CpG DBSCAN Dashboard</h1>
        <div class="header-subtitle">
            Evaluating 1D clustering dynamics across <strong>{species_names_str}</strong> (1–{args.max_eps} bp).
        </div>

        <div class="controls-row">
            <div class="left-controls">
                <select id="chrom-select" onchange="renderGrid()">
                    <option value="pooled">Whole Genome (Pooled Autosomes)</option>
                    {"".join([f'<option value="{c}">{c}</option>' for c in sorted_chroms])}
                </select>
                <div class="mode-toggle">
                    <button class="mode-btn active" id="btn-abs" onclick="setMode('absolute')">Absolute Counts N(E)</button>
                    <button class="mode-btn" id="btn-norm" onclick="setMode('normalized')">Normalized Relative (N / N₀)</button>
                </div>
            </div>
            <div class="legend-pills">
                <div class="pill">
                    <div class="pill-line" style="background: var(--blue-soft);"></div>
                    <span>Soft-masked FASTA (Uppercase CGs)</span>
                </div>
                <div class="pill">
                    <div class="pill-line" style="background: var(--red-unm); border-top: 2px dashed var(--red-unm);"></div>
                    <span>Unmasked FASTA (All CGs)</span>
                </div>
            </div>
        </div>
    </div>

    <div class="tab-bar" id="species-tabs"></div>

    <div class="grid-container" id="dashboard-grid"></div>

    <script>
        const payload = {json_str};
        const speciesKeys = Object.keys(payload.species_data);
        let currentSpecies = speciesKeys[0] || 'human';
        let currentMode = 'absolute';

        function initTabs() {{
            const tabsContainer = document.getElementById('species-tabs');
            tabsContainer.innerHTML = '';
            speciesKeys.forEach((sp, idx) => {{
                const btn = document.createElement('button');
                btn.className = `tab-btn ${{idx === 0 ? 'active' : ''}}`;
                btn.id = `tab-${{sp}}`;
                btn.innerText = payload.species_data[sp].name;
                btn.onclick = () => setSpecies(sp);
                tabsContainer.appendChild(btn);
            }});
        }}

        function setSpecies(sp) {{
            currentSpecies = sp;
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(`tab-${{sp}}`).classList.add('active');
            renderGrid();
        }}

        function setMode(mode) {{
            currentMode = mode;
            document.getElementById('btn-abs').classList.toggle('active', mode === 'absolute');
            document.getElementById('btn-norm').classList.toggle('active', mode === 'normalized');
            renderGrid();
        }}

        function formatNumber(num) {{ return num.toLocaleString(); }}

        function renderGrid() {{
            const container = document.getElementById('dashboard-grid');
            const selChr = document.getElementById('chrom-select').value;
            const isNorm = currentMode === 'normalized';
            
            const spNode = payload.species_data[currentSpecies];
            if (!spNode) return;
            
            const targetData = (selChr === 'pooled') ? spNode.pooled : spNode.by_chrom[selChr];
            
            if (!targetData) {{
                container.innerHTML = `<div style="text-align:center; padding:40px; color:#94a3b8;">Data not available for ${{selChr}} in ${{spNode.name}}</div>`;
                return;
            }}

            container.innerHTML = '';

            targetData.groups.forEach((grp, idx) => {{
                const rowCard = document.createElement('div');
                rowCard.className = 'row-card';

                const rowHeader = document.createElement('div');
                rowHeader.className = 'row-header';
                rowHeader.innerHTML = `
                    <div class="row-title">${{grp.title}}</div>
                    <div class="row-badge">Soft: <strong>${{formatNumber(grp.soft.count)}}</strong> | Unmasked: <strong>${{formatNumber(grp.unmasked.count)}}</strong> CpGs</div>
                `;

                const plotsWrapper = document.createElement('div');
                plotsWrapper.className = 'plots-wrapper';
                const divLeft = document.createElement('div');
                divLeft.id = `plot-left-${{idx}}`;
                divLeft.className = 'plot-box';
                const divRight = document.createElement('div');
                divRight.id = `plot-right-${{idx}}`;
                divRight.className = 'plot-box';
                plotsWrapper.appendChild(divLeft);
                plotsWrapper.appendChild(divRight);

                rowCard.appendChild(rowHeader);
                rowCard.appendChild(plotsWrapper);
                container.appendChild(rowCard);

                const ySoftL = isNorm ? grp.soft.norm_counts : grp.soft.counts;
                const yUnmL = isNorm ? grp.unmasked.norm_counts : grp.unmasked.counts;
                const ySoftR = isNorm ? grp.soft.norm_decay : grp.soft.decay;
                const yUnmR = isNorm ? grp.unmasked.norm_decay : grp.unmasked.decay;

                const traceLeftSoft = {{
                    x: payload.eps_range,
                    y: ySoftL,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Soft-masked',
                    line: {{ color: '#2563eb', width: 2 }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
                }};
                const traceLeftUnm = {{
                    x: payload.eps_range,
                    y: yUnmL,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Unmasked',
                    line: {{ color: '#dc2626', width: 2, dash: 'dash' }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
                }};

                const traceRightSoft = {{
                    x: payload.eps_range,
                    y: ySoftR,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Soft-masked',
                    line: {{ color: '#2563eb', width: 2 }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.2f}}<extra></extra>'
                }};
                const traceRightUnm = {{
                    x: payload.eps_range,
                    y: yUnmR,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Unmasked',
                    line: {{ color: '#dc2626', width: 2, dash: 'dash' }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.2f}}<extra></extra>'
                }};

                const layoutBase = {{
                    margin: {{ l: 55, r: 20, t: 30, b: 40 }},
                    showlegend: false,
                    hovermode: 'x unified',
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                    xaxis: {{ type: 'log', title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}
                }};

                const layoutLeft = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Cluster Decay (N / N₀)' : 'Cluster Count Decay N(E)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{ title: isNorm ? 'N / N₀' : 'Clusters (N)', gridcolor: '#f1f5f9', range: isNorm ? [0, 1.05] : undefined }}
                }};

                const layoutRight = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Velocity (-dN/dE / N₀)' : 'Merging Velocity (-dN/dE)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{ title: isNorm ? 'Merged / N₀' : 'Merged / bp', gridcolor: '#f1f5f9' }}
                }};

                Plotly.newPlot(divLeft, [traceLeftSoft, traceLeftUnm], layoutLeft, {{ responsive: true, displayModeBar: false }});
                Plotly.newPlot(divRight, [traceRightSoft, traceRightUnm], layoutRight, {{ responsive: true, displayModeBar: false }});
            }});
        }}

        initTabs();
        renderGrid();
    </script>
</body>
</html>
"""

    with open(out_html_path, "w") as f:
        f.write(html_content)

    print(f"\nMulti-Species HTML Dashboard successfully generated at:\n  -> {out_html_path}")

def main():
    parser = argparse.ArgumentParser(description="Multi-Species 12-Way CpG DBSCAN Dashboard (Whole Genome + Chroms)")
    parser.add_argument("-s", "--species", nargs="+", choices=list(SPECIES_DEFS.keys()) + ["all"], default=["all"], help="Species to analyze (default: all)")
    parser.add_argument("-o", "--output_dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp (default: 200)")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step in bp (default: 1)")
    parser.add_argument("--hist_cap", type=int, default=2000, help="Max gap length (bp) kept in saved gap histogram (default: 2000)")
    args = parser.parse_args()

    target_species = list(SPECIES_DEFS.keys()) if "all" in args.species else args.species
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)

    feature_groups = [
        {"title": "1. Raw / No BED Mask", "use_cpgi": False, "pad_cpgi": None, "use_repeats": False},
        {"title": "2. Cores Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": False},
        {"title": "3. Repeats Masked", "use_cpgi": False, "pad_cpgi": None, "use_repeats": True},
        {"title": "4. Cores + Repeats Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": True},
        {"title": "5. Cores + Shores (±2kb) + Repeats", "use_cpgi": True, "pad_cpgi": 2000, "use_repeats": True},
        {"title": "6. Cores + Shores + Shelves (±4kb) + Repeats", "use_cpgi": True, "pad_cpgi": 4000, "use_repeats": True},
    ]

    species_payload = {}

    for sp_key in target_species:
        sp_cfg = SPECIES_DEFS[sp_key]
        if not os.path.exists(sp_cfg['fasta']):
            print(f"Skipping {sp_cfg['name']}, FASTA not found at {sp_cfg['fasta']}")
            continue
            
        print(f"\n==========================================")
        print(f" Processing Species: {sp_cfg['name']}")
        print(f"==========================================")

        valid_chroms = get_chrom_or_scaffold_list(sp_cfg['fasta'], sp_cfg["chrom_list"])
        if not valid_chroms:
            print(f"Skipping {sp_cfg['name']}, no valid chromosomes/scaffolds found.")
            continue

        cpgi_db = {}
        repeats_db = {}
        if sp_cfg["cpgi"]:
            for pad in [0, 2000, 4000]:
                cpgi_db[pad] = load_all_bed_intervals(sp_cfg["cpgi"], pad_bp=pad)
        if sp_cfg["repeats"]:
            repeats_db = load_all_bed_intervals(sp_cfg["repeats"], pad_bp=0)

        pooled_counts = {g_idx: {"soft": np.zeros(len(eps_range), dtype=np.int64), "unm": np.zeros(len(eps_range), dtype=np.int64)} for g_idx in range(len(feature_groups))}
        pooled_N0 = {g_idx: {"soft": 0, "unm": 0} for g_idx in range(len(feature_groups))}
        by_chrom_data = {}
        save_store = {}
        pooled_hist = {"soft": np.zeros(args.hist_cap + 2, dtype=np.int64), "unmasked": np.zeros(args.hist_cap + 2, dtype=np.int64)}

        for chrom, seq in stream_fasta_chromosomes(sp_cfg['fasta'], valid_chroms):
            print(f"  - Processing {chrom}...")
            cpg_upper = np.array([m.start() for m in re.finditer(r'CG', seq)], dtype=np.int64)
            cpg_all = np.array([m.start() for m in re.finditer(r'CG', seq.upper())], dtype=np.int64)

            chrom_groups = []
            for g_idx, grp in enumerate(feature_groups):
                row_data = {"title": grp["title"]}
                for is_soft in [True, False]:
                    pos = cpg_upper.copy() if is_soft else cpg_all.copy()
                    
                    intervals = []
                    if grp["use_cpgi"] and sp_cfg["cpgi"]:
                        intervals.extend(cpgi_db[grp["pad_cpgi"]].get(chrom, []))
                    if grp["use_repeats"] and sp_cfg["repeats"]:
                        intervals.extend(repeats_db.get(chrom, []))

                    if intervals:
                        merged = merge_intervals(intervals)
                        pos = mask_positions(pos, merged)

                    N0 = len(pos)
                    counts = compute_sweep(pos, eps_range)
                    decay = compute_decay(counts, eps_range, N0)
                    
                    state_key = "soft" if is_soft else "unmasked"
                    acc_key = "soft" if is_soft else "unm"
                    
                    pooled_counts[g_idx][acc_key] += counts
                    pooled_N0[g_idx][acc_key] += N0

                    if grp["title"] == SAVE_GROUP_TITLE:
                        ghist = gap_histogram(pos, args.hist_cap)
                        save_store[(chrom, state_key)] = {"counts": counts, "n0": N0, "gap_hist": ghist}
                        pooled_hist[state_key] += ghist

                    row_data[state_key] = {
                        "count": N0,
                        "counts": counts.tolist(),
                        "decay": np.round(decay, 2).tolist(),
                        "norm_counts": (counts / max(N0, 1)).tolist(),
                        "norm_decay": (decay / max(N0, 1)).tolist(),
                    }
                chrom_groups.append(row_data)
            
            by_chrom_data[chrom] = {"groups": chrom_groups}
            
        pooled_groups = []
        for g_idx, grp in enumerate(feature_groups):
            row_data = {"title": grp["title"]}
            for is_soft in [True, False]:
                state_key = "soft" if is_soft else "unmasked"
                acc_key = "soft" if is_soft else "unm"
                
                c_pool = pooled_counts[g_idx][acc_key]
                N0_pool = pooled_N0[g_idx][acc_key]
                d_pool = compute_decay(c_pool, eps_range, N0_pool)
                
                row_data[state_key] = {
                    "count": N0_pool,
                    "counts": c_pool.tolist(),
                    "decay": np.round(d_pool, 2).tolist(),
                    "norm_counts": (c_pool / max(N0_pool, 1)).tolist(),
                    "norm_decay": (d_pool / max(N0_pool, 1)).tolist(),
                }
            pooled_groups.append(row_data)

        save_g_idx = next(i for i, g in enumerate(feature_groups) if g["title"] == SAVE_GROUP_TITLE)
        for state_key, acc_key in (("soft", "soft"), ("unmasked", "unm")):
            save_store[("pooled", state_key)] = {
                "counts": pooled_counts[save_g_idx][acc_key],
                "n0": pooled_N0[save_g_idx][acc_key],
                "gap_hist": pooled_hist[state_key],
            }
        save_dbscan_data(os.path.join(args.output_dir, f"dbscan_cores_repeats_masked_{sp_key}.npz"),
                         eps_range, args.hist_cap, save_store)

        species_payload[sp_key] = {
            "name": sp_cfg["name"],
            "chrom_list": valid_chroms,
            "pooled": {"groups": pooled_groups},
            "by_chrom": by_chrom_data
        }

    if not species_payload:
        print("\n[!] No species were processed. Exiting.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    species_tag = "_".join(target_species)
    out_html_path = os.path.join(args.output_dir, f"dbscan_12way_dashboard_{species_tag}.html")
    print("\nBuilding Interactive Multi-Species HTML Dashboard...")
    build_html_dashboard(species_payload, eps_range, args, out_html_path)

if __name__ == "__main__":
    main()