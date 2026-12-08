#!/usr/bin/env python3
"""
TpG version of multi_species_autosomal_12way_dashboard.py

Same 1D-DBSCAN epsilon sweep, but on TpG dinucleotides (forward-strand "TG")
instead of CpGs, and WITHOUT any CpG-island / repeat masking (no BED files used).

Outputs go to a TpG-tagged folder (default: multi_species_all_chr_TpG_local) and
all file names carry "TpG", so previous CpG results are never overwritten.
"""
import os
import sys
import re
import gzip
import json
import argparse
import gc
import numpy as np

# Directory resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
INPUTS_DIR = os.path.join(DBSCAN_DIR, "Inputs")
OUTPUT_DIR = os.path.join(DBSCAN_DIR, "multi_species_all_chr_TpG_local")

SPECIES_DEFS = {
    "human": {
        "name": "Human (GRCh38)",
        "fasta": os.path.join(INPUTS_DIR, "human_autosomes.fa.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 23)]
    },
    "mouse": {
        "name": "Mouse (mm39)",
        "fasta": os.path.join(INPUTS_DIR, "mouse_autosomes.fa.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 20)]
    },
    "macaque": {
        "name": "Macaque (rheMac10)",
        "fasta": os.path.join(INPUTS_DIR, "macaque_autosomes.fa.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 21)]
    },
    "naked_mole_rat": {
        "name": "Naked Mole-Rat (hetGla2)",
        "fasta": os.path.join(INPUTS_DIR, "naked_mole_rat_autosomes.fa.gz"),
        "chrom_list": None  # Dynamically read all scaffolds directly from FASTA
    },
    "pig": {
        "name": "Pig (susScr11)",
        "fasta": os.path.join(INPUTS_DIR, "pig_autosomes.fa.gz"),
        "chrom_list": [f"chr{i}" for i in range(1, 19)]  # Autosomes 1–18
    }
}

GROUP_TITLE = "All TpGs (no masking)"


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


def find_tpg_positions(seq_arr, case_insensitive):
    """0-based start positions of forward-strand 'TG' dinucleotides.

    case_insensitive=False -> only uppercase 'TG' (soft-masked/lowercase bases excluded)
    case_insensitive=True  -> 'TG' regardless of case (equivalent to seq.upper())
    'TG' cannot overlap itself, so this equals re.finditer('TG', ...).
    Vectorised with numpy: TpG is ~5-10x more abundant than CpG, so a Python
    list of match objects would be too slow / memory hungry.
    """
    a = (seq_arr & np.uint8(0xDF)) if case_insensitive else seq_arr
    hits = (a[:-1] == ord('T')) & (a[1:] == ord('G'))
    return np.flatnonzero(hits).astype(np.int64)


def compute_sweep(pos, eps_range):
    """Number of 1D-DBSCAN clusters for each epsilon (pos must be sorted).

    clusters(eps) = n_sites - #gaps <= eps. Computed with a clipped bincount
    (O(n)) instead of sorting all gaps; result is identical.
    """
    n_sites = len(pos)
    if n_sites <= 1:
        return np.full(len(eps_range), n_sites, dtype=np.int64)

    gaps = np.diff(pos)
    cap = int(eps_range[-1])
    binned = np.bincount(np.minimum(gaps, cap + 1), minlength=cap + 2)
    cum = np.cumsum(binned)
    n_bridged = cum[np.asarray(eps_range, dtype=np.int64)]
    return (n_sites - n_bridged).astype(np.int64)


def compute_decay(counts, eps_range, n0):
    step = eps_range[1] - eps_range[0] if len(eps_range) > 1 else eps_range[0]
    prev = np.concatenate(([n0], counts[:-1]))
    return (prev - counts) / step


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
        "mask_group": np.array(GROUP_TITLE),
        "motif": np.array("TpG"),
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
    <title>{n_species}-Species TpG 1D DBSCAN 12-Way Dashboard</title>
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
        <h1 class="header-title">Comparative Mammalian 12-Way TpG DBSCAN Dashboard</h1>
        <div class="header-subtitle">
            Evaluating 1D clustering dynamics of TpG dinucleotides (no island / repeat masking) across <strong>{species_names_str}</strong> (1–{args.max_eps} bp).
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
                    <span>Soft-masked FASTA (Uppercase TGs)</span>
                </div>
                <div class="pill">
                    <div class="pill-line" style="background: var(--red-unm); border-top: 2px dashed var(--red-unm);"></div>
                    <span>Unmasked FASTA (All TGs)</span>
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
                    <div class="row-badge">Soft: <strong>${{formatNumber(grp.soft.count)}}</strong> | Unmasked: <strong>${{formatNumber(grp.unmasked.count)}}</strong> TpGs</div>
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
                    xaxis: {{ type: 'log' , title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}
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

    print(f"\nMulti-Species TpG HTML Dashboard successfully generated at:\n  -> {out_html_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Species 12-Way TpG DBSCAN Dashboard (Whole Genome + Chroms, no masking)")
    parser.add_argument("-s", "--species", nargs="+", choices=list(SPECIES_DEFS.keys()) + ["all"], default=["all"], help="Species to analyze (default: all)")
    parser.add_argument("-o", "--output_dir", default=OUTPUT_DIR, help="Output directory (default: multi_species_all_chr_TpG_local)")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp (default: 200)")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step in bp (default: 1)")
    parser.add_argument("--hist_cap", type=int, default=2000, help="Max gap length (bp) kept in saved gap histogram (default: 2000)")
    args = parser.parse_args()

    target_species = list(SPECIES_DEFS.keys()) if "all" in args.species else args.species
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)

    species_payload = {}

    for sp_key in target_species:
        sp_cfg = SPECIES_DEFS[sp_key]
        if not os.path.exists(sp_cfg['fasta']):
            print(f"Skipping {sp_cfg['name']}, FASTA not found at {sp_cfg['fasta']}")
            continue

        print(f"\n==========================================")
        print(f" Processing Species: {sp_cfg['name']}  [TpG]")
        print(f"==========================================")

        valid_chroms = get_chrom_or_scaffold_list(sp_cfg['fasta'], sp_cfg["chrom_list"])
        if not valid_chroms:
            print(f"Skipping {sp_cfg['name']}, no valid chromosomes/scaffolds found.")
            continue

        pooled_counts = {"soft": np.zeros(len(eps_range), dtype=np.int64), "unmasked": np.zeros(len(eps_range), dtype=np.int64)}
        pooled_N0 = {"soft": 0, "unmasked": 0}
        pooled_hist = {"soft": np.zeros(args.hist_cap + 2, dtype=np.int64), "unmasked": np.zeros(args.hist_cap + 2, dtype=np.int64)}
        by_chrom_data = {}
        save_store = {}

        for chrom, seq in stream_fasta_chromosomes(sp_cfg['fasta'], valid_chroms):
            print(f"  - Processing {chrom}...")
            seq_arr = np.frombuffer(seq.encode('ascii', 'replace'), dtype=np.uint8)
            tpg_by_state = {
                "soft": find_tpg_positions(seq_arr, case_insensitive=False),
                "unmasked": find_tpg_positions(seq_arr, case_insensitive=True),
            }
            del seq, seq_arr

            row_data = {"title": GROUP_TITLE}
            for state_key, pos in tpg_by_state.items():
                N0 = len(pos)
                counts = compute_sweep(pos, eps_range)
                decay = compute_decay(counts, eps_range, N0)
                ghist = gap_histogram(pos, args.hist_cap)

                pooled_counts[state_key] += counts
                pooled_N0[state_key] += N0
                pooled_hist[state_key] += ghist
                save_store[(chrom, state_key)] = {"counts": counts, "n0": N0, "gap_hist": ghist}

                row_data[state_key] = {
                    "count": N0,
                    "counts": counts.tolist(),
                    "decay": np.round(decay, 2).tolist(),
                    "norm_counts": (counts / max(N0, 1)).tolist(),
                    "norm_decay": (decay / max(N0, 1)).tolist(),
                }
            by_chrom_data[chrom] = {"groups": [row_data]}
            del tpg_by_state
            gc.collect()

        pooled_row = {"title": GROUP_TITLE}
        for state_key in ("soft", "unmasked"):
            c_pool = pooled_counts[state_key]
            N0_pool = pooled_N0[state_key]
            d_pool = compute_decay(c_pool, eps_range, N0_pool)
            pooled_row[state_key] = {
                "count": N0_pool,
                "counts": c_pool.tolist(),
                "decay": np.round(d_pool, 2).tolist(),
                "norm_counts": (c_pool / max(N0_pool, 1)).tolist(),
                "norm_decay": (d_pool / max(N0_pool, 1)).tolist(),
            }
            save_store[("pooled", state_key)] = {
                "counts": c_pool,
                "n0": N0_pool,
                "gap_hist": pooled_hist[state_key],
            }

        save_dbscan_data(os.path.join(args.output_dir, f"dbscan_TpG_unmasked_{sp_key}.npz"),
                         eps_range, args.hist_cap, save_store)

        species_payload[sp_key] = {
            "name": sp_cfg["name"],
            "chrom_list": valid_chroms,
            "pooled": {"groups": [pooled_row]},
            "by_chrom": by_chrom_data
        }

    if not species_payload:
        print("\n[!] No species were processed. Exiting.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    species_tag = "_".join(target_species)
    out_html_path = os.path.join(args.output_dir, f"dbscan_TpG_12way_dashboard_log_{species_tag}.html")
    print("\nBuilding Interactive Multi-Species TpG HTML Dashboard...")
    build_html_dashboard(species_payload, eps_range, args, out_html_path)


if __name__ == "__main__":
    main()
