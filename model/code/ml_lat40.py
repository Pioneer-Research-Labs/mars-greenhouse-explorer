"""
Where practical multilayer materials land on the habitability scale at 40 N.

Part 1 (fast, needs outputs/base_heatmap_lat40.csv from
`python sweep_base_heatmap.py --lat 40`): for each material x gap spacing x
sheet count, compute tau (normal) and G_eq under 40 N reference conditions,
interpolate habitability H from the 40 N base map, and report the best design.
Part 2 (--transient): sheet-resolved 3-Mars-year runs at 40 N of the best
design per material (20 mm gaps) and per spacing (cellulose acetate), plus an
equivalent-slab check.

Usage:  python ml_lat40.py               (~1 min)
        python ml_lat40.py --transient   (~25 min, run after Part 1)
Output: outputs/lat40_designs.csv, outputs/lat40_best.csv,
        outputs/fig_lat40_map.png, outputs/lat40_transient_results.csv
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from multilayer import make_stack, OpticsTable, steady_state
import ml_transient

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
LAT = 40.0
# 40 N annual means from the GCM files (temperature column 41 N, IR/dust 39 N)
SS_REF = dict(T_ground=277.15, T_amb=205.6, I_sky=31.2)
SHEET = 200e-6

MATERIALS = {
    'Cellulose acetate, optical grade': dict(material='cellulose_acetate_optical', sheet_thickness=SHEET),
    'Cellulose acetate, cast film':     dict(material='cellulose_acetate', sheet_thickness=SHEET),
    'PMMA':                             dict(material='pmma_wallner', sheet_thickness=SHEET),
    'Polycarbonate':                    dict(material='pc_wallner', sheet_thickness=SHEET),
    'PET':                              dict(material='pet_wallner', sheet_thickness=SHEET),
    'Cellulose acetate + AR coating':   dict(material='cellulose_acetate_optical', sheet_thickness=SHEET, ar=True),
}
SPACINGS = [0.005, 0.010, 0.020, 0.050]
# Commercial-style extruded PC multiwall (Memo 1.2's comparison product): fixed 8 mm cells
EXTRUDED = ('Extruded PC multiwall (8 mm cells, ribs)',
            dict(material='polycarbonate', sheet_thickness=0.0005, rib_frac=0.035), 0.008)
N_RANGE = range(2, 21)


def load_map():
    hm = pd.read_csv(OUT / 'base_heatmap_lat40.csv')
    h = hm.pivot(index='tau', columns='G', values='H')
    interp = RegularGridInterpolator((h.columns.values, h.index.values), h.values.T,
                                     bounds_error=False, fill_value=np.nan)
    return h, interp


def designs(interp):
    rows = []
    cases = [(m, kw, gap) for m, kw in MATERIALS.items() for gap in SPACINGS]
    cases.append(EXTRUDED)
    for mat, kw, gap in cases:
        for N in N_RANGE:
            st = make_stack(N, gap=gap, eps_outer=0.9, **kw)
            tau = OpticsTable(st).T_normal
            G = steady_state(st, **SS_REF).G_eq
            H = float(interp([[G, tau]])[0]) if np.isfinite(G) else np.nan
            rows.append(dict(material=mat, gap_mm=1e3*gap, N=N, tau_normal=tau, G_eq=G,
                             H_map=H, mass_kg_m2=st.areal_mass,
                             depth_cm=100*st.total_thickness))
    return pd.DataFrame(rows)


def best_per_case(df):
    d = df.dropna(subset=['H_map'])
    idx = d.groupby(['material', 'gap_mm']).H_map.idxmax()
    return d.loc[idx].sort_values(['material', 'gap_mm']).reset_index(drop=True)


def fig_map(h, df):
    G, tau = h.columns.values, h.index.values
    Ge = np.concatenate([[G[0] - (G[1]-G[0])/2], (G[1:]+G[:-1])/2, [G[-1] + (G[-1]-G[-2])/2]])
    te = np.concatenate([[tau[0] - 0.05], (tau[1:]+tau[:-1])/2, [tau[-1] + 0.05]])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    panels = [
        ('Materials, 20 mm gaps (+ extruded PC)',
         [(m, 20.0) for m in MATERIALS] + [(EXTRUDED[0], 8.0)]),
        ('Cellulose acetate (optical), by gap spacing',
         [('Cellulose acetate, optical grade', 1e3*g) for g in SPACINGS]),
    ]
    colors = ['C0', 'C9', 'C2', 'C7', 'C1', 'C3', 'C5']
    for ax, (title, sel) in zip(axes, panels):
        pc = ax.pcolormesh(Ge, te, h.values, cmap='inferno', vmin=0, vmax=0.7, shading='flat')
        for (mat, gap), c in zip(sel, colors):
            d = df[(df.material == mat) & (df.gap_mm == gap)]
            lab = mat if title.startswith('Materials') else f'{gap:.0f} mm gaps'
            ax.plot(d.G_eq, d.tau_normal, marker='o', ms=3, lw=1.5, color=c, label=lab)
            for _, r in d.iterrows():
                if r.N in (4, 8, 12, 16, 20) and 0.12 < r.G_eq < 1.6:
                    ax.annotate(int(r.N), (r.G_eq, r.tau_normal), fontsize=7, color='w',
                                xytext=(3, 3), textcoords='offset points')
        ax.set_xlim(0.1, 1.6)
        ax.set_ylim(0.25, 0.97)
        ax.set_xlabel('Equivalent slab conductance $G_{eq}$ [W m$^{-2}$ K$^{-1}$]')
        ax.set_title(f'40 N, outer emissivity 0.9: {title}', fontsize=10)
        ax.legend(fontsize=7.5, loc='lower right')
    axes[0].set_ylabel(r'Normal-incidence transmissivity $\tau$ (numbers = sheets)')
    fig.colorbar(pc, ax=axes, label='Fraction of year 3 at 4-40 C, 40 N (base slab model)')
    fig.savefig(OUT / 'fig_lat40_map.png', dpi=150, bbox_inches='tight')


def _dispatch(job):
    kind, args = job
    return ml_transient.run_design(args) if kind == 'ml' else ml_transient.run_slab(args)


def transient():
    best = pd.read_csv(OUT / 'lat40_best.csv')
    opts = dict(cfg=dict(LATITUDE=LAT), ss=SS_REF)
    lookup = dict(MATERIALS)
    lookup[EXTRUDED[0]] = EXTRUDED[1]
    jobs = []
    for _, r in best.iterrows():
        if r.gap_mm == 20.0 or r.material == EXTRUDED[0] or \
                r.material == 'Cellulose acetate, optical grade':
            kw = dict(lookup[r.material], gap=r.gap_mm/1e3)
            jobs.append(('ml', (f'{r.material} | {r.gap_mm:.0f} mm', kw, int(r.N), 0.9, True, opts)))
    r0 = best[(best.material == 'Cellulose acetate, optical grade') & (best.gap_mm == 20.0)].iloc[0]
    kw0 = dict(MATERIALS[r0.material], gap=0.020)
    jobs.append(('slab', (f'{r0.material} | 20 mm', kw0, int(r0.N), 0.9, opts)))
    print(f'{len(jobs)} transient jobs')
    workers = int(os.environ.get('ML_WORKERS', 9))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_dispatch, jobs))
    out = pd.DataFrame([x[0] for x in res])
    out.to_csv(OUT / 'lat40_transient_results.csv', index=False)
    np.savez_compressed(OUT / 'lat40_transient_yr3.npz', **{f'run{i}': x[1] for i, x in enumerate(res)})
    cols = ['kind', 'label', 'N', 'tau_normal', 'G_eq', 'H', 'frac_below_melt',
            'frac_above_40C', 'T_mean_C', 'T_min_C', 'T_max_C']
    print(out[cols].round(3).to_string(index=False))


def main():
    OUT.mkdir(exist_ok=True)
    if '--transient' in sys.argv:
        transient()
        return
    h, interp = load_map()
    print(h.round(2).iloc[::-1])
    df = designs(interp)
    df.to_csv(OUT / 'lat40_designs.csv', index=False)
    best = best_per_case(df)
    best.to_csv(OUT / 'lat40_best.csv', index=False)
    fig_map(h, df)
    print(best.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
