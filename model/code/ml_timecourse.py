"""
Daily max / min water-surface temperature over multi-year runs for selected
40 N test designs (sheet-resolved MultilayerGreenhouseModel), plus
habitability computed separately for each Mars year.

Generic sheets are the scattering-loss sheets used for the 40 N threshold runs
(rules_of_thumb.full_model_stack, loss='scatter'); the cellulose acetate case
uses the sourced material.

Usage:  python ml_timecourse.py                       (3 years, all designs, ~12 min)
        python ml_timecourse.py --years 8 --keys example,ca12 --store 7200
        python ml_timecourse.py --plot [--years 8]    (redraw from saved results)
        python ml_timecourse.py --set cold --years 8 --store 7200   (narrow-gap / rescue set)
Output (suffix '' for 3 years, '_<Y>yr' otherwise; '_cold' is prepended for --set cold):
        outputs/timecourse_lat40<suffix>.npz, outputs/timecourse_lat40<suffix>_summary.csv,
        outputs/timecourse_lat40<suffix>_by_year.csv,
        outputs/fig_timecourse_lat40<suffix>.png (all designs),
        outputs/fig_timecourse_lat40<suffix>_<n>_<key>.png (one per design),
        outputs/fig_H_by_year_lat40<suffix>.png (multi-year runs)
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR, melt_point_from_aw
from multilayer import build_multilayer_model, make_stack, OpticsTable, steady_state
import ml_transient
import rules_of_thumb as R
import ml_lat40 as L

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
LAT = 40.0
DEPTH_NODE = 5          # water node index for the ~5 cm-deep trace (1 cm nodes)
T_MELT_C = melt_point_from_aw(DEFAULT_CONFIG['WATER_ACTIVITY']) - 273.15

# (short name, description, builder kwargs). kind 'generic': N, T1 (uncoated), thick_mm,
# gap_mm, eps_gap.  kind 'material': ml_lat40 material name, N, gap_mm.
DESIGNS = [
    ('example', 'Your example: 3 plain sheets, T1 0.90, 2 mm, 10 mm gaps',
     dict(kind='generic', N=3, T1=0.90, thick_mm=2.0, gap_mm=10, eps_gap=0.9)),
    ('p10_8_092', '8 plain sheets, T1 0.92, 10 mm gaps',
     dict(kind='generic', N=8, T1=0.92, thick_mm=1.0, gap_mm=10, eps_gap=0.9)),
    ('p10_12_090', '12 plain sheets, T1 0.90, 10 mm gaps',
     dict(kind='generic', N=12, T1=0.90, thick_mm=1.0, gap_mm=10, eps_gap=0.9)),
    ('p20_8_088', '8 plain sheets, T1 0.88, 20 mm gaps (near threshold)',
     dict(kind='generic', N=8, T1=0.88, thick_mm=1.0, gap_mm=20, eps_gap=0.9)),
    ('p20_8_092', '8 plain sheets, T1 0.92, 20 mm gaps',
     dict(kind='generic', N=8, T1=0.92, thick_mm=1.0, gap_mm=20, eps_gap=0.9)),
    ('p20_12_092', '12 plain sheets, T1 0.92, 20 mm gaps (overheats)',
     dict(kind='generic', N=12, T1=0.92, thick_mm=1.0, gap_mm=20, eps_gap=0.9)),
    ('le20_4', '4 sheets, low-e face per gap, finished T1 0.76, 20 mm gaps',
     dict(kind='generic', N=4, T1=0.86, thick_mm=1.0, gap_mm=20, eps_gap=0.15)),
    ('le20_6', '6 sheets, low-e face per gap, finished T1 0.81, 20 mm gaps (overheats)',
     dict(kind='generic', N=6, T1=0.92, thick_mm=1.0, gap_mm=20, eps_gap=0.15)),
    ('ca12', 'Cellulose acetate (optical), 200 um, 12 sheets, 20 mm gaps',
     dict(kind='material', material='Cellulose acetate, optical grade', N=12, gap_mm=20)),
]

# Second set (--set cold): designs aimed just on the cold side of the habitable
# band -- narrow (5 / 10 mm) gaps, and ways to rescue low-transmission sheets.
# Extra generic option: outer_T1 for a different (hazy) outermost sheet in front of
# clearer inner sheets.
_g = lambda N, T1, gap, eps_gap=0.9, **kw: dict(kind='generic', N=N, T1=T1, thick_mm=1.0,
                                                gap_mm=gap, eps_gap=eps_gap, **kw)
DESIGNS_COLD = [
    ('p5_10_092', '10 plain sheets, T1 0.92, 5 mm gaps', _g(10, 0.92, 5)),
    ('p5_12_092', '12 plain sheets, T1 0.92, 5 mm gaps', _g(12, 0.92, 5)),
    ('p5_12_090', '12 plain sheets, T1 0.90, 5 mm gaps', _g(12, 0.90, 5)),
    ('p10_6_092', '6 plain sheets, T1 0.92, 10 mm gaps', _g(6, 0.92, 10)),
    ('p10_7_090', '7 plain sheets, T1 0.90, 10 mm gaps', _g(7, 0.90, 10)),
    ('le10_4_092', '4 sheets, low-e face per gap, T1 0.81 finished, 10 mm gaps',
     _g(4, 0.92, 10, 0.15)),
    ('le5_5_092', '5 sheets, low-e face per gap, T1 0.81 finished, 5 mm gaps',
     _g(5, 0.92, 5, 0.15)),
    ('p20_6_080', 'Low-T1, no rescue: 6 plain sheets, T1 0.80, 20 mm gaps', _g(6, 0.80, 20)),
    ('le20_3_080', 'Low-T1 + low-e: 3 sheets, T1 0.80 bare (0.70 finished), 20 mm gaps',
     _g(3, 0.80, 20, 0.15)),
    ('le20_3_085', 'Low-T1 + low-e: 3 sheets, T1 0.85 bare (0.75 finished), 20 mm gaps',
     _g(3, 0.85, 20, 0.15)),
    ('le50_2_080', 'Low-T1 + low-e + wide gap: 2 sheets, T1 0.80 bare, one 50 mm gap',
     _g(2, 0.80, 50, 0.15)),
    ('hyb7_070', 'Hazy outer panel T1 0.70 + 6 clear sheets T1 0.92, 20 mm plain gaps',
     _g(7, 0.92, 20, outer_T1=0.70)),
    ('hyb8_075', 'Hazy outer panel T1 0.75 + 7 clear sheets T1 0.92, 20 mm plain gaps',
     _g(8, 0.92, 20, outer_T1=0.75)),
]
# Third set (--set condense): water condenses on the inner sheet and drains back
# (multilayer.inner_latent_flux), for key designs and with one extra sheet.
_c = lambda spec, **kw: dict(spec, condense=True, **kw)
_by_key = {k: s for k, _, s in DESIGNS + DESIGNS_COLD}
DESIGNS_CONDENSE = [
    ('c_p20_8_088', 'Condensing: 8 plain sheets, T1 0.88, 20 mm gaps', _c(_by_key['p20_8_088'])),
    ('c_p20_9_088', 'Condensing: 9 plain sheets, T1 0.88, 20 mm gaps', _c(_by_key['p20_8_088'], N=9)),
    ('c_p20_8_092', 'Condensing: 8 plain sheets, T1 0.92, 20 mm gaps', _c(_by_key['p20_8_092'])),
    ('c_p5_12_092', 'Condensing: 12 plain sheets, T1 0.92, 5 mm gaps', _c(_by_key['p5_12_092'])),
    ('c_p5_13_092', 'Condensing: 13 plain sheets, T1 0.92, 5 mm gaps', _c(_by_key['p5_12_092'], N=13)),
    ('c_hyb8_075', 'Condensing: hazy outer T1 0.75 + 7 clear T1 0.92, 20 mm gaps', _c(_by_key['hyb8_075'])),
    ('c_hyb9_075', 'Condensing: hazy outer T1 0.75 + 8 clear T1 0.92, 20 mm gaps', _c(_by_key['hyb8_075'], N=9)),
    ('c_le20_3_085', 'Condensing: 3 low-e sheets, T1 0.85 bare, 20 mm gaps', _c(_by_key['le20_3_085'])),
    ('c_le20_4_085', 'Condensing: 4 low-e sheets, T1 0.85 bare, 20 mm gaps', _c(_by_key['le20_3_085'], N=4)),
]
DESIGN_SETS = {'base': ('', DESIGNS), 'cold': ('_cold', DESIGNS_COLD),
               'condense': ('_condense', DESIGNS_CONDENSE)}


def build_stack(spec):
    if spec['kind'] == 'generic':
        args = (spec['N'], spec['T1'], spec['thick_mm'], spec['gap_mm'])
        st = R.full_model_stack(*args, eps_gap=spec['eps_gap'], loss='scatter')
        if 'outer_T1' in spec:
            outer = R.full_model_stack(spec['N'], spec['outer_T1'], *args[2:],
                                       eps_gap=spec['eps_gap'], loss='scatter')
            st.sheets[0] = outer.sheets[0]
        return st
    return make_stack(spec['N'], gap=spec['gap_mm']/1e3, eps_outer=0.9, **L.MATERIALS[spec['material']])


def daily_stats(t_sol, T):
    day = np.floor(t_sol).astype(int)
    n = day.max() + 1
    out = {}
    for name, f in (('min', np.minimum), ('max', np.maximum)):
        a = np.full(n, np.inf if name == 'min' else -np.inf)
        f.at(a, day, T)
        out[name] = a
    s = np.bincount(day, weights=T, minlength=n)
    c = np.bincount(day, minlength=n)
    out['mean'] = s / np.maximum(c, 1)
    return np.arange(n) + 0.5, out


def yearly_stats(t_sol, T_C):
    """Habitability and temperature statistics for each whole Mars year."""
    rows = []
    n_years = int(t_sol.max() // SOL_PER_MARS_YEAR)
    spans = [(y*SOL_PER_MARS_YEAR, (y + 1)*SOL_PER_MARS_YEAR) for y in range(n_years)] \
        or [(0.0, np.inf)]                  # short test runs: one partial "year"
    for y, (t0, t1) in enumerate(spans):
        sel = (t_sol >= t0) & (t_sol < t1)
        T = T_C[sel]
        rows.append(dict(year=y + 1, H=float(np.mean((T >= 4) & (T <= 40))),
                         frac_below_melt=float(np.mean(T < T_MELT_C)),
                         frac_above_40C=float(np.mean(T > 40)),
                         T_mean_C=float(T.mean()), T_min_C=float(T.min()), T_max_C=float(T.max())))
    return rows


def run_one(args):
    key, desc, spec, n_sols, store_s = args
    st = build_stack(spec)
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=LAT), st, angle_dependent=True,
                               condense_inner=spec.get('condense', False))
    m.run(n_sols=n_sols, dt=ml_transient.DT, store_interval=store_s)
    i_top, i_deep = m.iwater_nodes[0], m.iwater_nodes[DEPTH_NODE]
    T_top = m.T_store[:, i_top] - 273.15
    sols, top = daily_stats(m.time_store, T_top)
    _, deep = daily_stats(m.time_store, m.T_store[:, i_deep] - 273.15)
    years = yearly_stats(m.time_store, T_top)
    y3 = years[2] if len(years) >= 3 else years[-1]
    summ = dict(key=key, design=desc, tau_normal=OpticsTable(st).T_normal,
                latent_W_m2=m.q_latent_sum/max(m.time_store[-1], 1e-9)/88775.244,
                G_eq=steady_state(st, **R.SS_REF[40]).G_eq, **{k: v for k, v in y3.items() if k != 'year'})
    for r in years:
        r.update(key=key)
    arrays = {f'{key}_sol': sols, f'{key}_min': top['min'], f'{key}_max': top['max'],
              f'{key}_mean': top['mean'], f'{key}_deep_mean': deep['mean'],
              f'{key}_deep_min': deep['min'], f'{key}_deep_max': deep['max']}
    return summ, years, arrays


def run_all(designs, years, store_s, suffix):
    n_sols = int(round(years*SOL_PER_MARS_YEAR)) + 1
    jobs = [(k, d, s, n_sols, store_s) for k, d, s in designs]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('ML_WORKERS', 9))) as ex:
        res = list(ex.map(run_one, jobs))
    summary = pd.DataFrame([r[0] for r in res])
    by_year = pd.DataFrame([row for r in res for row in r[1]])
    arrays = {}
    for r in res:
        arrays.update(r[2])
    np.savez_compressed(OUT / f'timecourse_lat40{suffix}.npz', **arrays)
    summary.to_csv(OUT / f'timecourse_lat40{suffix}_summary.csv', index=False)
    by_year.to_csv(OUT / f'timecourse_lat40{suffix}_by_year.csv', index=False)
    return summary, by_year, arrays


def _panel(ax, key, desc, a, s, years, show_legend=False, num=None):
    sol = a[f'{key}_sol']
    ax.axhspan(4, 40, color='C2', alpha=0.10, lw=0)
    for k in range(1, years):
        ax.axvline(k*SOL_PER_MARS_YEAR, color='0.6', lw=0.7, ls=':')
    ax.axvspan(2*SOL_PER_MARS_YEAR, 3*SOL_PER_MARS_YEAR, color='0.85', alpha=0.35, lw=0)
    ax.fill_between(sol, a[f'{key}_min'], a[f'{key}_max'], color='C0', alpha=0.45, lw=0,
                    label='surface water, daily min-max')
    ax.plot(sol, a[f'{key}_deep_mean'], color='C1', lw=0.9, label='5 cm deep, daily mean')
    ax.axhline(T_MELT_C, color='C9', lw=0.9, ls='--', label=f'brine freezing point ({T_MELT_C:.1f} C)')
    ax.axhline(4, color='C2', lw=0.6)
    ax.axhline(40, color='C3', lw=0.6)
    ax.set_xlim(0, years*SOL_PER_MARS_YEAR)
    ax.set_title(f'{str(num) + ". " if num else ""}{desc}\nyear 3: {s.H:.0%} at 4-40 C, {s.frac_below_melt:.0%} below freezing, '
                 f'{s.frac_above_40C:.0%} above 40 C   (tau {s.tau_normal:.2f}, G {s.G_eq:.2f})',
                 fontsize=8.5)
    ax.grid(alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7, loc='upper left')


def plot(designs, summary, by_year, arrays, years, suffix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    allv = np.concatenate([arrays[f'{k}_{x}'] for k, _, _ in designs for x in ('min', 'max')])
    ylim = (max(-80, np.floor(allv.min()/10)*10), np.ceil(allv.max()/10)*10 + 5)
    srows = summary.set_index('key')
    xlab = 'Sol (dotted lines: year boundaries; grey: year 3, the year Memo 1.2 measures)'

    n = len(designs)
    ncol = 3 if years <= 3 or n > 8 else 2
    nrow = int(np.ceil(n/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(17 if ncol == 3 else 16, 4*nrow),
                             sharex=True, sharey=True, squeeze=False)
    for i, (ax, (key, desc, _)) in enumerate(zip(axes.flat, designs), 1):
        _panel(ax, key, desc, arrays, srows.loc[key], years, show_legend=(i == 1), num=i)
        ax.set_ylim(*ylim)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlab)
    for ax in axes[:, 0]:
        ax.set_ylabel('Temperature [C]')
    fig.suptitle(f'40 N, sheet-resolved runs: water temperature over {years} Mars years '
                 '(green band: habitable 4-40 C)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f'fig_timecourse_lat40{suffix}.png', dpi=130)
    plt.close(fig)

    for i, (key, desc, _) in enumerate(designs, 1):
        fig, ax = plt.subplots(figsize=(10 if years <= 3 else 14, 4.6))
        _panel(ax, key, desc, arrays, srows.loc[key], years, show_legend=True, num=i)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlab)
        ax.set_ylabel('Temperature [C]')
        fig.tight_layout()
        fig.savefig(OUT / f'fig_timecourse_lat40{suffix}_{i}_{key}.png', dpi=140)
        plt.close(fig)

    if years > 3:
        n = len(designs)
        leg_rows = int(np.ceil(n/3))
        fig_h = 7.5 + 0.3*leg_rows
        fig, axes = plt.subplots(1, 3, figsize=(22, fig_h), sharex=True)
        ends = [[], [], []]                  # per panel: (y at last year, number, colour)
        for i, (key, desc, _) in enumerate(designs):
            d = by_year[by_year.key == key]
            c = plt.cm.tab20(i % 20) if n > 10 else f'C{i}'
            kw = dict(color=c, ms=5, lw=1.6)
            axes[0].plot(d.year, 100*d.H, 'o-', label=f'{i + 1}.  {desc}', **kw)
            axes[1].plot(d.year, d.T_mean_C, 'o-', **kw)
            axes[2].plot(d.year, 100*d.frac_above_40C, 'o-', **kw)
            axes[2].plot(d.year, 100*d.frac_below_melt, 'x--', **dict(kw, lw=1.1))
            last = d.iloc[-1]
            ends[0].append((100*last.H, i + 1, c))
            ends[1].append((last.T_mean_C, i + 1, c))
            ends[2].append((100*last.frac_below_melt, i + 1, c))
            if last.frac_above_40C > 0.005:
                ends[2].append((100*last.frac_above_40C, i + 1, c))
        for ax, pts in zip(axes, ends):
            ax.axvline(3, color='0.6', lw=0.8, ls=':')
            ax.grid(alpha=0.3)
            ax.set_xticks(range(1, years + 1))
            ax.set_xlim(0.7, years + 1.0)
            ax.set_xlabel('Mars year (dotted: year 3, as in Memo 1.2)', fontsize=11)
            ax.tick_params(labelsize=10)
            _end_labels(ax, pts, years)
        axes[0].set_ylabel('% of year at 4-40 C', fontsize=11)
        axes[1].set_ylabel('Mean water-surface temperature [C]', fontsize=11)
        axes[2].set_ylabel('% of year: above 40 C (solid), below freezing (dashed)', fontsize=11)
        axes[0].set_title('Habitability by year', fontsize=12)
        axes[1].set_title('Annual mean temperature', fontsize=12)
        axes[2].set_title('Too hot / frozen', fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=10, frameon=False)
        fig.tight_layout(rect=(0, (0.2 + 0.28*leg_rows)/fig_h, 1, 1))
        fig.savefig(OUT / f'fig_H_by_year_lat40{suffix}.png', dpi=140)
        plt.close(fig)


def _end_labels(ax, pts, years):
    """Number each line at its last-year end, spreading labels so they don't overlap."""
    if not pts:
        return
    lo, hi = ax.get_ylim()
    gap = 0.038*(hi - lo)
    pts = sorted(pts)
    pos = [y for y, _, _ in pts]
    for _ in range(200):                     # push overlapping neighbours apart
        moved = False
        for j in range(1, len(pos)):
            if pos[j] - pos[j-1] < gap:
                mid = 0.5*(pos[j] + pos[j-1])
                pos[j-1], pos[j] = mid - gap/2, mid + gap/2
                moved = True
        if not moved:
            break
    x0, x1 = years + 0.08, years + 0.45
    for (y, num, c), yl in zip(pts, pos):
        ax.plot([x0, x1 - 0.05], [y, yl], color=c, lw=0.7)
        ax.text(x1, yl, str(num), color=c, fontsize=10, fontweight='bold', va='center')
    ax.set_ylim(min(lo, min(pos) - gap), max(hi, max(pos) + gap))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, default=3)
    ap.add_argument('--keys', default='', help='comma-separated design keys (default: all)')
    ap.add_argument('--store', type=float, default=3600.0, help='record interval [s]')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--set', choices=sorted(DESIGN_SETS), default='base')
    args = ap.parse_args()
    prefix, all_designs = DESIGN_SETS[args.set]
    suffix = prefix + ('' if args.years == 3 else f'_{args.years}yr')
    keys = [k for k in args.keys.split(',') if k]
    designs = [d for d in all_designs if not keys or d[0] in keys]
    if args.plot:
        summary = pd.read_csv(OUT / f'timecourse_lat40{suffix}_summary.csv')
        by_path = OUT / f'timecourse_lat40{suffix}_by_year.csv'
        by_year = pd.read_csv(by_path) if by_path.exists() else pd.DataFrame()
        arrays = dict(np.load(OUT / f'timecourse_lat40{suffix}.npz'))
        designs = [d for d in designs if d[0] in set(summary.key)]
    else:
        summary, by_year, arrays = run_all(designs, args.years, args.store, suffix)
        print(by_year.pivot(index='key', columns='year', values='H').round(2).to_string())
    plot(designs, summary, by_year, arrays, args.years, suffix)


if __name__ == '__main__':
    main()
