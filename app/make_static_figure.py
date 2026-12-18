"""
Static images of the explorer for the blog post (notes/DECISIONS.md W25, W29): the default
view of the page (plain covers, no low-e), labelled presets. Reads app/mockup/data.json;
same interpolation as the page (bilinear in tau and log tau/G between slab runs).

Writes app/figures/explorer_map.png (map only, 1600 px wide) and
app/figures/explorer_figure.png (map plus the four-year internal temperature of SHOW, ringed on
the map, as the page's right-hand chart).
Usage: python make_static_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap              # noqa: E402

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'mockup' / 'data.json').read_text())
OUT = HERE / 'figures' / 'explorer_map.png'
OUT2 = HERE / 'figures' / 'explorer_figure.png'
OUT3 = HERE / 'figures' / 'explorer_figure_clean.png'               # for the post (W44): axes and 3 labels only
CLEAN = ('silica_aerogel', 'pioneer_cellulose_aerogel', 'ca_sheets')
SHOW = 'silica_aerogel'                                             # preset for the chart, at its default
EPS = '0.9'                                                         # plain covers (page default)
GMIN, GMAX, GOFF = 0.1, 30.0, 44.0                                  # as the page; GOFF: "none" covers, just off the axis
INK, MUTED, BG = '#1f2328', '#5b636b', '#fbfaf7'
# one scale for both panels, as the page (W39): 0 frozen (blue) - 1 liquid all year (green) - 2 too hot (red)
SCALE = LinearSegmentedColormap.from_list('condition', [(0, '#e4ebf2'), (0.2, '#b4d9be'), (0.5, '#55a065'),
                                                        (0.75, '#e0a83a'), (1, '#b23c22')])
HOT_FULL = 0.20
LIQ_FULL = 0.60                                                     # full green from 60 % of the year liquid (W40)


def condition(liq, hot):
    """0-2: liquid share over 60 % (capped at 1) plus share of year 3 above 45 C over 20 % (capped at 1)."""
    return np.clip(np.asarray(liq) / LIQ_FULL, 0, 1) + np.clip(np.asarray(hot) / HOT_FULL, 0, 1)


def temp_condition(T):
    """The same scale against temperature (right panel), as the page."""
    return np.interp(T, [-25, D['t_liquid'], 15, 45, 60], [0, 0.5, 1, 1.5, 2])
LABELS = {  # preset id -> offset of its label in points; text and position from data.json
    'silica_aerogel': (12, 8), 'pioneer_cellulose_aerogel': (10, 0), 'silanized_cellulose_aerogel': (10, 4),
    'ca_sheets': (10, 10), 'fur': (10, 2), 'rhubarb': (-9, 11), 'glass': (10, -11),
    'open': (-9, 0),
}
NAMES = {'open': 'No cover', 'fur': 'Polar bear fur'}


def grid_field(key):
    a = np.array([[np.nan if v is None else v for v in row] for row in D['grid'][key][EPS]], float)
    return a


def interp(F, tau, G):
    """Bilinear in (tau, log tau/G), as the page; nan where a corner has no run."""
    taus, lrs = np.array(D['grid']['tau']), np.log(D['grid']['r'])
    lr = np.log(tau / G)
    i = np.clip(np.searchsorted(taus, tau) - 1, 0, len(taus) - 2)
    j = np.clip(np.searchsorted(lrs, lr) - 1, 0, len(lrs) - 2)
    ft = (tau - taus[i]) / (taus[i + 1] - taus[i])
    fr = (lr - lrs[j]) / (lrs[j + 1] - lrs[j])
    v = ((1 - ft) * ((1 - fr) * F[i, j] + fr * F[i, j + 1]) + ft * ((1 - fr) * F[i + 1, j] + fr * F[i + 1, j + 1]))
    bad = (tau < taus[0]) | (lr < lrs[0]) | (lr > lrs[-1]) | (G < GMIN) | (G > GMAX)
    return np.where(bad, np.nan, v)


def unit(m, v):
    u = m.get('unit', 'mm') if 'thick' in m else 'sheets'
    return f'{v} mm' if u == 'mm' else f"{v} {u[:-1] if v == 1 else u}"


def preset_points():
    """id -> (tau, G, group, label, summary) at each preset's default setting, plain covers."""
    pts = {}
    for m in D['materials']:
        if 'thick' in m:
            t = next(q for q in m['thick'] if q['L'] == m['L0'])
            pts[m['id']] = (t['tau'], t['G'], m['group'], f"{m['label']}, {unit(m, m['L0'])}", t['runs'][EPS]['summary'])
        elif 'stack' in m:
            p = next(q for q in D['panels'] if q['T1'] == m['stack']['T1'] and q['N'] == m['L0'] and q['lowe'] == 0)
            pts[m['id']] = (p['tau'], p['G'], m['group'], f"{m['label']}, {unit(m, m['L0'])}", p['summary'])
        else:
            pts[m['id']] = (m['tau'], m['G'], m['group'], NAMES.get(m['id'], m['label']), m['runs']['fixed']['summary'])
    return pts


def outcome(s):
    """A cover's own result on the map's scale."""
    if s['boils']:
        return '#b3ab9d'
    return SCALE(float(condition(s['liquid_time'], s['hot_time'])) / 2)[:3]


def draw_map(fig, ax, ring=None, clean=False):
    lg = np.linspace(np.log(GMIN), np.log(GMAX), 700)                # map range only: no sawtooth edges
    G, tau = np.meshgrid(np.exp(lg), np.linspace(0.02, 1.0, 500))
    liq = 100 * interp(grid_field('liquid'), tau, G)
    spell = interp(grid_field('spell'), tau, G)
    boil = interp(grid_field('tmax'), tau, G) >= D['boil']
    hot = interp(grid_field('hot'), tau, G)                        # share of year 3 above 45 C

    ax.set_facecolor('#f6f3ee')
    cond = np.where(boil | ~np.isfinite(liq), np.nan, condition(np.nan_to_num(liq) / 100, np.nan_to_num(hot)))
    im = ax.pcolormesh(G, tau, cond, cmap=SCALE, vmin=0, vmax=2, shading='auto', rasterized=True)
    rgba = SCALE(np.nan_to_num(cond) / 2)
    rgba[~np.isfinite(cond)] = 0
    im.set_array(None)
    im.set_facecolor(rgba.reshape(-1, 4))
    ax.contourf(G, tau, np.where(boil & np.isfinite(liq), 1.0, np.nan), levels=[0.5, 1.5], colors='none',
                hatches=['////'])
    ax.contourf(G, tau, np.where(boil & np.isfinite(liq), 1.0, np.nan), levels=[0.5, 1.5], colors=['#cfc9be'],
                alpha=0.6)
    if not clean:
        ok = np.where(boil, np.nan, spell)
        ax.contour(G, tau, ok, levels=[100], colors=INK, linestyles='--', linewidths=1.3)

    pts = preset_points()
    for mid, (t, g, grp, text, summ) in pts.items():
        if mid not in LABELS or (clean and mid not in CLEAN):   # other sheet stacks: page only
            continue
        x = GOFF if g is None or g > GMAX else g
        kw = dict(s=60, zorder=5, linewidths=1.5, facecolors=[outcome(summ)], edgecolors=INK, clip_on=False)
        ax.scatter([x], [t], marker={'abiological': 's', 'reference': '^'}.get(grp, 'o'), **kw)
        if True:
            dx, dy = LABELS[mid]
            ax.annotate(text, (x, t), xytext=(dx, dy), textcoords='offset points', fontsize=9.5, color=INK, annotation_clip=False,
                        ha='left' if dx > 0 else 'right', va='center', zorder=6,
                        bbox=dict(boxstyle='round,pad=0.15', fc=BG, ec='none', alpha=0.75))

    ax.set_xscale('log')
    ax.set_xlim(GMIN, GMAX)
    ax.set_ylim(0, 1.02)
    ticks = [0.1, 0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{v:g}' for v in ticks])
    if not clean:
        ax.annotate('none', (GOFF, 0), xycoords=('data', 'axes fraction'), xytext=(0, -14), textcoords='offset points',
                    ha='center', va='top', fontsize=11, color=MUTED, annotation_clip=False)
    ax.minorticks_off()
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f'{int(v * 100)}%' for v in np.arange(0, 1.01, 0.2)])
    ax.set_xlabel('Heat loss, G (W/m²K, log scale)', fontsize=13, fontweight='bold', labelpad=6)
    ax.set_ylabel('% Light Through, τ', fontsize=13, fontweight='bold')
    for xa, text, ha in (() if clean else ((0, '← more insulation', 'left'), (1, 'less insulation →', 'right'))):
        ax.annotate(text, (xa, 0), xycoords='axes fraction', xytext=(0, -40), textcoords='offset points',
                    ha=ha, va='top', fontsize=9.5, color=MUTED)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.12, ticks=[0, 1, 2])
    cb.ax.set_yticklabels(['frozen', 'mostly\nliquid', 'too hot'], fontsize=11)
    cb.outline.set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], ls='--', color=INK, label='100 days in a row with liquid water'),
               Patch(facecolor='#e2ddd3', edgecolor='#6b6459', hatch='////', lw=0, label='Water boils')]
    if not clean:
        ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.97, 0.03), frameon=True, framealpha=0.85, facecolor=BG, edgecolor='none', fontsize=9.5)
    if ring:
        t, g = preset_points()[ring][:2]
        ax.scatter([g], [t], s=330, facecolors='none', edgecolors=INK, linewidths=1.8, zorder=7)



def show_series():
    m = next(q for q in D['materials'] if q['id'] == SHOW)
    t = next(q for q in m['thick'] if q['L'] == m['L0']) if 'thick' in m else m
    return m, t['runs'][EPS] if 'thick' in m else t['runs']['fixed']


def draw_temp(ax, clean=False):
    """The page's right-hand chart: 5-sol bins, band = lowest daily low to highest daily high, line = mean."""
    m, run = show_series()
    S, s = run['series'], run['summary']
    n, step, Y = len(S['mean']), D['bin_sols'], D['sols_per_year']
    x = np.arange(n) * step / Y                                     # Mars years
    LO, HI = -90, 110
    ax.set_facecolor(BG)
    ys = np.linspace(LO, HI, 400)                                    # the map's scale against temperature
    band = SCALE(temp_condition(ys) / 2)[:, None, :]
    band[..., 3] = 0.34
    ax.imshow(band, extent=(0, n * step / Y, LO, HI), origin='lower', aspect='auto', zorder=0)
    ax.fill_between(x, S['min'], S['max'], color=INK, alpha=0.18, lw=0, label='daily low to high')
    ax.plot(x, S['mean'], color=INK, lw=1.2, label='daily mean')
    for yr in range(1, 4):
        ax.axvline(yr, color='#e2ded6', lw=0.8, zorder=0)
    ax.axhline(0, color='#cfc9be', lw=1)
    kw = dict(ha='right', fontsize=9.5, color=INK, alpha=0.75, transform=ax.get_yaxis_transform())
    if not clean:
        ax.text(0.99, -48, 'Mostly frozen', **kw)
        ax.text(0.99, 78, 'Too warm for photosynthesis', **kw)
    ax.set_xlim(0, n * step / Y)
    ax.set_ylim(LO, HI)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax.set_xticklabels(['Year 1', 'Year 2', 'Year 3', 'Year 4'])
    ax.tick_params(axis='x', length=0)
    ax.set_yticks([-80, -40, 0, 40, 80])
    ax.set_yticklabels([f'{v}°' for v in (-80, -40, 0, 40, 80)])
    ax.set_xlabel('Mars years (one = 687 Earth days)', fontsize=13, fontweight='bold', labelpad=6)
    ax.set_ylabel('Internal temperature, °C', fontsize=13, fontweight='bold')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    if clean:
        return
    ax.legend(loc='lower right', frameon=False, fontsize=9.5, ncol=2)
    lab = f"{m['label']}, {unit(m, m['L0'])}" if 'thick' in m else m['label']
    ax.set_title(f"Internal temperature: {lab}", fontsize=15, fontweight='bold', loc='left', color=INK)
    ax.text(0.0, -0.2, f"Year 3: mean {s['mean']:+.0f} °C, liquid water {100 * s['liquid_time']:.0f} % of the year, "
            f"longest liquid spell {s['spell']} sols", transform=ax.transAxes, fontsize=9.5, color=MUTED)


def footer(fig, text):
    fig.text(0.01, 0.035, text, fontsize=8.5, color=MUTED)
    fig.text(0.01, 0.008, 'Explore: pioneer-research-labs.github.io/mars-greenhouse-explorer', fontsize=8.5, color=MUTED)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
    OUT.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=200, facecolor=BG)                 # map only
    draw_map(fig, ax)
    footer(fig, 'Ice-rich regolith at 40°N on Mars, third model year, covers without low-e coating.')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT, facecolor=BG)
    plt.close(fig)
    print('wrote', OUT)

    fig, (ax, at) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160, facecolor=BG,       # map + chart
                                 gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.33))
    draw_map(fig, ax, ring=SHOW)
    ax.set_title('Light through vs heat loss', fontsize=15, fontweight='bold', loc='left', color=INK)
    draw_temp(at)
    footer(fig, 'Ice-rich regolith at 40°N on Mars, covers without low-e coating. Map: third model year. '
           'Circled cover: its internal temperature over four model years.')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.2)
    fig.savefig(OUT2, facecolor=BG)
    plt.close(fig)
    print('wrote', OUT2)

    fig, (ax, at) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=160, facecolor=BG,       # clean, for the post
                                 gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.33))
    draw_map(fig, ax, ring=SHOW, clean=True)
    draw_temp(at, clean=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.97, bottom=0.12)
    fig.savefig(OUT3, facecolor=BG)
    plt.close(fig)
    print('wrote', OUT3)


if __name__ == '__main__':
    main()
