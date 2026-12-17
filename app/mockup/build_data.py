"""
Round-7 mockup data (notes/DECISIONS.md W13, W19-W21): writes app/mockup/data.json and the
binary trace files. No NPP: everything is liquid water. v3 runs (W15-W18).

Liquid (W21, Devon 2026-12-14): the top pond node is "liquid" when at least half of its
water is liquid on the DMM brine curve (ml_brine.f_eq >= 0.5, T >= -3.4 C; slush counts).
Boiling: a run "boils" if the pond reaches 100 C at any time in the four years; boiling
cells are greyed out on the map and left out of the threshold line.

  data.json
    grid       per outer emissivity, on (tau rows, tau/G columns), interpolated in the page (W14):
               liquid  share of year-3 samples (20 min) that are liquid (map shading)
               spell   longest run of whole year-3 sols whose minimum stays liquid; dashed line 100
               hot     share of year-3 samples above 45 C (map turns red from 10 %, W28)
               mean, min, max  year-3 pond temperature (C); tmax  4-year maximum (C)
    panels     sheet-stack runs (precompute/runs/panel_*): T1, N, low-e, map position, summary
    materials  presets: map position, group, source, summary, binned trace
    photos     bin -> photo file and credit (W13 picks)
  slab_<eps>.txt  base64 of little-endian int16, 0.1 K, (cell, [mean, min, max], 5-sol bins); cell = grid.cell[tau][tau/G]
                  (null where there is no run; same cells for both emissivities)
  panels.txt      base64 of little-endian int16, 0.1 K, (panel, [mean, min, max], 5-sol bins), in data.json order
Bins: mean of the sol means, lowest sol minimum, highest sol maximum over each 5 sols.
"""
import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / 'precompute'
sys.path.insert(0, str(ROOT / 'model' / 'code'))
sys.path.insert(0, str(PRE))
import run_grid as RG                                       # noqa: E402
from earth_bins import earth_bin, BINS, WHERE, CLIMATE      # noqa: E402
from greenhouse_model import SOL_PER_MARS_YEAR as Y         # noqa: E402
from ml_brine import f_eq                                   # noqa: E402

OUT = Path(__file__).resolve().parent
Y3 = np.arange(int(2*Y), int(3*Y))
T_LIQ = brentq(lambda T: f_eq(T) - 0.5, 250.0, 273.15) - 273.15     # C, half liquid (-3.4)
BOIL = 100.0                                                        # C
BIN = 5                                                             # sols per trace point


def liquid_time(z):
    """Share of year-3 time the top pond node is at least half liquid."""
    T, t = z['T_top_cK']/100, z['t_sol']
    s = (t >= Y3[0]) & (t < Y3[-1] + 1)
    return float((T[s] >= T_LIQ).mean())


HOT = 45.0                                                          # C, "too hot" (W28)


def hot_time(z):
    """Share of year-3 time the top pond node is above 45 C."""
    T, t = z['T_top_cK']/100, z['t_sol']
    s = (t >= Y3[0]) & (t < Y3[-1] + 1)
    return float((T[s] > HOT).mean())


def liquid_spell(z):
    """Longest run of consecutive year-3 sols whose minimum stays at least half liquid (sols)."""
    best = cur = 0
    for ok in z['sol_min'][Y3] >= T_LIQ:
        cur = cur + 1 if ok else 0
        best = max(best, cur)
    return best


def months(z):
    """Warmest and coldest 'month' of year 3 (twelfths of the Mars year), mean pond temperature, C."""
    m = [float(c.mean()) for c in np.array_split(z['sol_mean'][Y3], 12)]
    return max(m), min(m)


def summary(z):
    mean, mx = float(z['sol_mean'][Y3].mean()), float(z['sol_max'][Y3].max())
    lt, tmax, sp, ht = liquid_time(z), float(z['sol_max'].max()), liquid_spell(z), hot_time(z)
    warm, cold = months(z)
    return dict(mean=round(mean, 1), min=round(float(z['sol_min'][Y3].min()), 1), max=round(mx, 1),
                tmax=round(tmax, 1), boils=tmax >= BOIL, liquid_time=round(lt, 3), spell=sp,
                hot_time=round(ht, 3), warm=round(warm, 1), cold=round(cold, 1),
                bin=earth_bin(mean, warm, cold, mx, lt, ht), clipped=bool(z['trace_clipped']) if 'trace_clipped' in z else False)


def binned(z):
    """(3, nbins) mean / min / max per 5-sol bin."""
    n = len(z['sol_mean']) // BIN * BIN
    m, lo, hi = (z[k][:n].reshape(-1, BIN) for k in ('sol_mean', 'sol_min', 'sol_max'))
    return np.stack([m.mean(1), lo.min(1), hi.max(1)])


def to_i16(a):
    return np.clip(np.round(a*10), -32767, 32767).astype('<i2')


def write_b64(name, a):
    """Traces as base64 text: the artifact host serves no binary types (round 7)."""
    (OUT / name).write_text(base64.b64encode(a.astype('<i2').tobytes()).decode())


def run(path):
    return np.load(PRE / path)


# ---- slab grid ----------------------------------------------------------------------
taus = [float(t) for t in np.sort(RG.SLAB_TAU)]
rs = [float(r) for r in np.sort(RG.SLAB_R)]
FIELDS = ('liquid', 'spell', 'hot', 'mean', 'min', 'max', 'tmax', 'warm', 'cold')
grid = dict(tau=taus, r=rs, **{f: {} for f in FIELDS})
NB = None
for eps in (0.9, 0.1):
    F = {f: [] for f in FIELDS}
    traces, cell = [], []
    for i, t in enumerate(taus):
        rows = {f: [] for f in FIELDS}
        crow = []
        for j, r in enumerate(rs):
            G = t/r
            f = PRE / 'runs' / f'slab_{t:.2f}_{G:.5g}_{eps:g}.npz'
            z = np.load(f) if RG.G_RANGE[0] <= G <= RG.G_RANGE[1] and f.exists() else None
            if z is None:
                for k in FIELDS:
                    rows[k].append(None)
                crow.append(None)
                continue
            s, b = summary(z), binned(z)
            NB = b.shape[1]
            crow.append(len(traces))
            traces.append(to_i16(b))
            rows['liquid'].append(s['liquid_time'])
            rows['hot'].append(s['hot_time'])
            for k in ('spell', 'mean', 'min', 'max', 'tmax', 'warm', 'cold'):
                rows[k].append(s[k])
        for k in FIELDS:
            F[k].append(rows[k])
        cell.append(crow)
    for k in FIELDS:
        grid[k][f'{eps:g}'] = F[k]
    grid['cell'] = cell
    write_b64(f'slab_{eps:g}.txt', np.stack(traces))

# ---- sheet stacks (panel lattice, TASK.md round 2) -------------------------------------
panels, ptr = [], []
for lowe in (0, 1):
    for T1 in RG.PANEL_T1:
        for N in RG.PANEL_N[lowe]:
            z = run(f'runs/panel_{T1:.2f}_{N}_{lowe}.npz')
            G = float(z['G'])
            panels.append(dict(T1=round(float(T1), 2), N=int(N), lowe=lowe, tau=round(float(z['tau']), 4),
                               G=(round(G, 4) if np.isfinite(G) else None), summary=summary(z)))
            ptr.append(to_i16(binned(z)))
write_b64('panels.txt', np.stack(ptr))

# ---- materials --------------------------------------------------------------------
# id, label, group, source; sweep materials get a default thickness and both emissivities
SWEEPS = [                                  # presets agreed with Devon, 2026-12-14 (W22)
    ('silica_aerogel', 'Silica aerogel', 'abiological', 25, 'Memo 1.2 table; 25 mm as Wordsworth et al. 2019'),
    ('pioneer_cellulose_aerogel', 'Pioneer cellulose aerogel', 'biological', 10,
     'Pioneer measurement, about 10 mm: 61 % light, 1.16 W/m²K'),
    ('silanized_cellulose_aerogel', 'Silanized cellulose aerogel', 'biological', 10, 'Memo 1.2 table'),
]
FIXED = [
    ('fur', 'Polar bear fur, 45 mm', 'biological', 'runs_presets/fur_best.npz', 'Best case, Leroy et al. 2024'),
    ('open', 'No cover', 'reference', 'runs_presets/open_pond.npz', 'Uncovered brine pond; dries from the top'),
]

# sheet-stack presets (round 9, W23): one line of the panel lattice each (200 um sheets, 20 mm
# gaps); the page moves the point along it by sheet count. 92 % is near the uncoated Fresnel
# limit of one clear cellulose acetate sheet (92.5 %); 95 % needs an anti-reflection coating.
STACKS = [
    ('ca_sheets', 'Cellulose acetate sheets', 'biological', 0.92, 12,
     '200 um sheets, 20 mm gaps; 92 % light each, near the uncoated limit'),
    ('ar_sheets', 'Anti-reflection-coated sheets', 'abiological', 0.95, 8, '95 % light each; coating assumed'),
    ('sheets88', 'Plastic sheets, 88 % clear', 'abiological', 0.88, 8, '88 % light each'),
    ('sheets80', 'Hazy plastic sheets, 80 % clear', 'abiological', 0.80, 8, '80 % light each'),
]


def series_json(z):
    b = binned(z)
    return dict(mean=[round(float(v), 1) for v in b[0]], min=[round(float(v), 1) for v in b[1]],
                max=[round(float(v), 1) for v in b[2]])


materials = []
for mid, label, group, L0, src in SWEEPS:                # every thickness run, both emissivities
    k, a = RG.MEMO_MATERIALS[mid]
    thick = []
    for L in RG.MAT_L_MM:
        runs = {eps: (lambda z: dict(summary=summary(z), series=series_json(z)))(
                    run(f'runs_materials/mat_{mid}_{L}_{eps}.npz')) for eps in ('0.9', '0.1')}
        thick.append(dict(L=L, tau=round(float(np.exp(-a*L/1000)), 4), G=round(k/(L/1000), 4), runs=runs))
    materials.append(dict(id=mid, label=label, group=group, source=src, L0=L0, thick=thick))
# noble rhubarb (round 10, W26): bracts of 70 % light each (Feng et al. 2023), stacked 1-8 with
# 10 mm gaps (layering ASSUMED); one run per count; no low-e option, so both slots share the run
RHUBARB = {1: 'rhubarb_0.70_1.npz', 2: 'rhubarb_0.70.npz', **{n: f'rhubarb_0.70_{n}.npz' for n in range(3, 9)}}
thick = []
for n, f in RHUBARB.items():
    if not (PRE / 'runs_presets' / f).exists():
        continue
    z = run(f'runs_presets/{f}')
    r = dict(summary=summary(z), series=series_json(z))
    G = float(z['G'])
    thick.append(dict(L=n, tau=round(float(z['tau']), 4), G=(round(G, 4) if np.isfinite(G) else None),
                      runs={'0.9': r, '0.1': r}))
materials.append(dict(id='rhubarb', label='Noble rhubarb', group='biological', unit='bracts', coat=False, L0=1,
                      source='Bracts of 70 % light each, Feng et al. 2023; layering assumed', thick=thick))


def fixed_steps(files):
    """Stepping preset from one run per count (no low-e option: both slots share the run)."""
    out = []
    for n, f in files.items():
        if not (PRE / 'runs_presets' / f).exists():
            continue
        z = run(f'runs_presets/{f}')
        r = dict(summary=summary(z), series=series_json(z))
        G = float(z['G'])
        out.append(dict(L=n, tau=round(float(z['tau']), 4), G=(round(G, 4) if np.isfinite(G) else None),
                        runs={'0.9': r, '0.1': r}))
    return out


# glass (round 12, W28): 1-6 panes of 3 mm low-iron glass, 6.35 mm gaps (products.GLAZING)
materials.append(dict(id='glass', label='Glass', group='abiological', unit='panes', coat=False, L0=2,
                      source='3 mm panes, 6.35 mm gaps', thick=fixed_steps({n: f'glazing_glass{n}.npz' for n in range(1, 13)})))
for mid, label, group, T1, N0, src in STACKS:
    materials.append(dict(id=mid, label=label, group=group, source=src, stack=dict(T1=T1), L0=N0))
for mid, label, group, path, src in FIXED:
    z = run(path)
    G = float(z['G'])
    materials.append(dict(id=mid, label=label, group=group, source=src, tau=round(float(z['tau']), 4),
                          G=(round(G, 4) if np.isfinite(G) else None),
                          runs={'fixed': dict(summary=summary(z), series=series_json(z))}))

# ---- recommended settings (round 15, W36): each stepping preset gets a recommended setting
# for plain covers and one for low-e (L0e). Rule: drop settings that boil or spend more than
# 5 % of year 3 above 45 C; of the rest, most liquid water, near-ties (within 1 %) to the
# cooler one (lower year-3 maximum). If no setting has any liquid water, keep the current
# default (Pioneer's measured 10 mm, one rhubarb bract). Markers must not overlap: biological
# presets are placed first, then the presets with the fewest good options; one that would land
# within MIN_SEP of a placed marker moves to its next-best setting. Map axes as the page.
# W37: near-ties go to the least cover; heat limit relaxed to 10 % if nothing reaches 25 % liquid.
MAP_GMIN, MAP_GMAX = 0.1, 30.0
MIN_SEP = 0.03                                                      # in axis fractions (markers 11 px; ~14 px between centres)
TOO_WARM = 0.05                                                     # share of year 3 above 45 C


def map_xy(tau, G):
    if G is None or G > MAP_GMAX:
        return 1.05, tau                                            # "none" covers, just off the axis
    return np.log(max(G, MAP_GMIN) / MAP_GMIN) / np.log(MAP_GMAX / MAP_GMIN), tau


def options(m, eps):
    """(setting, tau, G, summary) for a stepping preset."""
    if 'thick' in m:
        return [(t['L'], t['tau'], t['G'], t['runs'][eps]['summary']) for t in m['thick']]
    lowe = 1 if eps == '0.1' else 0
    return [(p['N'], p['tau'], p['G'], p['summary']) for p in panels
            if p['T1'] == m['stack']['T1'] and p['lowe'] == lowe]


def ranked(m, eps):
    """Best first (W37): settings that never boil and spend at most 5 % of year 3 above 45 C
    (10 % if nothing then reaches 25 % liquid); of those within 5 points of the most liquid
    water, the least cover (fewest layers, thinnest, so most light); then the rest."""
    opts = options(m, eps)
    for limit in (TOO_WARM, 2 * TOO_WARM):
        ok = [o for o in opts if not o[3]['boils'] and o[3]['hot_time'] <= limit]
        if max((o[3]['liquid_time'] for o in ok), default=0) >= 0.25:
            break
    best = max((o[3]['liquid_time'] for o in ok), default=0)
    if best <= 0:                                                    # nothing liquid: keep the default
        keep = [o for o in opts if o[0] == m['L0']] or opts[:1]
        return keep + [o for o in opts if o not in keep]
    good = sorted((o for o in ok if o[3]['liquid_time'] >= best - 0.05), key=lambda o: o[0])
    rest = sorted((o for o in ok if o not in good), key=lambda o: -o[3]['liquid_time'])
    return good + rest + sorted((o for o in opts if o not in ok), key=lambda o: o[3]['hot_time'])


steppers = [m for m in materials if 'thick' in m or 'stack' in m]
fixed_xy = [map_xy(m['tau'], m['G']) for m in materials if 'runs' in m and 'fixed' in m['runs']]
for eps in ('0.9', '0.1'):
    placed = list(fixed_xy)
    if eps == '0.1':                                                # no low-e option: same as plain, placed first
        for m in steppers:
            if m.get('coat') is False:
                m['L0e']['0.1'] = m['L0e']['0.9']
                t = next(q for q in m['thick'] if q['L'] == m['L0e']['0.9'])
                placed.append(map_xy(t['tau'], t['G']))
    order = {m['id']: ranked(m, eps) for m in steppers}
    usable = lambda o: not o[3]['boils'] and o[3]['hot_time'] <= 2 * TOO_WARM
    n_good = {k: sum(1 for o in v if usable(o) and o[3]['liquid_time'] >= v[0][3]['liquid_time'] - 0.05)
              for k, v in order.items()}
    n_use = {k: sum(1 for o in v if o[3]['liquid_time'] > 0 and not o[3]['boils'] and o[3]['hot_time'] <= 2 * TOO_WARM)
             for k, v in order.items()}
    todo = [m for m in steppers if not (eps == '0.1' and m.get('coat') is False)]
    for m in sorted(todo, key=lambda q: (q['group'] != 'biological', n_good[q['id']], n_use[q['id']])):
        opts = order[m['id']]                                                              # most constrained
        for v, tau, G, s in opts:
            if all(np.hypot(map_xy(tau, G)[0] - a, tau - b) >= MIN_SEP for a, b in placed):
                break
        else:
            v, tau, G, s = opts[0]
        m.setdefault('L0e', {})[eps] = v
        placed.append(map_xy(tau, G))
        print(f"  recommended {m['id']} ({'low-e' if eps == '0.1' else 'plain'}): {v} "
              f"(liquid {100 * s['liquid_time']:.0f} %, above 45 C {100 * s['hot_time']:.0f} %, max {s['max']:.0f} C)")
for m in steppers:
    m['L0'] = m['L0e']['0.9']                                       # plain is the page's default view

# ---- photos (Devon's final picks, 2026-12-12; DECISIONS W13) --------------------------
PICKS = {1: '01a', 2: '02b', 3: '03a', 4: '04c', 5: '05b', 6: '06b', 7: '07a', 8: '08a', 9: '09c',
         10: '10a', 11: '11a', 12: '12a', 13: '13b', 14: '14a', 15: '15b'}
CREDITS = json.loads((OUT / 'photo_credits.json').read_text())
(OUT / 'img').mkdir(exist_ok=True)
SRC_IMG = Path(sys.argv[1]) if len(sys.argv) > 1 else None
photos = {}
for b, pid in PICKS.items():
    if SRC_IMG:
        shutil.copy(SRC_IMG / f'{pid}.jpg', OUT / 'img' / f'bin{b:02d}.jpg')
    c = CLIMATE.get(b)
    photos[str(b)] = dict(img=f'img/bin{b:02d}.jpg', label=BINS[b], pending=False, where=WHERE[b],
                          climate=(dict(mean=c[0], warm=c[1], cold=c[2], station=c[3], source=c[4]) if c else None),
                          **CREDITS[pid])

(OUT / 'data.json').write_text(json.dumps(dict(
    grid=grid, panels=panels, materials=materials, photos=photos, sols_per_year=Y, bin_sols=BIN,
    n_bins=NB, t_liquid=round(T_LIQ, 2), boil=BOIL,
    fresnel=round(RG.W.fresnel_limit(), 4),                 # one clear uncoated stack sheet (W34)
    traces=dict(slab={'0.9': 'slab_0.9.txt', '0.1': 'slab_0.1.txt'}, panels='panels.txt')),
    separators=(',', ':'), allow_nan=False))
sizes = {p.name: p.stat().st_size//1024 for p in [OUT/'data.json', OUT/'slab_0.9.txt', OUT/'slab_0.1.txt', OUT/'panels.txt']}
print('liquid at', round(T_LIQ, 2), 'C; bins', NB, '; sizes KB', sizes, '; panels', len(panels))
for m in materials:
    rows = ([(f"{m['label']}, {t['L']} mm", k, t, r) for t in m['thick'] if t['L'] == m['L0'] for k, r in t['runs'].items()]
            if 'thick' in m else [] if 'stack' in m else [(m['label'], k, m, r) for k, r in m['runs'].items()])
    for lab, k, pos, r in rows:
        s = r['summary']
        print(f"  {lab[:36]:36s} {k:5s} tau {pos['tau']:.2f} G {pos['G']} mean {s['mean']:6.1f} "
              f"tmax {s['tmax']:5.1f} bin {s['bin']:2d} liquid {100*s['liquid_time']:.0f}%  spell {s['spell']} sols")
