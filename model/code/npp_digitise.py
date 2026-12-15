"""
Webapp Phase 0 step 6: digitise Luyssaert et al. 2007 (Global Change Biology 13:2509)
Fig. 4, top panel: forest NPP against mean annual temperature (MAT).

The figure is vector (page 14 of reference/lussart2007.pdf). Poppler's pdftocairo
exports it as SVG; markers are read from their path coordinates, not from pixels.

- Axes: from the tick marks. x ticks at 0, 5, ..., 25 C; y ticks at 500, 1000, 1500.
- Biome from marker shape (caption): star boreal, circle temperate, diamond
  Mediterranean, square tropical.
- Precipitation from marker shade: a 64-level grey colour map, black to white,
  spanning the colour bar (310 to 3,200 mm, from its tick labels). The page renders
  black as 13.73 % grey, so level = (R% - 13.73)/(100 - 13.73). About +-45 mm.

Usage: python npp_digitise.py
Output: outputs/npp/luyssaert2007_fig4_npp_mat.csv
"""
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT.parent / 'reference' / 'lussart2007.pdf'
OUT = ROOT / 'outputs' / 'npp'
PAGE = 14
PANEL = dict(x0=150.0, x1=425.0, y0=40.0, y1=170.0)      # top panel, PDF points (y down)
X_TICKS = {0: 217.27, 5: 253.27, 10: 289.21, 15: 325.20, 20: 361.20, 25: 397.14}
Y_TICKS = {500: 137.29, 1000: 105.04, 1500: 72.75}
BAR_Y = {3000: 66.34, 2500: 85.22, 2000: 104.14, 1500: 123.01, 1000: 141.88, 500: 160.80}
BAR_TOP, BAR_BOT = 58.77, 58.77 + 183*0.596648           # colour-bar image extent
BLACK_PCT = 13.73


def _fit(d):
    k = np.array(list(d.keys()), float)
    p = np.array(list(d.values()), float)
    a, b = np.polyfit(p, k, 1)
    return lambda v: a*v + b


def _paths(svg):
    body = svg.split('</defs>', 1)[1]
    for m in re.finditer(r'<path([^>]*)/>', body):
        a = m.group(1)
        d = re.search(r' d="([^"]*)"', a)
        if not d:
            continue
        tr = re.search(r'transform="matrix\(([^)]*)\)"', a)
        M = np.array([float(v) for v in re.split('[ ,]+', tr.group(1).strip())]) if tr \
            else np.array([1, 0, 0, 1, 0, 0.])
        toks = re.findall(r'[MLCZ]|-?[\d.]+(?:e-?\d+)?', d.group(1))
        cmds = [t for t in toks if t in 'MLCZ']
        nums = np.array([float(t) for t in toks if t not in 'MLCZ'])
        if len(nums) < 2:
            continue
        P = nums[:len(nums)//2*2].reshape(-1, 2)
        X = M[0]*P[:, 0] + M[2]*P[:, 1] + M[4]
        Y = M[1]*P[:, 0] + M[3]*P[:, 1] + M[5]
        fill = re.search(r'fill="rgb\(([\d.]+)%', a)
        yield dict(X=X, Y=Y, nC=cmds.count('C'), nL=cmds.count('L'),
                   fill_pct=float(fill.group(1)) if fill else np.nan)


def _shape(p):
    if p['nC'] == 4:
        return 'temperate'                                     # circle
    if p['nL'] >= 11:
        return 'boreal'                                        # star
    if p['nL'] == 3:
        xs = np.unique(np.round(p['X'], 1))                    # square: 2 x values; diamond: 3
        return 'tropical' if len(xs) <= 2 else 'mediterranean'
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        svg_path = Path(td) / 'p.svg'
        subprocess.run(['pdftocairo', '-svg', '-f', str(PAGE), '-l', str(PAGE), str(PDF),
                        str(svg_path)], check=True)
        svg = svg_path.read_text()
    to_T, to_N, to_P = _fit(X_TICKS), _fit(Y_TICKS), _fit(BAR_Y)
    P_top, P_bot = to_P(BAR_TOP), to_P(BAR_BOT)
    rows, prev, fills = [], None, []
    for p in _paths(svg):
        x0, x1, y0, y1 = p['X'].min(), p['X'].max(), p['Y'].min(), p['Y'].max()
        if not (PANEL['x0'] < x0 and x1 < PANEL['x1'] and PANEL['y0'] < y0 and y1 < PANEL['y1']):
            continue
        if max(x1 - x0, y1 - y0) > 20:                          # axis frame
            continue
        if not np.isnan(p['fill_pct']):
            fills.append((0.5*(x0 + x1), 0.5*(y0 + y1), p['fill_pct']))
        biome = _shape(p)
        if biome is None:                                       # ticks; odd fill paths
            continue
        xc, yc = 0.5*(x0 + x1), 0.5*(y0 + y1)
        row = dict(biome=biome, xc=xc, yc=yc, size_pt=max(x1 - x0, y1 - y0), fill_pct=p['fill_pct'])
        # stars and quads are drawn as a fill path followed by its outline (fill none);
        # circles are one path. Merge only such consecutive pairs, so that real sites
        # plotted on top of each other are kept.
        if (prev is not None and np.isnan(row['fill_pct']) and not np.isnan(prev['fill_pct'])
                and prev['biome'] == biome and abs(prev['xc'] - xc) < 0.05
                and abs(prev['yc'] - yc) < 0.05):
            prev = None
            continue
        rows.append(row)
        prev = row
    df = pd.DataFrame(rows)
    # an outline whose fill path has an unusual segment count (the one diamond): take the
    # shade of any filled path at the same centre
    F = np.array(fills)
    for i in df.index[df.fill_pct.isna()]:
        hit = (np.abs(F[:, 0] - df.at[i, 'xc']) < 0.05) & (np.abs(F[:, 1] - df.at[i, 'yc']) < 0.05)
        if hit.any():
            df.at[i, 'fill_pct'] = F[hit, 2][0]
    df['MAT_C'] = to_T(df.xc)
    df['NPP_gC_m2_yr'] = to_N(df.yc)
    g = ((df.fill_pct - BLACK_PCT)/(100.0 - BLACK_PCT)).clip(0, 1)
    df['precip_mm'] = P_bot + g*(P_top - P_bot)
    df = df.sort_values(['biome', 'MAT_C']).reset_index(drop=True)
    df.to_csv(OUT / 'luyssaert2007_fig4_npp_mat.csv', index=False)
    print(df.groupby('biome').agg(n=('MAT_C', 'size'), MAT_min=('MAT_C', 'min'),
                                  MAT_max=('MAT_C', 'max'), NPP_med=('NPP_gC_m2_yr', 'median')).round(1))
    print(f'{len(df)} sites; colour bar {P_bot:.0f}-{P_top:.0f} mm; '
          f'missing shade: {df.precip_mm.isna().sum()}')


if __name__ == '__main__':
    main()
