"""
MSC-016 Phase 2.2-2.3: compare `open` (40 N) and `bare` (tundra) runs with measurements.

Open pond, year 3: annual mean of the top node vs annual mean air (weather file and station
normal); monthly means at 5, 50 and 100 cm below the pond surface vs USCRN soil
temperatures at 5, 50, 100 cm (Nunn 7 NNE for Denver, Avondale 2 N for Philadelphia,
2015-2024 daily means).  No USCRN-type record was found for Beijing.
Bare tundra: thaw depth vs CALM U1; ground T at 10 and 20 m vs UAF Barrow 2.

Usage: python phase2_compare.py
Output: outputs/phase2_open_monthly.csv, outputs/phase2_validation.csv,
        outputs/figs/phase2_open_soil.png, outputs/figs/phase2_tundra_bare.png
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT, FIGS = ROOT / 'outputs', ROOT / 'outputs' / 'figs'
DATA = ROOT / 'data' / 'earth'
DAYS_PER_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_START = np.concatenate([[0], np.cumsum(DAYS_PER_MONTH)])
USCRN_COLS = ("WBANNO LST_DATE CRX_VN LONGITUDE LATITUDE T_DAILY_MAX T_DAILY_MIN T_DAILY_MEAN "
              "T_DAILY_AVG P_DAILY_CALC SOLARAD_DAILY SUR_TEMP_DAILY_TYPE SUR_TEMP_DAILY_MAX "
              "SUR_TEMP_DAILY_MIN SUR_TEMP_DAILY_AVG RH_DAILY_MAX RH_DAILY_MIN RH_DAILY_AVG SM5 SM10 "
              "SM20 SM50 SM100 ST5 ST10 ST20 ST50 ST100").split()
USCRN = {'denver': 'CO_Nunn_7_NNE', 'philly': 'PA_Avondale_2_N'}
NORMALS = {'denver': 10.7, 'philly': 13.5, 'beijing': 13.3}   # SOURCES.md
CALM_U1_MEAN_CM = 36.4        # 1993-2026 mean, CALM North summary (year columns to confirm)
CALM_U1_RANGE_CM = (29, 47)
BR2 = {10.0: (-8.47, -8.20), 20.0: (-9.05, -8.27)}   # UAF Barrow 2, single summer readings, C


def uscrn_monthly(st):
    d = pd.concat([pd.read_csv(f, sep=r'\s+', header=None, names=USCRN_COLS,
                               dtype={'SUR_TEMP_DAILY_TYPE': str})
                   for f in sorted(glob.glob(str(DATA / 'raw' / 'uscrn' / f'CRND0103-*-{st}.txt')))])
    d = d.replace(-9999.0, np.nan)
    d['month'] = (d.LST_DATE//100) % 100
    return d.groupby('month')[['T_DAILY_AVG', 'ST5', 'ST50', 'ST100']].mean()


def model_monthly(site):
    z = np.load(OUT / f'earth_{site}_sealed_open.npz')
    day, Tg, depth = z['day'], z['T_ground'], z['depth']
    sel = (day >= 730) & (day < 1095)
    d = day[sel] - 730
    m = np.searchsorted(MONTH_START, d, side='right')
    rows = {}
    for zz, lab in ((0.05, 'M5'), (0.50, 'M50'), (1.00, 'M100')):
        col = np.array([np.interp(zz, depth, row) for row in Tg[sel]])
        rows[lab] = pd.Series(col).groupby(m).mean()
    rows['M_top'] = pd.Series(z['T_top'][sel]).groupby(m).mean()
    return pd.DataFrame(rows)


def main():
    val, monthly = [], []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, site in zip(axes, ('denver', 'philly', 'beijing')):
        mm = model_monthly(site)
        air = pd.read_csv(DATA / f'{site}_tmy.csv').T_air_K.mean() - 273.15
        yr = pd.read_csv(OUT / f'earth_{site}_sealed_open_by_year.csv')
        top_mean = float(yr.T_mean_C.iloc[-1])
        val.append(dict(check=f'open pond {site}: year-3 mean top node minus mean air (weather file)',
                        model=round(top_mean - air, 2), reference='USCRN soil 5 cm minus air: +2.1 K (Nunn), +0.8 K (Avondale)',
                        source='outputs/earth_<site>_sealed_open_by_year.csv; data/earth/raw/uscrn'))
        val.append(dict(check=f'open pond {site}: weather-file mean air vs station normal',
                        model=round(air, 2), reference=NORMALS[site], source='data/earth/SOURCES.md'))
        mm['site'] = site
        ax.plot(mm.index, mm.M_top, 'k-', label='model top node (1 cm)')
        ax.plot(mm.index, mm.M50, 'C0-', label='model 50 cm below pond surface')
        ax.plot(mm.index, mm.M100, 'C1-', label='model 100 cm')
        if site in USCRN:
            u = uscrn_monthly(USCRN[site])
            for c in ('T_DAILY_AVG', 'ST5', 'ST50', 'ST100'):
                mm['obs_' + c] = u[c].values
            ax.plot(u.index, u.ST5, 'k--', label=f'USCRN {USCRN[site]} soil 5 cm')
            ax.plot(u.index, u.ST50, 'C0--', label='soil 50 cm')
            ax.plot(u.index, u.ST100, 'C1--', label='soil 100 cm')
            ax.plot(u.index, u.T_DAILY_AVG, 'C7:', label='station air')
            amp_m = mm.M100.max() - mm.M100.min()
            amp_o = u.ST100.max() - u.ST100.min()
            val.append(dict(check=f'open pond {site}: annual range at 100 cm (model below pond; obs soil)',
                            model=round(amp_m, 1), reference=round(amp_o, 1), source=f'USCRN {USCRN[site]} 2015-2024'))
            val.append(dict(check=f'open pond {site}: annual mean at 100 cm',
                            model=round(mm.M100.mean(), 1), reference=round(u.ST100.mean(), 1),
                            source=f'USCRN {USCRN[site]} 2015-2024'))
        monthly.append(mm.reset_index().rename(columns={'index': 'month'}))
        ax.set_title(site); ax.set_xlabel('Month'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Temperature [°C]')
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGS / 'phase2_open_soil.png', dpi=130); plt.close(fig)
    pd.concat(monthly).to_csv(OUT / 'phase2_open_monthly.csv', index=False)

    bare = OUT / 'tundra_bare_by_year.csv'
    if bare.exists():
        b = pd.read_csv(bare)
        last = b.iloc[-1]
        val.append(dict(check='bare tundra: thaw depth, final year [cm]', model=round(100*last.thaw_depth_m, 1),
                        reference=f'{CALM_U1_MEAN_CM} mean (range {CALM_U1_RANGE_CM[0]}-{CALM_U1_RANGE_CM[1]})',
                        source='CALM U1 1993-2026'))
        for zz in (10.0, 20.0):
            val.append(dict(check=f'bare tundra: annual mean ground T at {zz:g} m [C]',
                            model=round(float(last[f'T_{zz:g}m_C']), 2),
                            reference=f'{BR2[zz][0]} to {BR2[zz][1]} (summer readings)',
                            source='UAF Barrow 2 borehole'))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(b.year, 100*b.thaw_depth_m, 'o-', label='model, bare (no snow)')
        ax.axhspan(*CALM_U1_RANGE_CM, color='C2', alpha=0.2, label='CALM U1 range 1993-2026')
        ax.axhline(CALM_U1_MEAN_CM, color='C2', label='CALM U1 mean')
        ax.set_xlabel('Spin-up year'); ax.set_ylabel('Thaw depth [cm]'); ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(FIGS / 'phase2_tundra_bare.png', dpi=130); plt.close(fig)
    df = pd.DataFrame(val)
    df.to_csv(OUT / 'phase2_validation.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
