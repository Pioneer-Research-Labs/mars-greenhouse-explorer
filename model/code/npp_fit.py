"""
Webapp Phase 0 step 6: fit NPP against mean annual temperature (MAT) to the points
digitised from Luyssaert et al. 2007 Fig. 4 (npp_digitise.py).

Form: a broken stick (rise, then plateau), as the paper describes NPP rising with
MAT from 5 to 10 C and saturating beyond about 10 C:

    NPP(T) = N_sat - s * max(0, T_b - T)

Fitted on sites with precipitation >= 800 mm (the paper: below that, NPP is water
limited; the pond is never short of water). Also fitted on all sites, for comparison.
2.5 C bin medians are reported as a check on the form.

Usage: python npp_fit.py
Output: outputs/npp/npp_fit.csv (parameters), outputs/npp/npp_fit_bins.csv,
        outputs/npp/npp_fit.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

OUT = Path(__file__).resolve().parent.parent / 'outputs' / 'npp'
P_WET = 800.0


def stick(T, N_sat, s, T_b):
    return N_sat - s*np.maximum(0.0, T_b - T)


def fit(d):
    p, cov = curve_fit(stick, d.MAT_C, d.NPP_gC_m2_yr, p0=(700.0, 40.0, 10.0))
    r = d.NPP_gC_m2_yr - stick(d.MAT_C, *p)
    r2 = 1 - (r**2).sum()/((d.NPP_gC_m2_yr - d.NPP_gC_m2_yr.mean())**2).sum()
    se = np.sqrt(np.diag(cov))
    return dict(n=len(d), N_sat=p[0], N_sat_se=se[0], s=p[1], s_se=se[1], T_b=p[2], T_b_se=se[2],
                r2=r2, rmse=float(np.sqrt((r**2).mean())))


def main():
    d = pd.read_csv(OUT / 'luyssaert2007_fig4_npp_mat.csv')
    wet = d[d.precip_mm >= P_WET]
    res = pd.DataFrame([dict(sites=f'precip >= {P_WET:g} mm', **fit(wet)),
                        dict(sites='all', **fit(d))])
    res.to_csv(OUT / 'npp_fit.csv', index=False)
    print(res.round(2).to_string(index=False))

    bins = np.arange(-10, 30.1, 2.5)
    rows = []
    for name, g in (('wet', wet), ('all', d)):
        c = pd.cut(g.MAT_C, bins)
        b = g.groupby(c, observed=True).NPP_gC_m2_yr.agg(['size', 'median']).reset_index()
        b['sites'] = name
        rows.append(b)
    b = pd.concat(rows)
    b['MAT_bin'] = b.MAT_C.astype(str)
    b.drop(columns='MAT_C').to_csv(OUT / 'npp_fit_bins.csv', index=False)
    print(b.pivot_table(index='MAT_bin', columns='sites', values=['size', 'median'], sort=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.scatter(d.MAT_C, d.NPP_gC_m2_yr, s=10, c='0.75', label='all sites')
    ax.scatter(wet.MAT_C, wet.NPP_gC_m2_yr, s=10, c='0.2', label=f'precip >= {P_WET:g} mm')
    T = np.linspace(-10, 28, 200)
    for _, r in res.iterrows():
        ax.plot(T, stick(T, r.N_sat, r.s, r.T_b), label=f'fit, {r.sites}')
    ax.set_xlabel('Mean annual temperature (°C)')
    ax.set_ylabel('NPP (g C m$^{-2}$ yr$^{-1}$)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'npp_fit.png', dpi=110)


if __name__ == '__main__':
    main()
