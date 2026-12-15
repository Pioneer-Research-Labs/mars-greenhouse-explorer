"""
Steady-state frontier of multilayer non-insulating envelopes.

For each design family and sheet count N, computes transmittance (normal,
diffuse, and annual insolation-weighted at 30 N) and the equivalent slab
conductance G_eq, so stacks can be placed on Memo 1.2's tau-vs-G map.
Also checks the gap model against Earth U-values of commercial multiwall.

Usage:  python ml_frontier.py
Output: outputs/frontier.csv, outputs/earth_validation.csv,
        outputs/fig_frontier.png, outputs/fig_gap_physics.png
        (frontier plot is drawn over outputs/base_heatmap.csv if present)
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from greenhouse_model import MarsClimateLookup, mars_insolation, MARS_YEAR_SOLS, SIGMA_SB
from multilayer import (make_stack, OpticsTable, steady_state, cos_zenith,
                        gas_gap_conductance, co2_props, SHEET_MATERIALS)

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
LAT = 30.0
N_RANGE = range(1, 21)

FAMILIES = {
    'PC sheets 1 mm, 10 mm gaps':
        dict(material='polycarbonate', sheet_thickness=0.001, gap=0.010),
    'PC sheets 1 mm, 30 mm gaps':
        dict(material='polycarbonate', sheet_thickness=0.001, gap=0.030),
    'PC extruded multiwall (0.5 mm walls, 8 mm cells, ribs)':
        dict(material='polycarbonate', sheet_thickness=0.0005, gap=0.008, rib_frac=0.035),
    'PC + AR coatings':
        dict(material='polycarbonate', sheet_thickness=0.001, gap=0.010, ar=True),
    'PC + low-e face in every gap':
        dict(material='polycarbonate', sheet_thickness=0.001, gap=0.030, lowe_in_gaps=True),
    'PC + AR + low-e in every gap':
        dict(material='polycarbonate', sheet_thickness=0.001, gap=0.030, ar=True,
             lowe_in_gaps=True),
    'ETFE film 100 um (IR-leaky, t_ir=0.3)':
        dict(material='etfe_film', sheet_thickness=0.0001, gap=0.010, t_ir=0.3),
}


def annual_weights(lat):
    """(direct, diffuse, theta) samples over one year at lat, GCM dust."""
    dust = MarsClimateLookup('MarsWeeklyIRFluxVisOD_All_Lat_consolidated.csv', lat)
    rows = []
    for sol in np.linspace(0, MARS_YEAR_SOLS, 669, endpoint=False):
        td = dust.query(sol)['taudust_VIS']
        for f in (np.arange(48) + 0.5) / 48:
            g, d, s = mars_insolation(f, lat, td, sol, return_components=True)
            if g > 0:
                cz = cos_zenith(f, lat, sol)
                rows.append((d, s, math.degrees(math.acos(min(max(cz, 0), 1)))))
    return np.array(rows)


def tau_eff(optics, W):
    Td = np.array([optics.at(th)[0] for th in W[:, 2]])
    return float((W[:, 0]*Td + W[:, 1]*optics.T_dif).sum() / (W[:, 0] + W[:, 1]).sum())


def aerogel_tau_eff(alpha, L, W, n=1.05):
    """Angle-resolved slab for comparison: path 1/cos(theta_t), no Fresnel."""
    def T(th):
        ct = math.sqrt(1 - (math.sin(math.radians(th))/n)**2)
        return math.exp(-alpha*L/ct)
    th = np.linspace(0, 89.5, 180)
    w = np.sin(np.radians(2*th)); w /= w.sum()
    T_dif = float(w @ np.array([T(t) for t in th]))
    Td = np.array([T(t) for t in W[:, 2]])
    return math.exp(-alpha*L), float((W[:, 0]*Td + W[:, 1]*T_dif).sum() / (W[:, 0] + W[:, 1]).sum())


def frontier(W):
    rows = []
    for eps_out in (0.9, 0.2):
        for fam, kw in FAMILIES.items():
            for N in N_RANGE:
                st = make_stack(N, eps_outer=eps_out, **kw)
                o = OpticsTable(st)
                ss = steady_state(st)
                rows.append(dict(family=fam, eps_out=eps_out, N=N,
                                 tau_normal=o.T_normal, tau_diffuse=o.T_dif,
                                 tau_eff=tau_eff(o, W),
                                 G_eq=ss.G_eq, G_stack=ss.G_stack,
                                 q_loss_277K=ss.q_loss,
                                 mass_kg_m2=st.areal_mass,
                                 thickness_mm=1e3*st.total_thickness))
    return pd.DataFrame(rows)


def earth_U(n_walls, wall_t, cell_d, rib_frac, T_m=283.0, eps=0.9,
            k_air=0.0253, h_i=7.7, h_e=25.0):
    """EN-style U-value with air-filled conduction-regime cells (Ra < ~1000)."""
    h_gap = k_air/cell_d + 4*SIGMA_SB*T_m**3/(2/eps - 1) + 0.20*rib_frac/cell_d
    return 1.0/(1/h_i + (n_walls - 1)/h_gap + n_walls*wall_t/0.20 + 1/h_e)


def earth_validation():
    cases = [  # name, walls, wall_t, cell_d, rib_frac, U_ref, LT_ref, source
        ('16 mm triple-wall (ThermaGlass)', 3, 0.0005, 0.0075, 0.035, 2.225, 0.76,
         'Memo 1.2 case study 4'),
        ('10 mm twin-wall', 2, 0.0005, 0.009, 0.035, 3.0, 0.80,
         'typical datasheet (approx.)'),
    ]
    rows = []
    for name, nw, wt, cd, rf, U_ref, LT_ref, src in cases:
        st = make_stack(nw, 'polycarbonate', sheet_thickness=wt, gap=cd, rib_frac=rf)
        rows.append(dict(product=name, U_model=earth_U(nw, wt, cd, rf), U_ref=U_ref,
                         LT_model=OpticsTable(st).T_normal, LT_ref=LT_ref, ref_source=src))
    return pd.DataFrame(rows)


def fig_gap_physics():
    d = np.linspace(0.002, 0.08, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for Tm, ls in ((260, '-'), (220, '--')):
        hr = 4*SIGMA_SB*Tm**3/(2/0.9 - 1)
        hr_le = 4*SIGMA_SB*Tm**3/(1/0.9 + 1/0.15 - 1)
        hg = np.array([gas_gap_conductance(Tm - 5, Tm + 5, x, 600) for x in d])
        hg9 = np.array([gas_gap_conductance(Tm - 5, Tm + 5, x, 9000) for x in d])
        ax.plot(1e3*d, hg + hr, 'k', ls=ls, label=f'total, eps 0.9 ({Tm} K)')
        ax.plot(1e3*d, np.full_like(d, hr), 'C3', ls=ls, label=f'radiation only, eps 0.9 ({Tm} K)')
        ax.plot(1e3*d, hg + hr_le, 'C0', ls=ls, label=f'total, one low-e face ({Tm} K)')
        if Tm == 260:
            ax.plot(1e3*d, hg9 + hr, 'C1', ls=':', label='total, gap gas at 9 kPa (260 K)')
    ax.set_xlabel('Gap width [mm]')
    ax.set_ylabel('Per-gap conductance [W m$^{-2}$ K$^{-1}$]')
    ax.set_ylim(0, 8)
    ax.set_title('One gap between two sheets, CO$_2$ at 600 Pa, 10 K across the gap')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_gap_physics.png', dpi=150)


def fig_frontier(df):
    hm_path = OUT / 'base_heatmap.csv'
    hm = pd.read_csv(hm_path) if hm_path.exists() else None
    fams = list(FAMILIES)
    colors = dict(zip(fams, ['C0', 'C9', 'C1', 'C2', 'C3', 'C4', 'C7']))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, eps in zip(axes, (0.9, 0.2)):
        if hm is not None:
            h = hm[hm.eps_out == eps].pivot(index='tau', columns='G', values='H')
            Gs, taus = h.columns.values, h.index.values
            Ge = np.concatenate([[Gs[0] - (Gs[1]-Gs[0])/2], (Gs[1:]+Gs[:-1])/2,
                                 [Gs[-1] + (Gs[-1]-Gs[-2])/2]])
            te = np.concatenate([[taus[0] - 0.05], (taus[1:]+taus[:-1])/2, [taus[-1] + 0.05]])
            pc = ax.pcolormesh(Ge, te, h.values, cmap='inferno', vmin=0, vmax=1, shading='flat')
        for fam in fams:
            d = df[(df.family == fam) & (df.eps_out == eps) & np.isfinite(df.G_eq)]
            ax.plot(d.G_eq, d.tau_normal, '-o', ms=3, color=colors[fam], lw=1.6, label=fam)
            for _, r in d.iterrows():
                if r.N in (2, 4, 6, 8, 10, 14, 20) and 0.3 < r.G_eq < 3.0:
                    ax.annotate(int(r.N), (r.G_eq, r.tau_normal), fontsize=7,
                                color='w' if hm is not None else 'k',
                                xytext=(3, 3), textcoords='offset points')
        ax.set_xlim(0.3, 3.0)
        ax.set_ylim(0.3, 0.97)
        ax.set_xlabel('Equivalent slab conductance $G_{eq}$ [W m$^{-2}$ K$^{-1}$]')
        ax.set_title(f'30 N, outer emissivity {eps}  (numbers = sheet count)')
    axes[0].set_ylabel(r'Normal-incidence transmissivity $\tau$')
    axes[1].legend(fontsize=7.5, loc='lower right')
    if hm is not None:
        fig.colorbar(pc, ax=axes, label='Fraction of year 3 at 4-40 C (base slab model)')
    fig.savefig(OUT / 'fig_frontier.png', dpi=150, bbox_inches='tight')


def main():
    OUT.mkdir(exist_ok=True)
    W = annual_weights(LAT)
    df = frontier(W)
    df.to_csv(OUT / 'frontier.csv', index=False)
    ev = earth_validation()
    ev.to_csv(OUT / 'earth_validation.csv', index=False)
    print(ev.round(3).to_string(index=False))
    for name, a, L in (('Si aerogel 17.5 mm', 20.0, 0.0175), ('Cellulose aerogel 40 mm', 23.0, 0.040)):
        tn, te = aerogel_tau_eff(a, L, W)
        print(f'{name}: tau_normal {tn:.3f}  tau_eff {te:.3f}  ratio {te/tn:.3f}')
    fig_gap_physics()
    fig_frontier(df)
    cols = ['family', 'eps_out', 'N', 'tau_normal', 'tau_eff', 'G_eq', 'mass_kg_m2', 'thickness_mm']
    print(df[df.N.isin([2, 4, 6, 8, 10, 12, 16])][cols].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
