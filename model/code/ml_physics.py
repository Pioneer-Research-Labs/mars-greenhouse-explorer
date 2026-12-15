"""
Physics of multilayer non-insulating envelopes, one tradeoff at a time.

Steady state only (seconds to run).  Conditions: night, ground 277 K,
Mars air 209 K, sky IR 37 W/m2, CO2 at 600 Pa in the gaps, outer emissivity 0.9.

  fig_phys1_gap_width.png   one gap: what carries heat, versus gap width
  fig_phys2_stack_depth.png many gaps: fixed gap vs fixed total depth
  fig_phys3_optics.png      light lost per sheet, by refractive index / coatings
  fig_phys4_materials.png   material and sheet thickness (IR opacity)
  fig_phys5_tradeoff.png    transparency vs conductance for each gap width

Usage:  python ml_physics.py
Output: the figures above plus outputs/phys_*.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from greenhouse_model import SIGMA_SB
from multilayer import (make_stack, steady_state, OpticsTable, gas_gap_conductance,
                        co2_props, sheet_ir, SHEET_MATERIALS)

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
T_GAP, DT_GAP = 260.0, 10.0
CA = 'cellulose_acetate_optical'


def h_rad(T, e1=0.9, e2=0.9):
    return 4*SIGMA_SB*T**3 / (1/e1 + 1/e2 - 1)


def fig1_gap_width():
    """One gap: gas conduction ~ 1/d, radiation independent of d, convection only at high p."""
    d = np.logspace(-3, np.log10(0.2), 200)
    lo, hi = T_GAP - DT_GAP/2, T_GAP + DT_GAP/2
    gas600 = np.array([gas_gap_conductance(lo, hi, x, 600) for x in d])
    gas9k = np.array([gas_gap_conductance(lo, hi, x, 9000) for x in d])
    gas1atm = np.array([gas_gap_conductance(lo, hi, x, 101325) for x in d])
    hr, hle = h_rad(T_GAP), h_rad(T_GAP, 0.9, 0.15)
    k = co2_props(T_GAP, 600)[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.loglog(1e3*d, gas600, 'C0', label='gas conduction, CO$_2$ 600 Pa (no convection)')
    ax.loglog(1e3*d, gas9k, 'C1', label='gas, CO$_2$ 9 kPa (sealed-greenhouse pressure)')
    ax.loglog(1e3*d, gas1atm, 'C7', ls=':', label='gas, CO$_2$ 1 atm (Earth-like)')
    ax.axhline(hr, color='C3', label='radiation, both faces $\\epsilon$=0.9')
    ax.axhline(hle, color='C3', ls='--', label='radiation, one low-e face ($\\epsilon$=0.15)')
    for dd, lab in ((k/hr, 'gas = radiation'), (k/hle, 'gas = radiation (low-e)')):
        ax.axvline(1e3*dd, color='k', lw=0.8, ls=':')
        ax.text(1e3*dd*1.05, 9, f'{lab}\n{1e3*dd:.0f} mm', fontsize=7)
    ax.set_ylim(0.05, 20)
    ax.set_xlabel('Gap width [mm]')
    ax.set_ylabel('Conductance of one gap [W m$^{-2}$ K$^{-1}$]')
    ax.set_title('What carries heat across one gap (260 K, 10 K across it)')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.semilogx(1e3*d, gas600 + hr, 'k', label='plain sheets, 600 Pa')
    ax.semilogx(1e3*d, gas9k + hr, 'C1', label='plain sheets, 9 kPa')
    ax.semilogx(1e3*d, gas600 + hle, 'C0', label='one low-e face, 600 Pa')
    ax.semilogx(1e3*d, gas9k + hle, 'C0', ls='--', label='one low-e face, 9 kPa')
    for x in (5, 10, 50, 100):
        ax.axvline(x, color='0.6', lw=0.6)
    ax.set_ylim(0, 8)
    ax.set_xlabel('Gap width [mm]')
    ax.set_ylabel('Total conductance of one gap [W m$^{-2}$ K$^{-1}$]')
    ax.set_title('Total per gap: widening helps only below ~1-2 cm')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_phys1_gap_width.png', dpi=150)

    rows = []
    for dd in (0.005, 0.010, 0.020, 0.050, 0.100):
        g6 = gas_gap_conductance(lo, hi, dd, 600)
        g9 = gas_gap_conductance(lo, hi, dd, 9000)
        rows.append(dict(gap_mm=1e3*dd, gas_600Pa=g6, rad_plain=hr, total_plain_600Pa=g6 + hr,
                         total_plain_9kPa=g9 + hr, total_lowe_600Pa=g6 + hle,
                         total_lowe_9kPa=g9 + hle))
    return pd.DataFrame(rows)


def fig2_stack_depth():
    """Fixed gap width (add sheets -> thicker) vs fixed total depth (add sheets -> thinner gaps)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    rows = []
    for gap, c in ((0.005, 'C0'), (0.010, 'C1'), (0.020, 'C2'), (0.050, 'C3'), (0.100, 'C4')):
        Ns = np.arange(2, 21)
        G = [steady_state(make_stack(N, CA, 200e-6, gap=gap)).G_eq for N in Ns]
        axes[0].plot(Ns, G, 'o-', ms=3, color=c, label=f'{1e3*gap:.0f} mm gaps')
        rows += [dict(case='fixed gap', gap_mm=1e3*gap, N=N, G_eq=g) for N, g in zip(Ns, G)]
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Number of sheets N')
    axes[0].set_ylabel('$G_{eq}$ [W m$^{-2}$ K$^{-1}$]')
    axes[0].set_title('Fixed gap width: G ~ h_gap / (N-1)')

    for D, c in ((0.05, 'C0'), (0.10, 'C1'), (0.20, 'C2'), (0.40, 'C3')):
        Ns = np.arange(2, 41)
        G = [steady_state(make_stack(N, CA, 200e-6, gap=D/(N - 1))).G_eq for N in Ns]
        axes[1].plot(Ns, G, 'o-', ms=3, color=c, label=f'total depth {100*D:.0f} cm')
        k = co2_props(250, 600)[0]
        axes[1].axhline(k/D, color=c, ls=':', lw=0.9)
        rows += [dict(case='fixed depth', depth_cm=100*D, N=N, gap_mm=1e3*D/(N - 1), G_eq=g)
                 for N, g in zip(Ns, G)]
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Number of sheets N (gap = depth / (N-1))')
    axes[1].set_title('Fixed total depth: dotted = still-gas limit k/D')
    for ax in axes:
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=7.5)
    fig.suptitle('200 um cellulose acetate sheets, CO$_2$ 600 Pa, outer emissivity 0.9')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_phys2_stack_depth.png', dpi=150)
    return pd.DataFrame(rows)


def fig3_optics():
    """Light lost per sheet: Fresnel (refractive index), haze, AR coating."""
    cases = [
        ('n 1.34 (FEP-like), no haze', dict(material='fep_film', sheet_thickness=50e-6)),
        ('cellulose acetate n 1.49, optical grade', dict(material=CA, sheet_thickness=200e-6)),
        ('cellulose acetate n 1.49, cast (Wallner haze)', dict(material='cellulose_acetate', sheet_thickness=200e-6)),
        ('polycarbonate n 1.59 (Wallner haze)', dict(material='pc_wallner', sheet_thickness=200e-6)),
        ('cellulose acetate optical + AR (R x 0.25)', dict(material=CA, sheet_thickness=200e-6, ar=True)),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    rows = []
    Ns = np.arange(1, 21)
    for (lab, kw), c in zip(cases, ['C9', 'C0', 'C1', 'C7', 'C3']):
        tau = [OpticsTable(make_stack(N, eps_outer=0.9, **kw)).T_normal for N in Ns]
        ax.plot(Ns, tau, 'o-', ms=3, color=c, label=lab)
        rows += [dict(case=lab, N=N, tau_normal=t) for N, t in zip(Ns, tau)]
    for n, ls in ((1.49, ':'),):
        r = ((n - 1)/(n + 1))**2
        ax.plot(Ns, (1 - r)/(1 + (2*Ns - 1)*r), 'k', ls=ls, lw=0.9,
                label='closed form (1-r)/(1+(2N-1)r), n 1.49')
    ax.set_xlabel('Number of sheets N')
    ax.set_ylabel(r'Normal-incidence transmissivity $\tau$')
    ax.set_ylim(0.3, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title('Transparency depends on sheet count, not gap width')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_phys3_optics.png', dpi=150)
    return pd.DataFrame(rows)


def fig4_materials():
    """IR opacity vs sheet thickness, and the resulting stack G and tau, per material."""
    mats = [(CA, 'cellulose acetate (optical)', 'C0'), ('pmma_wallner', 'PMMA', 'C2'),
            ('pc_wallner', 'polycarbonate', 'C7'), ('pet_wallner', 'PET', 'C1')]
    th = np.logspace(np.log10(10e-6), np.log10(2e-3), 30)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    rows = []
    for m, lab, c in mats:
        eps = [sheet_ir(m, t)[0] for t in th]
        tir = [sheet_ir(m, t)[1] for t in th]
        G = [steady_state(make_stack(8, m, t, gap=0.020)).G_eq for t in th]
        tau = [OpticsTable(make_stack(8, m, t, gap=0.020)).T_normal for t in th]
        axes[0].semilogx(th*1e6, tir, color=c, label=lab)
        axes[1].semilogx(th*1e6, G, color=c, label=lab)
        axes[2].semilogx(th*1e6, tau, color=c, label=lab)
        rows += [dict(material=m, sheet_um=t*1e6, eps_ir=e, t_ir=ti, G_eq_8x20mm=g, tau_8=ta)
                 for t, e, ti, g, ta in zip(th, eps, tir, G, tau)]
    axes[0].set_ylabel('IR transmittance of one sheet')
    axes[1].set_ylabel('$G_{eq}$, 8 sheets, 20 mm gaps')
    axes[2].set_ylabel(r'$\tau$, 8 sheets')
    for ax in axes:
        ax.set_xlabel('Sheet thickness [um]')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=7.5)
    axes[0].set_title('Thin films leak thermal IR (Wallner 1999 fits)')
    axes[1].set_title('...which bypasses the gaps')
    axes[2].set_title('Transparency: index + haze, not thickness')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_phys4_materials.png', dpi=150)
    return pd.DataFrame(rows)


def fig5_tradeoff():
    """tau vs G_eq for each gap width (sheet count runs along each curve)."""
    hm_path = OUT / 'base_heatmap.csv'
    hm = pd.read_csv(hm_path) if hm_path.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    rows = []
    variants = [('plain sheets', {}), ('AR-coated, one low-e face per gap', dict(lowe_in_gaps=True, ar=True))]
    for ax, (vlab, extra) in zip(axes, variants):
        if hm is not None:
            h = hm[hm.eps_out == 0.9].pivot(index='tau', columns='G', values='H')
            Gs, taus = h.columns.values, h.index.values
            Ge = np.concatenate([[Gs[0] - (Gs[1]-Gs[0])/2], (Gs[1:]+Gs[:-1])/2, [Gs[-1] + (Gs[-1]-Gs[-2])/2]])
            te = np.concatenate([[taus[0] - 0.05], (taus[1:]+taus[:-1])/2, [taus[-1] + 0.05]])
            pc = ax.pcolormesh(Ge, te, h.values, cmap='inferno', vmin=0, vmax=1, shading='flat', alpha=0.85)
        for gap, c in ((0.005, 'C0'), (0.010, 'C1'), (0.020, 'C2'), (0.050, 'C9'), (0.100, 'C4')):
            Ns = np.arange(2, 16)
            pts = []
            for N in Ns:
                st = make_stack(N, CA, 200e-6, gap=gap, **extra)
                pts.append((steady_state(st).G_eq, OpticsTable(st).T_normal))
            G, tau = np.array(pts).T
            ax.plot(G, tau, 'o-', ms=3, color=c, label=f'{1e3*gap:.0f} mm gaps')
            for N, g, t in zip(Ns, G, tau):
                if N in (2, 4, 6, 8, 12) and 0.3 < g < 3:
                    ax.annotate(int(N), (g, t), fontsize=7, color='w', xytext=(3, 3),
                                textcoords='offset points')
            rows += [dict(variant=vlab, gap_mm=1e3*gap, N=N, G_eq=g, tau=t)
                     for N, g, t in zip(Ns, G, tau)]
        ax.set_xlim(0.3, 3.0)
        ax.set_ylim(0.3, 0.97)
        ax.set_xlabel('$G_{eq}$ [W m$^{-2}$ K$^{-1}$]')
        ax.set_title(f'200 um cellulose acetate, {vlab}')
        ax.legend(fontsize=7.5, loc='lower right')
    axes[0].set_ylabel(r'$\tau$ (normal)')
    if hm is not None:
        fig.colorbar(pc, ax=axes, label='Fraction of year 3 at 4-40 C, 30 N (base slab model)')
    fig.savefig(OUT / 'fig_phys5_tradeoff.png', dpi=150, bbox_inches='tight')
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    t1 = fig1_gap_width()
    t1.to_csv(OUT / 'phys_gap_width.csv', index=False)
    print(t1.round(2).to_string(index=False))
    t2 = fig2_stack_depth()
    t2.to_csv(OUT / 'phys_stack_depth.csv', index=False)
    print(t2[(t2.case == 'fixed depth') & t2.N.isin([2, 3, 5, 9, 17, 33])].round(3).to_string(index=False))
    fig3_optics().to_csv(OUT / 'phys_optics.csv', index=False)
    t4 = fig4_materials()
    t4.to_csv(OUT / 'phys_materials.csv', index=False)
    t5 = fig5_tradeoff()
    t5.to_csv(OUT / 'phys_tradeoff.csv', index=False)
    print(t5[t5.N.isin([4, 8])].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
