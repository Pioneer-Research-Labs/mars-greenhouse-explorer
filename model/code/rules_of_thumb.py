"""
Rules of thumb for multilayer non-insulating envelopes, and a calculator.

The three hand rules (calibrated against multilayer.py, see MULTILAYER_PHYSICS.md):

  1. Transparency    T1 = single-sheet transmission.  Lost light that is reflected
                     or back-scattered recycles between sheets; absorbed light does not:
                       clear / hazy sheets:  tau ~ T1 / (T1 + N (1 - T1))
                       absorbing sheets:     tau ~ (T1/T_F)^N * T_F / (T_F + N (1 - T_F)),
                                             T_F = 0.925 (Fresnel-only, n~1.5)
                     They agree near the Fresnel limit.  Quick version tau ~ T1^N
                     is fine up to ~4 sheets.  (Absorbed light partly heats the
                     greenhouse anyway, so absorbing sheets cost less than tau suggests.)
  2. Per-gap heat    h    ~ 2.8 eps_eff + 11 / d_mm      [W/m2/K]
                     eps_eff = 1 / (1/eps1 + 1/eps2 - 1)  (0.82 plain polymer; ~0.15 one low-e face)
                     valid: CO2 at Mars pressure, gaps 3-100 mm, sheets IR-opaque (>~0.3 mm)
  3. Stack           G    ~ h / (N - 1)
  Then look up habitability H(tau, G) on the base-model map for the latitude and
  outer emissivity (outputs/base_heatmap*.csv).

Usage:
  python rules_of_thumb.py --N 3 --T1 0.90 --thick 2 --gap 10
        [--eps-gap 0.9] [--eps-out 0.9] [--lat 30]
      -> hand estimate, full-model check, and habitability
  python rules_of_thumb.py --figs     -> outputs/fig_rules_of_thumb.png, fig_rule1..4_*.png,
                                        fig_rule4_min_transparency_lat30/40.png, fig_band_edges.png
  python rules_of_thumb.py --tables
      -> best achievable habitability vs T1 / gap / gap emissivity, per map
         (outputs/rules_best_H.csv)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from multilayer import (Sheet, Gap, Stack, OpticsTable, steady_state, LOWE_OPTICS)

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
RAD_COEF, GAS_COEF = 2.84, 11.2          # fit to steady_state over N 2-16, d 3-100 mm
SS_REF = {30: dict(T_amb=209.0, I_sky=37.0), 40: dict(T_amb=205.6, I_sky=31.2)}
MAPS = {(30, 0.9): ('base_heatmap.csv', 0.9), (30, 0.2): ('base_heatmap.csv', 0.2),
        (40, 0.9): ('base_heatmap_lat40.csv', 0.9)}


# ---------------------------------------------------------------- hand rules
def eps_eff(e1, e2):
    return 1.0/(1.0/e1 + 1.0/e2 - 1.0)


def h_gap_rule(d_mm, e1=0.9, e2=0.9):
    return RAD_COEF*eps_eff(e1, e2) + GAS_COEF/d_mm


def G_rule(N, d_mm, e1=0.9, e2=0.9):
    return h_gap_rule(d_mm, e1, e2)/(N - 1)


T_FRESNEL = 0.925        # reflection-only transmission of one uncoated n~1.49 sheet


def tau_rule(T1, N, n_lowe_coatings=0, T_F=T_FRESNEL, loss='scatter'):
    """
    Stack transmission from single-sheet T1.  Light reflected or back-scattered
    by one sheet is partly sent back down by the sheets above (it recycles);
    absorbed light is not.
      loss='scatter' (clear polymer haze, reflection):  tau ~ T1 / (T1 + N (1 - T1))
      loss='absorb'  (tinted / NIR-absorbing sheets):   tau ~ (T1/T_F)^N * T_F/(T_F + N(1 - T_F))
    The two agree for sheets near the Fresnel limit (T1 ~ T_F).  Each low-e
    coating multiplies by its transmission.
    """
    coat = LOWE_OPTICS['T']**n_lowe_coatings
    if loss == 'scatter':
        return T1/(T1 + N*(1.0 - T1)) * coat
    T_F = max(T_F, T1)
    return (T1/T_F)**N * T_F/(T_F + N*(1.0 - T_F)) * coat


def tau_rule_simple(T1, N):
    return T1**N


# ---------------------------------------------------------------- full model
A_SOL_CLEAR = 5.0        # 1/m: Wallner 1999 bound (< 10/m) for clear polymer films


def sheet_loss_for(T1, n, thick, loss='scatter'):
    """
    (a_sol [1/m], scatter_back) that make one uncoated sheet transmit T1.
    The loss beyond Fresnel reflection is either
      'scatter': back-scattered out of the stack (lost), with a clear-polymer
                 bulk absorption A_SOL_CLEAR -- matches the habitability maps,
                 which treat lost light as gone, and Wallner's finding that
                 scattering dominates clear films;
      'absorb' : absorbed in the sheet, so it heats the stack.
    """
    sheet = lambda a, s: Sheet(n, thick, a, 0.2, 1200., 1300., 0.9, 0.9, scatter_back=s)
    T = lambda a, s: OpticsTable(Stack([sheet(a, s)], [])).T_normal
    if T(0.0, 0.0) < T1:
        raise ValueError(f'T1={T1} exceeds the uncoated Fresnel limit {T(0.0, 0.0):.3f} for n={n}')
    if loss == 'scatter' and T(A_SOL_CLEAR, 0.0) >= T1:
        return A_SOL_CLEAR, brentq(lambda s: T(A_SOL_CLEAR, s) - T1, 0.0, 0.9)
    # absorbing sheets, or a clear sheet cleaner than A_SOL_CLEAR allows
    return brentq(lambda a: T(a, 0.0) - T1, 0.0, 5000.0), 0.0


def full_model_stack(N, T1, thick_mm, gap_mm, eps_gap=0.9, eps_out=0.9, n=1.49,
                     loss='scatter'):
    """Stack of IR-opaque sheets (emissivity 0.9) with the given single-sheet T1
    (uncoated).  eps_gap < 0.9 puts one low-e face (with LOWE_OPTICS penalty) in
    each gap.  loss: where light beyond Fresnel goes, see sheet_loss_for()."""
    thick = thick_mm*1e-3
    a, s = sheet_loss_for(T1, n, thick, loss)
    sheets = []
    for i in range(N):
        et, eb, coats = 0.9, 0.9, 0
        if i == 0:
            et = eps_out
            coats += int(eps_out < 0.5)
        if i > 0 and eps_gap < 0.9:
            et, coats = eps_gap, coats + 1
        sheets.append(Sheet(n, thick, a, 0.2, 1200., 1300., et, eb, coatings=coats,
                            scatter_back=s))
    return Stack(sheets, [Gap(gap_mm*1e-3) for _ in range(N - 1)])


# ---------------------------------------------------------------- habitability
def load_map(lat, eps_out):
    fname, eps = MAPS[(lat, eps_out)]
    hm = pd.read_csv(OUT/fname)
    h = hm[hm.eps_out == eps].pivot(index='tau', columns='G', values='H')
    return RegularGridInterpolator((h.columns.values, h.index.values), h.values.T,
                                   bounds_error=False, fill_value=np.nan), h


def H_at(interp, G, tau):
    return float(interp([[G, tau]])[0])


def best_band(h):
    """For each tau row of the map: G at peak H, and the G range with H >= half the map peak."""
    rows, Hmax = [], np.nanmax(h.values)
    for tau, row in h.iterrows():
        ok = row[row >= 0.5*Hmax]
        rows.append(dict(tau=tau, G_best=row.idxmax(), H_best=row.max(),
                         G_lo=ok.index.min() if len(ok) else np.nan,
                         G_hi=ok.index.max() if len(ok) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- reporting
def check(args):
    N, T1, t, d = args.N, args.T1, args.thick, args.gap
    coats = (N - 1)*int(args.eps_gap < 0.9) + int(args.eps_out < 0.5)
    tau_h = tau_rule(T1, N, coats)
    G_h = G_rule(N, d, 0.9, args.eps_gap)
    st = full_model_stack(N, T1, t, d, args.eps_gap, args.eps_out)
    tau_f = OpticsTable(st).T_normal
    G_f = steady_state(st, **SS_REF[args.lat]).G_eq
    print(f'Design: {N} sheets, T1 {T1}, {t} mm thick, {d} mm gaps, gap-face eps {args.eps_gap}, '
          f'outer eps {args.eps_out}, {args.lat} N')
    print(f'  hand rules : tau {tau_h:.3f}   h_gap {h_gap_rule(d, 0.9, args.eps_gap):.2f}   G {G_h:.3f}')
    print(f'  full model : tau {tau_f:.3f}                G_eq {G_f:.3f}')
    try:
        interp, h = load_map(args.lat, args.eps_out)
    except (KeyError, FileNotFoundError):
        print('  (no habitability map for this latitude / outer emissivity yet)')
        return
    band = best_band(h)
    b = band.iloc[(band.tau - tau_f).abs().argsort().iloc[0]]
    H = H_at(interp, G_f, tau_f)
    if not np.isfinite(H) and G_f > h.columns.max():
        H_txt = f'~0 (G beyond the map edge {h.columns.max()}: too cold)'
    else:
        H_txt = f'{H:.2f}'
    G_edge, _, _ = band_edge(args.lat, args.eps_out)
    print(f'  habitable-edge rule (>= 50% of year): needs G <= {float(G_edge(tau_f)):.2f} '
          f'at tau {tau_f:.2f}')
    print(f'  habitability (map): H = {H_txt}'
          f'   [nearest map row tau {b.tau}: best G {b.G_best}, H {b.H_best:.2f}; '
          f'useful G range {b.G_lo}-{b.G_hi}]')
    print(f'  G needs to fall by about x{G_f/b.G_best:.1f} to reach the best band'
          if G_f > b.G_hi else '  G is within or below the useful band')


def tables():
    rows = []
    for (lat, eps_out) in MAPS:
        try:
            interp, h = load_map(lat, eps_out)
        except FileNotFoundError:
            continue
        print(f'\n=== {lat} N, outer emissivity {eps_out}: habitable band ===')
        print(best_band(h).round(2).to_string(index=False))
        for T1 in (0.85, 0.88, 0.90, 0.92, 0.95, 0.98):
            for d in (5, 10, 20, 50):
                for eg in (0.9, 0.15):
                    best = (np.nan, None, None, None)
                    for N in range(2, 21):
                        coats = (N - 1)*int(eg < 0.9) + int(eps_out < 0.5)
                        tau, G = tau_rule(T1, N, coats), G_rule(N, d, 0.9, eg)
                        H = H_at(interp, G, tau)
                        if np.isfinite(H) and not (H <= best[0]):
                            best = (H, N, tau, G)
                    rows.append(dict(lat=lat, eps_out=eps_out, T1=T1, gap_mm=d,
                                     gap_face_eps=eg, H_best=best[0], N_best=best[1],
                                     tau=best[2], G=best[3]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'rules_best_H.csv', index=False)
    for (lat, eps_out), d in df.groupby(['lat', 'eps_out']):
        for eg, dd in d.groupby('gap_face_eps'):
            print(f'\nBest H (sheets) -- {lat} N, outer eps {eps_out}, gap faces eps {eg}')
            t = dd.assign(cell=[f'{h:.2f} ({int(n)})' if np.isfinite(h) else '-'
                                for h, n in zip(dd.H_best, dd.N_best.fillna(0))])
            print(t.pivot(index='T1', columns='gap_mm', values='cell').to_string())


def band_edge(lat, eps_out=0.9, H_target=0.5, deg=2):
    """
    Cold edge of the habitable region on a latitude's map: for each tau row, the
    largest G that still gives H >= H_target (interpolated in log G between map
    columns), smoothed by a polynomial fit G_edge(tau).  Designs with
    G <= G_edge(tau) are habitable at least H_target of the year (unless they
    overshoot the hot edge, which minimum-transparency designs do not).
    Returns (G_edge function, fitted coefficients, edge points DataFrame).
    """
    _, h = load_map(lat, eps_out)
    pts = []
    for tau, row in h.iterrows():
        G, H = row.index.values.astype(float), row.values
        above = np.where(H >= H_target)[0]
        if not len(above) or above.max() == len(G) - 1:
            continue                        # no crossing inside the map for this row
        j = above.max()
        f = (H[j] - H_target)/(H[j] - H[j+1])
        pts.append(dict(tau=tau, G_edge=float(np.exp(np.log(G[j]) + f*np.log(G[j+1]/G[j])))))
    pts = pd.DataFrame(pts)
    coef = np.polyfit(pts.tau, pts.G_edge, deg)
    lo, hi = pts.tau.min() - 0.02, min(0.97, pts.tau.max() + 0.05)

    def G_edge(tau):
        tau = np.asarray(tau, float)
        return np.where((tau >= lo) & (tau <= hi), np.polyval(coef, tau), np.nan)
    return G_edge, coef, pts


def min_T1_edge(h, G_edge, N_max=30):
    """Smallest single-sheet T1 for which some N <= N_max has
    G = h/(N-1) <= G_edge(tau(T1, N)).  Returns (T1, N) or (nan, None)."""
    Ns = np.arange(2, N_max + 1)

    def margin(T1):
        m = G_edge(tau_rule(T1, Ns)) - h/(Ns - 1)
        m = np.where(np.isfinite(m), m, -10.0)
        k = int(m.argmax())
        return m[k], int(Ns[k])
    # Very clear sheets push tau past the fitted edge's range, so the margin is
    # not monotone up to T1 = 1: scan for the first feasible T1, then refine.
    grid = np.arange(0.50, 0.9995, 0.005)
    ok = [margin(t)[0] >= 0 for t in grid]
    if not any(ok):
        return np.nan, None
    i = ok.index(True)
    if i == 0:
        return grid[0], margin(grid[0])[1]
    T1 = brentq(lambda t: margin(t)[0], grid[i - 1], grid[i], xtol=1e-5)
    return T1, margin(T1 + 1e-6)[1]


GAP_MARKS = [(5, 0.9, 'plain 5 mm'), (10, 0.9, 'plain 10 mm'), (20, 0.9, 'plain 20 mm'),
             (50, 0.9, 'plain 50 mm'), (5, 0.15, 'low-e 5 mm'), (10, 0.15, 'low-e 10 mm'),
             (20, 0.15, 'low-e 20 mm'), (50, 0.15, 'low-e 50 mm')]


def plot_rule4(ax, lat, eps_out=0.9, H_target=0.5, resolved=None):
    """
    Rule 4 on one axis: minimum single-sheet T1 to reach H_target at a latitude,
    as a function of per-gap conductance h.  Same layout for every latitude.
    resolved: optional DataFrame with h_rule, T1_threshold, config (measured points).
    """
    G_edge, _, _ = band_edge(lat, eps_out, H_target)
    hs = np.linspace(0.3, 7.0, 140)
    res = [min_T1_edge(h, G_edge) for h in hs]
    res8 = [min_T1_edge(h, G_edge, N_max=8) for h in hs]
    ax.plot(hs, [r[0] for r in res], 'k', lw=2, label='minimum T1, any N (up to 30)')
    ax.plot(hs, [r[0] for r in res8], 'k--', lw=1.4, label='minimum T1 with at most 8 sheets')
    last_N = None
    for h, r in zip(hs[::14], res[::14]):
        if r[1] and r[1] != last_N and np.isfinite(r[0]) and r[0] > 0.70:
            ax.annotate(f'N={r[1]}', (h, r[0]), fontsize=7, xytext=(0, -12),
                        textcoords='offset points', ha='center')
            last_N = r[1]
    for dm, eg, lab in GAP_MARKS:            # plain labels at the bottom, low-e at the top
        h, plain = h_gap_rule(dm, 0.9, eg), eg >= 0.9
        c = 'k' if plain else 'C0'
        ax.axvline(h, color=c, lw=0.6, ls=':')
        ax.text(h, 0.705 if plain else 0.995, lab, rotation=90, fontsize=7, color=c,
                va='bottom' if plain else 'top', ha='right')
    ax.axhline(0.925, color='C3', lw=0.8, ls='--')
    ax.text(0.12, 0.928, 'uncoated n 1.49 limit (Fresnel)', fontsize=7, color='C3',
            ha='left', va='bottom')
    if resolved is not None:
        labelled = set()
        for _, r in resolved.iterrows():
            if np.isfinite(r.T1_threshold):
                y, mk, txt, key = r.T1_threshold, 'o', f'{r.config}: {r.T1_threshold:.3f}', 'hit'
            else:                                   # already >= target at the lowest T1 tested
                y = min(r.H_by_T1)
                mk, txt, key = 'v', f'{r.config}: below {y:.3f}', 'below'
            lab = {'hit': 'sheet-resolved 3-year runs (best of tested N)',
                   'below': 'resolved: threshold below lowest T1 tested'}[key]
            ax.plot(r.h_rule, y, mk, color='C3', ms=7, label=None if key in labelled else lab)
            labelled.add(key)
            ax.annotate(txt, (r.h_rule, y), xytext=(7, -3), textcoords='offset points',
                        fontsize=7.5, color='C3')
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0.70, 1.0)
    ax.set_xlabel('h per gap [W m$^{-2}$ K$^{-1}$]  (from Rule 2)')
    ax.set_ylabel('Single-sheet transmission T1 needed')
    ax.set_title(f'{lat} N, outer eps {eps_out}: T1 needed for >= {H_target:.0%} of the year habitable',
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    return pd.DataFrame([dict(lat=lat, h_gap=h, T1_min=a[0], N=a[1], T1_min_8=b[0], N_8=b[1])
                         for h, a, b in zip(hs, res, res8)])


def fig_rule4(lat, eps_out=0.9, resolved=None, suffix=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.9))
    df = plot_rule4(ax, lat, eps_out, resolved=resolved)
    fig.tight_layout()
    fig.savefig(OUT/f'fig_rule4_min_transparency_lat{lat}{suffix}.png', dpi=150)
    plt.close(fig)
    return df


def fig_band_edges():
    """Where Rule 4 comes from: map, cold-edge points, and the smooth fit."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, lat in zip(axes, (30, 40)):
        _, h = load_map(lat, 0.9)
        G, tau = h.columns.values.astype(float), h.index.values
        Ge = np.concatenate([[G[0]*0.9], np.sqrt(G[1:]*G[:-1]), [G[-1]*1.1]])
        te = np.concatenate([[tau[0] - 0.05], (tau[1:] + tau[:-1])/2, [tau[-1] + 0.05]])
        pc = ax.pcolormesh(Ge, te, h.values, cmap='inferno', vmin=0, vmax=1, shading='flat')
        fn, coef, pts = band_edge(lat)
        ax.plot(pts.G_edge, pts.tau, 'o', color='C0', ms=7, label='cold edge of H >= 50% (per map row)')
        tt = np.linspace(pts.tau.min() - 0.02, min(0.97, pts.tau.max() + 0.05), 100)
        ax.plot(fn(tt), tt, color='C0', lw=2,
                label='fit  G = ' + ' '.join(f'{c:+.2f}' + ('$\\tau^2$' if i == 0 else '$\\tau$' if i == 1 else '')
                                            for i, c in enumerate(coef)))
        ax.set_xscale('log')
        ticks = [t for t in (0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0) if Ge[0] <= t <= Ge[-1]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t:g}' for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel('G [W m$^{-2}$ K$^{-1}$]')
        ax.set_ylabel(r'$\tau$')
        ax.set_title(f'{lat} N, outer eps 0.9: habitable fraction and its cold edge', fontsize=10)
        ax.legend(fontsize=7.5, loc='lower right')
    fig.colorbar(pc, ax=axes, label='Fraction of year 3 at 4-40 C (base slab model)')
    fig.savefig(OUT/'fig_band_edges.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def figs():
    """Rule-of-thumb graphs, each rule drawn as a line with full-model points."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) transparency
    ax = axes[0, 0]
    Ns = np.arange(1, 13)
    for T1, c in ((0.98, 'C3'), (0.95, 'C1'), (0.92, 'C2'), (0.90, 'C0'), (0.85, 'C4')):
        ax.plot(Ns, tau_rule(T1, Ns, loss='scatter'), color=c, label=f'T1 = {T1}')
        if T1 < 0.925:
            ax.plot(Ns, tau_rule(T1, Ns, loss='absorb'), color=c, ls='--', lw=1.0)
            ax.plot(Ns, [OpticsTable(full_model_stack(N, T1, 2.0, 20.0, loss='scatter')).T_normal
                         for N in Ns], 'o', color=c, ms=4)
            ax.plot(Ns, [OpticsTable(full_model_stack(N, T1, 2.0, 20.0, loss='absorb')).T_normal
                         for N in Ns], 'x', color=c, ms=4)
    ax.plot([], [], 'ko', ms=4, label='model: loss scattered/reflected')
    ax.plot([], [], 'kx', ms=4, label='model: loss absorbed')
    ax.plot([], [], 'k--', lw=1.0, label='rule, absorbing sheets')
    ax.set_xlabel('Number of sheets N')
    ax.set_ylabel(r'Stack transmissivity $\tau$')
    ax.set_title(r'Rule 1: solid $T_1/(T_1+N(1-T_1))$ (scattering), dashed: absorbing', fontsize=10)
    ax.text(0.98, 0.98, 'T1 > 0.925 needs AR coating at n 1.49\n(Fresnel limit), so no dots',
            transform=ax.transAxes, ha='right', va='top', fontsize=7.5)

    # (b) per-gap conductance
    ax = axes[0, 1]
    d = np.logspace(np.log10(3), 2, 100)
    for (e1, e2, lab), c in zip(((0.9, 0.9, 'plain faces (eps_eff 0.82)'),
                                 (0.9, 0.5, 'one face eps 0.5 (eps_eff 0.47)'),
                                 (0.9, 0.15, 'one low-e face (eps_eff 0.15)'),
                                 (0.15, 0.15, 'both faces low-e (eps_eff 0.08)')),
                                ('k', 'C1', 'C0', 'C9')):
        ax.semilogx(d, h_gap_rule(d, e1, e2), color=c, label=lab)
        pts = []
        for dm in (3, 5, 10, 20, 50, 100):
            sheets = [Sheet(1.49, 0.002, 5.0, 0.2, 1200., 1300., 0.9, e1),
                      Sheet(1.49, 0.002, 5.0, 0.2, 1200., 1300., e2, 0.9)]
            pts.append(steady_state(Stack(sheets, [Gap(dm*1e-3)]), **SS_REF[30]).G_eq)
        ax.semilogx((3, 5, 10, 20, 50, 100), pts, 'o', color=c, ms=4)
    ax.axhline(RAD_COEF*eps_eff(0.9, 0.9), color='k', ls=':', lw=0.8)
    ax.set_xlabel('Gap width [mm]')
    ax.set_ylabel('h per gap [W m$^{-2}$ K$^{-1}$]')
    ax.set_ylim(0, 7)
    ax.set_title(r'Rule 2: $h \approx 2.8\,\varepsilon_{eff} + 11/d_{mm}$   (dots: 2-sheet full model)')

    # (c) stack conductance
    ax = axes[1, 0]
    Ns = np.arange(2, 17)
    for dm, c in ((5, 'C0'), (10, 'C1'), (20, 'C2'), (50, 'C3')):
        ax.plot(Ns, G_rule(Ns, dm), color=c, label=f'{dm} mm gaps, plain')
        ax.plot(Ns, [steady_state(full_model_stack(N, 0.90, 2.0, dm), **SS_REF[30]).G_eq
                     for N in Ns], 'o', color=c, ms=4)
    ax.plot(Ns, G_rule(Ns, 20, 0.9, 0.15), color='C9', ls='--', label='20 mm gaps, one low-e face')
    ax.plot(Ns, [steady_state(full_model_stack(N, 0.90, 2.0, 20, eps_gap=0.15), **SS_REF[30]).G_eq
                 for N in Ns], 'o', color='C9', ms=4)
    ax.set_yscale('log')
    ax.set_xlabel('Number of sheets N')
    ax.set_ylabel('$G$ [W m$^{-2}$ K$^{-1}$]')
    ax.set_title('Rule 3: $G \\approx h/(N-1)$   (dots: full model)')

    # (d) minimum sheet transparency vs per-gap conductance, 30 N
    for a in axes.flat[:3]:
        a.grid(alpha=0.3, which='both')
        a.legend(fontsize=7.5, loc='best')
    plot_rule4(axes[1, 1], 30)
    fig.tight_layout()
    fig.savefig(OUT/'fig_rules_of_thumb.png', dpi=150)
    # Same panels, one file each
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    names = ['fig_rule1_transparency.png', 'fig_rule2_gap_conductance.png',
             'fig_rule3_stack_conductance.png', 'fig_rule4_min_transparency.png']
    for a, name in zip(axes.flat, names):
        box = a.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(OUT/name, dpi=150, bbox_inches=box.padded(0.08))
    plt.close(fig)

    # Rule 4 per latitude (same layout), and where the band edges come from
    curves = [fig_rule4(lat) for lat in (30, 40)]
    pd.concat(curves).to_csv(OUT/'rules_min_T1.csv', index=False)
    fig_band_edges()
    for lat in (30, 40):
        fn, coef, pts = band_edge(lat)
        print(f'\n{lat} N cold edge (H >= 50%): G_edge = '
              + ' '.join(f'{c:+.3f}*tau^{2 - i}' for i, c in enumerate(coef))
              + f'   (fit to {len(pts)} map rows, tau {pts.tau.min()}-{pts.tau.max()})')
        for dm, eg, lab in GAP_MARKS:
            h = h_gap_rule(dm, 0.9, eg)
            T1, N = min_T1_edge(h, fn)
            T8, N8 = min_T1_edge(h, fn, N_max=8)
            print(f'  {lab:12s} h {h:4.2f}:  T1 >= {T1:.3f} (N {N})   with <= 8 sheets: '
                  f'{T8:.3f} (N {N8})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int)
    ap.add_argument('--T1', type=float)
    ap.add_argument('--thick', type=float, default=2.0, help='sheet thickness [mm]')
    ap.add_argument('--gap', type=float, default=10.0, help='gap [mm]')
    ap.add_argument('--eps-gap', type=float, default=0.9, help='emissivity of one face per gap')
    ap.add_argument('--eps-out', type=float, default=0.9)
    ap.add_argument('--lat', type=int, default=30, choices=[30, 40])
    ap.add_argument('--tables', action='store_true')
    ap.add_argument('--figs', action='store_true')
    args = ap.parse_args()
    if args.figs:
        figs()
    elif args.tables:
        tables()
    else:
        check(args)


if __name__ == '__main__':
    main()
