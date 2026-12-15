"""
Webapp: DMM brine freezing in the pond (notes/DECISIONS.md W8).

The snapshot freezes the pond at one melting point, -6.39 C (water activity 0.94),
and uses activity 0.94 for vapour at every temperature. Here the pond is DMM brine
at 80X (Devon, 2026-12-09: 3.2 kg regolith per litre of water, pore-filling
permafrost), frozen at equilibrium with the curve in DMM_freezing_results/
(PHREEQC + FREZCHEM-ClO4, variant NO3_as_Cl):

    liquid fraction f(T) = min(1, 80 * liquid_pct_per_X(T) / 100)

First ice at -1.7 C, half frozen at -3.4 C, 95 % frozen at -21.8 C. The data end
at -25 C (solver limit). Below that, log f is extended linearly to the NaClO4
eutectic, -34 C, where the rest freezes (ASSUMED). Water bound in salt hydrates
(about 5 % at 80X below -10 C) is counted as ice, with the latent heat of ice.

Phase step: each water node keeps C T + L w f_liq fixed (the liquid holds the
latent heat, as latent_stored() counts it) and moves to the equilibrium f(T).
Enthalpy is piecewise linear in T on the curve's table, so the new state is one
interpolation, no iteration. The eutectic is a vertical step in that table.

Vapour over the pond: with ice present the brine is in equilibrium with ice, so
p = psat_ice(T). With no ice, p = AW_LIQ psat_liq(T), AW_LIQ 0.984 (80X at 0 C,
DMM_freezing_results; matches psat_ice/psat_liq at -1.7 C, so p is continuous).

Sealed Mars runs only. The snapshot's run loop calls module functions of
greenhouse_model for the phase step and the sealed vapour step; run() swaps in the
brine versions for its duration and restores them after.
"""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

import greenhouse_model as GM
from greenhouse_model import _psat_liq, _psat_ice
from ml_reflect import ReflectImplicitModel

X0 = 80.0
VARIANT = 'NO3_as_Cl'
AW_LIQ = 0.984
T_EUTECTIC_C = -34.0              # ASSUMED, pure NaClO4 in the FREZCHEM database
CURVE_CSV = Path(__file__).resolve().parents[2] / 'DMM_freezing_results' / 'per_unit_strength_curve.csv'


def build_curve(x0=X0, variant=VARIANT):
    d = pd.read_csv(CURVE_CSV)
    d = d[d.variant == variant].sort_values('T_C')
    Td = d.T_C.to_numpy(float)
    fd = np.minimum(1.0, x0*d.liquid_pct_per_X.to_numpy(float)/100.0)
    keep = np.r_[True, fd[:-1] < 1.0]               # drop the flat part above first ice
    Td, fd = Td[keep], fd[keep]
    s = (np.log(fd[1]) - np.log(fd[0]))/(Td[1] - Td[0])
    T_ext = np.arange(T_EUTECTIC_C, Td[0] - 1e-9, 0.5)
    f_ext = fd[0]*np.exp(s*(T_ext - Td[0]))
    T = np.r_[-273.0, T_EUTECTIC_C, T_ext, Td, 200.0] + 273.15
    f = np.r_[0.0, 0.0, f_ext, fd, 1.0]
    return T, f


T_TAB, F_TAB = build_curve()
T_FIRST_ICE = float(T_TAB[np.argmax(F_TAB >= 1.0)])


def f_eq(T):
    """Equilibrium liquid fraction at T (K). Below the eutectic 0."""
    return np.interp(T, T_TAB, F_TAB)


def brine_phase_step(T, water_nodes, frac_ice, frac_liq, water_mass, rho, cp, dx,
                     latent_heat_fusion, *args, do_vapor_exchange=False, **kw):
    """Equilibrium freeze/thaw on the DMM curve. Same call and return as
    greenhouse_model.water_phase_change_step (sealed runs: no vapour exchange)."""
    if do_vapor_exchange:
        raise NotImplementedError('brine model: sealed runs only')
    idx = np.asarray(water_nodes)
    w = water_mass[idx]
    wet = w > 0.0
    frac_ice[idx[~wet]] = 0.0
    frac_liq[idx[~wet]] = 0.0
    Ti = T[idx]
    move = wet & (np.abs(f_eq(Ti) - frac_liq[idx]) > 1e-12)
    for i in idx[move]:
        C = rho[i]*cp[i]*dx[i]
        Lw = latent_heat_fusion*water_mass[i]
        H0 = C*T[i] + Lw*frac_liq[i]
        H_tab = C*T_TAB + Lw*F_TAB
        f = float(np.interp(H0, H_tab, F_TAB))
        T[i] = (H0 - Lw*f)/C
        frac_liq[i] = f
        frac_ice[i] = 1.0 - f
    return T, 0.0


def brine_psat(T, frac_ice):
    """Vapour pressure over the pond surface node (Pa)."""
    return _psat_ice(T) if frac_ice > 0.0 else AW_LIQ*_psat_liq(T)


def brine_sealed_vapor_step(T, i_surface, frac_ice, frac_liq, water_mass, rho, cp, dx,
                            m_h2o_air, T_air, V_air, latent_heat_evap, latent_heat_subl,
                            water_activity, eps_band=0.05, n_iter=2, max_evap_mass=None):
    """greenhouse_model.sealed_vapor_equilibrium_step with the brine vapour pressure.
    Water leaves (or condenses onto) the liquid when there is liquid, else the ice."""
    if V_air <= 0.0:
        return T, 0.0
    dM_total = 0.0
    m_air = float(m_h2o_air)
    evap_budget = np.inf if max_evap_mass is None else max(0.0, float(max_evap_mass))
    for _ in range(int(n_iter)):
        Ts = float(T[i_surface])
        p_eq = brine_psat(Ts, frac_ice[i_surface])
        from_liq = frac_liq[i_surface] > 0.0 or frac_ice[i_surface] <= 0.0
        L = latent_heat_evap if from_liq else latent_heat_subl
        dM = (p_eq*V_air/(GM.R_GAS*T_air))*GM.M_H2O - m_air
        m_old = float(water_mass[i_surface])
        m_ice = frac_ice[i_surface]*m_old
        m_liq = frac_liq[i_surface]*m_old
        if dM > 0.0:
            dM = 0.0 if (m_old <= 0.0 or evap_budget <= 0.0) else \
                min(dM, m_liq if from_liq else m_ice, evap_budget)
        else:
            dM = max(dM, -m_air)
        if abs(dM) < 1e-12:
            break
        if from_liq:
            m_liq -= dM
        else:
            m_ice -= dM
        m_liq, m_ice = max(m_liq, 0.0), max(m_ice, 0.0)
        m_air += dM
        if dM > 0.0:
            evap_budget -= dM
        m_new = m_old - dM
        water_mass[i_surface] = m_new
        frac_ice[i_surface] = m_ice/m_new if m_new > 0.0 else 0.0
        frac_liq[i_surface] = m_liq/m_new if m_new > 0.0 else 0.0
        Cs = rho[i_surface]*cp[i_surface]*dx[i_surface]
        if Cs > 0.0:
            T[i_surface] -= dM*L/Cs
        dM_total += dM
    return T, dM_total


@contextmanager
def _brine_functions():
    saved = GM.water_phase_change_step, GM.sealed_vapor_equilibrium_step
    GM.water_phase_change_step = brine_phase_step
    GM.sealed_vapor_equilibrium_step = brine_sealed_vapor_step
    try:
        yield
    finally:
        GM.water_phase_change_step, GM.sealed_vapor_equilibrium_step = saved


class BrineModel(ReflectImplicitModel):
    """Implicit step, pond reflection, albedo by state (W2, W4, W6) and DMM brine (W8)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if not self.sealed or self.earth is not None:
            raise ValueError('brine model: sealed Mars runs only')
        if self.condense_inner:
            raise NotImplementedError('brine model: condensing inner link not supported')
        self.water_activity = AW_LIQ
        self.melt_temperature = T_FIRST_ICE         # used for the warm-start check only

    def _surface_eq_vapor_pressure(self, i_node, T_node, eps_band=0.05):
        if i_node is None:
            return 0.0
        return brine_psat(T_node, self.frac_ice[i_node])

    def run(self, *args, **kw):
        with _brine_functions():
            return super().run(*args, **kw)
