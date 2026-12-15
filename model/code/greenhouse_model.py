"""
Mars Greenhouse 1-D Transient Thermal Model -- Consolidated Core
================================================================

Single-file consolidation of the mars_greenhouse package for use as a
starting point for new builds.  Contains all physics, water phase change,
climate lookup, solar sail augmentation, the main MartianGreenhouseModel
class, and the configuration builder.

Dependencies: numpy, scipy, pandas
Optional for saving results: pyarrow

Original source: mars_greenhouse/ package (physics.py, water.py, climate.py,
solar_sail.py, model.py, sweep.py).
"""

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pandas as pd


# ======================================================================
#  SECTION 1 -- Physical Constants
# ======================================================================

SIGMA_SB = 5.670374419e-8       # Stefan-Boltzmann [W m-2 K-4]

# Gas / transport constants (T ~ 230-300 K, low pressure)
CP_CO2 = 846.0                  # J kg-1 K-1
CP_H2O = 1859.0                 # J kg-1 K-1
K_CO2  = 0.015                  # W m-1 K-1
K_H2O  = 0.020                  # W m-1 K-1
R_GAS  = 8.314462618            # J mol-1 K-1  (ideal gas constant)
M_CO2  = 0.04401                # kg mol-1
M_H2O  = 0.018015               # kg mol-1
L_FUS_MOLAR = 6.01e3            # J mol-1  (latent heat of fusion per mole)


# ======================================================================
#  SECTION 2 -- Temperature Conduction (Implicit 1-D Solver)
# ======================================================================

class ImplicitConduction1D:
    """
    1-D implicit thermal conduction with cached LU factorisation.

    Solves the heat equation on a 1-D grid using a fully implicit
    (backward Euler) scheme with Dirichlet boundary conditions at
    both ends.  The tridiagonal coefficient matrix is factorised once
    (via sparse LU) and reused every timestep for speed.

    Parameters
    ----------
    Nx  : int       Number of nodes.
    dx  : array     Control-volume thickness for each node [m].
    dt  : float     Timestep [s].
    k   : array     Thermal conductivity per node [W m-1 K-1].
    rho : array     Density per node [kg m-3].
    cp  : array     Specific heat capacity per node [J kg-1 K-1].
    """

    def __init__(self, Nx, dx, dt, k, rho, cp):
        self.Nx, self.dx, self.dt = Nx, np.asarray(dx, float), float(dt)
        self.k, self.rho, self.cp = map(lambda a: np.asarray(a, float),
                                        (k, rho, cp))
        self.k_int = 2.0*self.k[:-1]*self.k[1:] / (self.k[:-1] + self.k[1:])
        self._build_matrix()
        self._solve = spla.factorized(self.A)

    def _build_matrix(self):
        Nx, dx, dt = self.Nx, self.dx, self.dt
        ki, rho, cp = self.k_int, self.rho, self.cp
        main  = np.zeros(Nx)
        upper = np.zeros(Nx-1)
        lower = np.zeros(Nx-1)

        for i in range(1, Nx-1):
            dxL = 0.5*(dx[i-1] + dx[i])
            dxR = 0.5*(dx[i]   + dx[i+1])
            fac   = dt / (rho[i]*cp[i]*dx[i])
            coefL = fac * ki[i-1] / dxL
            coefR = fac * ki[i]   / dxR
            main[i]    = 1.0 + coefL + coefR
            lower[i-1] = -coefL
            upper[i]   = -coefR

        main[0]  = 1.0
        main[-1] = 1.0
        self.A = sp.diags([lower, main, upper], [-1, 0, 1], format='csc')

    def update_medium(self, *, dx=None, k=None, rho=None, cp=None, dt=None,
                      rebuild=True):
        """Change any subset of physical parameters mid-run."""
        if dx is not None:   self.dx  = np.asarray(dx,  float)
        if k  is not None:   self.k   = np.asarray(k,   float)
        if rho is not None:  self.rho = np.asarray(rho, float)
        if cp is not None:   self.cp  = np.asarray(cp,  float)
        if dt is not None:   self.dt  = float(dt)
        self.k_int = 2.0*self.k[:-1]*self.k[1:] / (self.k[:-1] + self.k[1:])
        if rebuild:
            self.rebuild()

    def rebuild(self):
        """Rebuild A and refresh the cached LU factorisation."""
        self._build_matrix()
        self._solve = spla.factorized(self.A)

    def step(self, T_old, T_top, T_bottom):
        """Advance one implicit time step with Dirichlet BCs."""
        b = np.asarray(T_old, float).copy()
        b[0]  = T_top
        b[-1] = T_bottom
        return self._solve(b)


# ======================================================================
#  SECTION 3 -- Solar Heating (Beer-Lambert)
# ======================================================================

class SolarHeating1D:
    """
    Direct-solar heating through layered materials.

    Each node transmits a fraction tau[i] of the downward beam to the
    next node.  Of the absorbed fraction (1 - tau[i]), only sw_abs_frac[i]
    becomes heat (the rest is scattered/reflected).

    Parameters
    ----------
    Nx          : int       Number of nodes.
    dx          : array     Control-volume thickness [m].
    dt          : float     Timestep [s].
    rho         : array     Density [kg m-3].
    cp          : array     Specific heat [J kg-1 K-1].
    tau         : array     Per-node transmissivity (0-1).
    sw_abs_frac : array     Fraction of extinction that becomes heat.
    """

    def __init__(self, Nx, dx, dt, rho, cp, tau, sw_abs_frac=None):
        self.Nx  = int(Nx)
        self.dx  = np.asarray(dx , float)
        self.dt  = float(dt)
        self.rho = np.asarray(rho, float)
        self.cp  = np.asarray(cp , float)
        self.tau = np.asarray(tau, float)
        self.sw_abs_frac = (np.ones(self.Nx) if sw_abs_frac is None
                            else np.asarray(sw_abs_frac, float))
        self._build_cache()

    def _build_cache(self):
        self.Cnode = self.rho * self.cp * self.dx
        extinct = 1.0 - self.tau
        self.absorb = extinct * self.sw_abs_frac

    def update_medium(self, *, dx=None, rho=None, cp=None, tau=None,
                      sw_abs_frac=None, dt=None):
        if dx  is not None: self.dx  = np.asarray(dx , float)
        if rho is not None: self.rho = np.asarray(rho, float)
        if cp  is not None: self.cp  = np.asarray(cp , float)
        if tau is not None: self.tau = np.asarray(tau, float)
        if sw_abs_frac is not None: self.sw_abs_frac = np.asarray(sw_abs_frac, float)
        if dt  is not None: self.dt  = float(dt)
        self._build_cache()

    def step(self, T, I0_down):
        """Deposit solar energy into each node and return updated T."""
        I_cumulative = I0_down * np.cumprod(np.concatenate([[1.0], self.tau[:-1]]))
        q_abs = self.absorb * I_cumulative
        T += self.dt * q_abs / self.Cnode
        return T


# ======================================================================
#  SECTION 4 -- IR Radiation (Boundary Flux Formulation)
# ======================================================================

def ir_surface_flux(Tsurf, eps, I_in):
    """Net IR flux at the outer envelope surface [W/m2]."""
    if not np.isfinite(Tsurf):
        return 0.0
    Tsurf = np.clip(Tsurf, 100.0, 450.0)
    return eps * (I_in - SIGMA_SB * Tsurf**4)


def ir_gap_flux(T1, T2, eps1, eps2):
    """
    Radiative exchange between two parallel surfaces.
    Returns flux INTO surface 1 [W/m2].  Surface 2 receives -q.
    """
    if not (np.isfinite(T1) and np.isfinite(T2)):
        return 0.0
    T1 = np.clip(T1, 100.0, 450.0)
    T2 = np.clip(T2, 100.0, 450.0)
    eps_eff = 1.0 / (1.0/eps1 + 1.0/eps2 - 1.0)
    return eps_eff * SIGMA_SB * (T2**4 - T1**4)


def apply_boundary_flux(T, idx, q, rho, cp, dt, dx_cell):
    """Apply boundary heat flux [W/m2] to node idx (energy-conserving)."""
    C = rho * cp * dx_cell
    if C <= 0:
        return T
    T[idx] += dt * q / C
    return T


# ======================================================================
#  SECTION 5 -- Gas State Helpers (Sealed Greenhouse Air)
# ======================================================================

def partial_pressure_from_mass(mass, molar_mass, T, V):
    """Ideal gas: p = nRT/V with n = mass/molar_mass."""
    if mass <= 0.0:
        return 0.0
    return (mass / molar_mass) * R_GAS * T / V


def gas_mixture_state(m_co2, m_h2o, T, V):
    """
    Consistent ideal-gas mixture state for the inside-air cell.

    Returns: (p_tot, p_h2o, rho, cp_mix, k_mix)
    """
    p_co2 = partial_pressure_from_mass(m_co2, M_CO2, T, V)
    p_h2o = partial_pressure_from_mass(m_h2o, M_H2O, T, V)
    p_tot = p_co2 + p_h2o

    m_tot = m_co2 + m_h2o
    rho   = m_tot / V if V > 0 else 0.0

    if m_tot > 0.0:
        f_h2o = m_h2o / m_tot
    else:
        f_h2o = 0.0
    f_co2 = 1.0 - f_h2o
    cp_mix = f_co2*CP_CO2 + f_h2o*CP_H2O
    k_mix  = f_co2*K_CO2  + f_h2o*K_H2O

    return p_tot, p_h2o, rho, cp_mix, k_mix


# ======================================================================
#  SECTION 6 -- Mass-Weighted Mixing + Shrinkage After Water Loss
# ======================================================================

def mix_props(p_reg, p_ice, p_liq, m_reg, m_ice, m_liq):
    """
    Compute mixed thermal properties for a regolith-ice-water node.

    Parameters
    ----------
    p_reg, p_ice, p_liq : dicts with keys 'rho', 'cp', 'k'
    m_reg, m_ice, m_liq : mass per unit area [kg m-2]

    Returns
    -------
    dx_new : float   New layer thickness [m].
    props  : dict    Merged rho, cp, k.
    """
    V_reg = m_reg / p_reg['rho']
    V_ice = m_ice / p_ice['rho']
    V_liq = m_liq / p_liq['rho']

    V_tot  = V_reg + V_ice + V_liq
    dx_new = V_tot

    if V_tot == 0.0:
        return 0.0, {'rho': p_reg['rho'], 'cp': p_reg['cp'], 'k': p_reg['k']}

    m_tot = m_reg + m_ice + m_liq
    props = {}
    props['rho'] = m_tot / V_tot
    props['cp']  = (m_reg*p_reg['cp'] + m_ice*p_ice['cp'] + m_liq*p_liq['cp']) / m_tot
    props['k']   = (V_reg*p_reg['k'] + V_ice*p_ice['k'] + V_liq*p_liq['k']) / V_tot

    return dx_new, props


# ======================================================================
#  SECTION 7 -- Saturation Vapour Pressure
# ======================================================================

def _psat_liq(T):
    """Magnus-Tetens saturation vapour pressure over liquid water [Pa]."""
    return 610.94 * np.exp(17.625*(T-273.15)/(T-30.11))


def _psat_ice(T):
    """Murphy & Koop 2005 saturation vapour pressure over ice [Pa]."""
    return np.exp(9.550426 - 5723.265/T + 3.53068*np.log(T) - 0.00728332*T)


def melt_point_from_aw(aw, T0=273.15):
    """Freezing point of water at activity aw (Raoult/Margules) [K]."""
    return T0 + (R_GAS * T0**2 / L_FUS_MOLAR) * np.log(aw)


# ======================================================================
#  SECTION 8 -- Vapour Diffusion Through Dry Soil
# ======================================================================

def h2o_co2_binary_diffusivity(T, P_tot,
                               D_ref=1.4e-5, T_ref=273.15,
                               P_ref=101325.0, temp_exp=1.75):
    """Binary diffusivity of H2O vapour in CO2 [m2/s]."""
    T_use = max(float(T), 180.0)
    P_use = max(float(P_tot), 1.0)
    return D_ref * (T_use / T_ref)**temp_exp * (P_ref / P_use)


def soil_diffusion_limited_mass(T_source, p_h2o_source, p_h2o_sink,
                                dt, dry_thickness, P_tot,
                                soil_porosity=0.35, soil_tortuosity=2.5,
                                D_ref=1.4e-5):
    """Max H2O mass [kg/m2] that can cross a dry-soil barrier per timestep."""
    if (dry_thickness is None) or (dry_thickness <= 0.0):
        return np.inf
    dp = max(0.0, float(p_h2o_source) - float(p_h2o_sink))
    if dp <= 0.0:
        return 0.0
    T_use = max(float(T_source), 180.0)
    D_bin = h2o_co2_binary_diffusivity(T_use, P_tot, D_ref=D_ref)
    D_eff = D_bin * max(soil_porosity, 0.0) / max(soil_tortuosity, 1e-12)
    c_grad = (dp / (R_GAS * T_use)) / dry_thickness
    j_mol  = D_eff * c_grad
    j_mass = j_mol * M_H2O
    return max(0.0, j_mass * dt)


# ======================================================================
#  SECTION 9 -- Water Phase Change (Freeze/Thaw/Evaporate/Sublimate)
# ======================================================================

def condense_to_water_step(T, i_surface, frac_ice, frac_liq, water_mass,
                           rho, cp, dx, m_h2o_air, T_air, V_air,
                           latent_heat_evap, latent_heat_subl,
                           water_activity, eps_band=0.05):
    """
    If sealed, enforce pH2O_air <= p_eq(surface) by condensing excess
    back into the top water node.

    Returns (T, dM_cond) where dM_cond >= 0 is mass condensed from air.
    """
    if m_h2o_air <= 0.0 or V_air <= 0.0:
        return T, 0.0

    Ts = float(T[i_surface])
    t_melt = melt_point_from_aw(water_activity)
    p_h2o_air = partial_pressure_from_mass(m_h2o_air, M_H2O, T_air, V_air)

    p_eq_liq = water_activity * _psat_liq(Ts)
    p_eq_ice = water_activity * _psat_ice(Ts)

    deposit_as_liquid = None
    p_eq = None
    L = None

    if Ts >= t_melt + eps_band:
        if p_h2o_air > p_eq_liq:
            deposit_as_liquid, p_eq, L = True, p_eq_liq, latent_heat_evap
        else:
            return T, 0.0
    elif Ts <= t_melt - eps_band:
        if p_h2o_air > p_eq_ice:
            deposit_as_liquid, p_eq, L = False, p_eq_ice, latent_heat_subl
        else:
            return T, 0.0
    else:
        ex_liq = p_h2o_air - p_eq_liq
        ex_ice = p_h2o_air - p_eq_ice
        if ex_liq <= 0.0 and ex_ice <= 0.0:
            return T, 0.0
        if ex_liq > 0.0 and ex_ice <= 0.0:
            deposit_as_liquid, p_eq, L = True, p_eq_liq, latent_heat_evap
        elif ex_ice > 0.0 and ex_liq <= 0.0:
            deposit_as_liquid, p_eq, L = False, p_eq_ice, latent_heat_subl
        else:
            if Ts >= t_melt:
                deposit_as_liquid, p_eq, L = True, p_eq_liq, latent_heat_evap
            else:
                deposit_as_liquid, p_eq, L = False, p_eq_ice, latent_heat_subl

    m_target = (p_eq * V_air / (R_GAS * T_air)) * M_H2O
    dM_cond  = max(0.0, min(m_h2o_air, m_h2o_air - m_target))
    if dM_cond <= 0.0:
        return T, 0.0

    m_old = water_mass[i_surface]
    m_ice = frac_ice[i_surface]*m_old
    m_liq = frac_liq[i_surface]*m_old

    if deposit_as_liquid:
        m_liq += dM_cond
    else:
        m_ice += dM_cond

    m_new = m_old + dM_cond
    water_mass[i_surface] = m_new
    if m_new > 0.0:
        frac_ice[i_surface] = m_ice / m_new
        frac_liq[i_surface] = m_liq / m_new
    else:
        frac_ice[i_surface] = 0.0
        frac_liq[i_surface] = 0.0

    Csurf = rho[i_surface]*cp[i_surface]*dx[i_surface]
    if Csurf > 0.0:
        T[i_surface] += dM_cond * L / Csurf

    return T, dM_cond


def sealed_vapor_equilibrium_step(T, i_surface, frac_ice, frac_liq,
                                  water_mass, rho, cp, dx,
                                  m_h2o_air, T_air, V_air,
                                  latent_heat_evap, latent_heat_subl,
                                  water_activity, eps_band=0.05,
                                  n_iter=2, max_evap_mass=None):
    """
    Sealed greenhouse: move H2O between surface node and air toward
    vapour pressure equilibrium.

    Returns (T, dM_total) where dM_total > 0 means surface -> air.
    """
    if V_air <= 0.0:
        return T, 0.0

    dM_total = 0.0
    m_air = float(m_h2o_air)
    evap_budget = np.inf if max_evap_mass is None else max(0.0, float(max_evap_mass))
    t_melt = melt_point_from_aw(water_activity)

    for _ in range(int(n_iter)):
        Ts = float(T[i_surface])

        if Ts >= t_melt + eps_band:
            p_eq = water_activity * _psat_liq(Ts)
            L = latent_heat_evap
            take_from_liquid = True
        elif Ts <= t_melt - eps_band:
            p_eq = water_activity * _psat_ice(Ts)
            L = latent_heat_subl
            take_from_liquid = False
        else:
            if frac_liq[i_surface] > 0.0:
                p_eq = water_activity * _psat_liq(Ts)
                L = latent_heat_evap
                take_from_liquid = True
            else:
                p_eq = water_activity * _psat_ice(Ts)
                L = latent_heat_subl
                take_from_liquid = False

        m_target = (p_eq * V_air / (R_GAS * T_air)) * M_H2O
        dM = m_target - m_air

        if dM > 0.0:
            m_w = float(water_mass[i_surface])
            if m_w <= 0.0 or evap_budget <= 0.0:
                dM = 0.0
            else:
                m_liq = frac_liq[i_surface] * m_w
                m_ice = frac_ice[i_surface] * m_w
                m_avail = m_liq if take_from_liquid else m_ice
                dM = min(dM, m_avail, evap_budget)
        else:
            dM = max(dM, -m_air)

        if abs(dM) < 1e-12:
            break

        m_old = float(water_mass[i_surface])
        m_ice = frac_ice[i_surface] * m_old
        m_liq = frac_liq[i_surface] * m_old

        if dM > 0.0:
            if take_from_liquid:
                m_liq = max(0.0, m_liq - dM)
            else:
                m_ice = max(0.0, m_ice - dM)
            m_air += dM
            evap_budget -= dM
        else:
            dm = -dM
            if take_from_liquid:
                m_liq += dm
            else:
                m_ice += dm
            m_air -= dm

        m_new = m_old - dM
        water_mass[i_surface] = m_new
        if m_new > 0.0:
            frac_ice[i_surface] = m_ice / m_new
            frac_liq[i_surface] = m_liq / m_new
        else:
            frac_ice[i_surface] = 0.0
            frac_liq[i_surface] = 0.0

        Csurf = rho[i_surface] * cp[i_surface] * dx[i_surface]
        if Csurf > 0.0:
            T[i_surface] -= dM * L / Csurf

        dM_total += dM

    return T, dM_total


def water_phase_change_step(T, water_nodes, frac_ice, frac_liq, water_mass,
                            rho, cp, dx,
                            latent_heat_fusion, latent_heat_evap,
                            latent_heat_subl, water_activity, P_ext,
                            eps_band=0.05, do_vapor_exchange=True,
                            dt=1.0, dry_thickness=0.0,
                            P_gas_total=610.0, soil_porosity=0.35,
                            soil_tortuosity=2.5, soil_vapor_D_ref=1.4e-5):
    """
    Combined freeze/thaw/evaporate/sublimate for all water nodes.

    Returns (T, dM_gas) where dM_gas is total mass entering gas phase.
    """
    t_melt = melt_point_from_aw(water_activity)
    Cnode  = rho * cp * dx
    dM_gas = 0.0

    # 1) freeze / thaw
    for i in water_nodes:
        if water_mass[i] <= 0.0:
            frac_ice[i] = 0.0
            frac_liq[i] = 0.0
            continue

        Ti = T[i]

        if Ti > t_melt + eps_band and frac_ice[i] > 0.0:
            E_excess = Cnode[i] * (Ti - t_melt)
            m_ice    = frac_ice[i] * water_mass[i]
            m_melt   = min(E_excess / latent_heat_fusion, m_ice)
            dm_frac  = m_melt / water_mass[i]
            frac_ice[i] -= dm_frac
            frac_liq[i] += dm_frac
            T[i] = t_melt + (E_excess - m_melt * latent_heat_fusion) / Cnode[i]

        elif Ti < t_melt - eps_band and frac_liq[i] > 0.0:
            E_need   = Cnode[i] * (t_melt - Ti)
            m_liq    = frac_liq[i] * water_mass[i]
            m_freeze = min(E_need / latent_heat_fusion, m_liq)
            dm_frac  = m_freeze / water_mass[i]
            frac_ice[i] += dm_frac
            frac_liq[i] -= dm_frac
            T[i] = t_melt - (E_need - m_freeze * latent_heat_fusion) / Cnode[i]

    # 2) evaporation / sublimation from shallowest wet node
    if do_vapor_exchange:
        i_top = next((i for i in water_nodes if water_mass[i] > 0.0), None)

        if i_top is not None:
            Ti = T[i_top]
            Ci = Cnode[i_top]

            if frac_liq[i_top] > 0.0 and Ti > t_melt + eps_band:
                Psat = water_activity * _psat_liq(Ti)
                if P_ext < Psat:
                    E_excess = Ci * (Ti - t_melt)
                    m_liq    = frac_liq[i_top] * water_mass[i_top]
                    m_diff = soil_diffusion_limited_mass(
                        Ti, Psat, P_ext, dt, dry_thickness, P_gas_total,
                        soil_porosity, soil_tortuosity, soil_vapor_D_ref)
                    m_evap = min(E_excess / latent_heat_evap, m_liq, m_diff)
                    if m_evap > 0.0:
                        dM_gas += m_evap
                        water_mass[i_top] -= m_evap
                        if water_mass[i_top] > 0.0:
                            frac_liq[i_top] = (m_liq - m_evap) / water_mass[i_top]
                            frac_ice[i_top] = 1.0 - frac_liq[i_top]
                        else:
                            frac_liq[i_top] = 0.0
                            frac_ice[i_top] = 0.0
                        T[i_top] -= m_evap * latent_heat_evap / Ci

            elif frac_ice[i_top] > 0.0:
                Psat = water_activity * _psat_ice(Ti)
                if P_ext < Psat:
                    DELTA_T_MAX = 5.0
                    E_avail = Ci * min(DELTA_T_MAX, max(0.0, Ti - 180.0))
                    m_ice   = frac_ice[i_top] * water_mass[i_top]
                    m_diff = soil_diffusion_limited_mass(
                        Ti, Psat, P_ext, dt, dry_thickness, P_gas_total,
                        soil_porosity, soil_tortuosity, soil_vapor_D_ref)
                    m_sub = min(E_avail / latent_heat_subl, m_ice, m_diff)
                    if m_sub > 0.0:
                        dM_gas += m_sub
                        water_mass[i_top] -= m_sub
                        if water_mass[i_top] > 0.0:
                            frac_ice[i_top] = (m_ice - m_sub) / water_mass[i_top]
                            frac_liq[i_top] = 1.0 - frac_ice[i_top]
                        else:
                            frac_liq[i_top] = 0.0
                            frac_ice[i_top] = 0.0
                        T[i_top] -= m_sub * latent_heat_subl / Ci

    return T, dM_gas


# ======================================================================
#  SECTION 10 -- Mars Climate Data Lookup
# ======================================================================

# Package data directory (CSV files should be here or in CWD)
_PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = _PKG_DIR


def _resolve_data_path(filename):
    """Resolve a climate CSV path: check CWD first, then this file's directory."""
    p = Path(filename)
    if p.exists():
        return p
    pkg_path = _PKG_DIR / p.name
    if pkg_path.exists():
        return pkg_path
    mars_path = _PKG_DIR.parent / 'data' / 'mars' / p.name   # MSC-016: Mars GCM files live in data/mars/
    if mars_path.exists():
        return mars_path
    return p


# Orbital / time constants
SOL_PER_MARS_YEAR = 668.5991
SOL_SEC           = 88775.244
DEG_PER_LS        = 360.0

@dataclass(frozen=True)
class Planet:
    """
    MSC-016: planet settings.  One code path runs Mars and Earth; each Earth
    physics item (PHYSICS_CHANGES.md E1-E10) is its own switch so it can be
    turned off for debugging.  MARS (all switches off) reproduces MSC-010.

    day_sec, year_days : E1 time base ('sol' in the code means one planet day)
    site               : None = Mars GCM forcing; else an Earth site key (E1-E4)
    gap_gas, gap_g     : E5 gap gas (multilayer.GASES key) and gravity [m/s2]
    gap_p              : None = each Gap's own p_gas; 'ambient' = surface pressure;
                         a number = that fixed pressure [Pa]
    """
    name: str
    day_sec: float
    year_days: float
    site: Optional[str] = None
    gap_gas: str = 'co2'
    gap_g: float = 3.721
    gap_p: object = None
    # Earth surface and inside-air physics (used only when site is set)
    wind_outer: bool = False          # E6: wind-driven outer convection
    outer_corr: str = 'iso6946'       # E6: 'iso6946' (h = 4 + 4V) or 'mcadams' (5.7 + 3.8V)
    roof_height: float = 2.0          # m, ASSUMED, for the 10 m -> roof wind correction
    z0: float = 0.03                  # m, ASSUMED roughness length (open flat terrain)
    inside_conv: bool = False         # E7: natural convection water -> inner sheet
    inside_latent: bool = False       # E7: latent transfer by heat-mass analogy
    air_mode: str = 'sealed'          # 'sealed', 'exchange' or 'leaky_stack'
    exchange_ach: float = 1.0         # air changes per hour, ASSUMED (ASABE EP406 range)
    exchange_height: float = 3.0      # m, ASSUMED greenhouse height for ACH -> m3/s/m2
    ground_bc: bool = False           # E9: deep T and start T = site annual mean air T
    frozen_ground: bool = False       # E10: ice and water in ground nodes

    def with_(self, **kw):
        return replace(self, **kw)


MARS = Planet('mars', day_sec=88775.244, year_days=668.5991)

MARS_YEAR_SOLS       = 668.6
MARS_SOLAR_CONSTANT  = 589.2          # W/m2 at mean Sun-Mars distance
MARS_ECCENTRICITY    = 0.0934
MARS_OBLIQUITY       = np.deg2rad(25.19)
LS_PERIHELION        = np.deg2rad(251.0)


class MarsClimateLookup:
    """
    GCM climate CSV reader with binary search and caching.

    Reads CSVs with layout:  time  lat var1 var2  lat var1 var2  ...
    Selects the latitude column closest to the requested value.
    """

    def __init__(self, filename, latitude):
        self.filename = _resolve_data_path(filename)
        self.req_lat  = float(latitude)

        df = pd.read_csv(self.filename)
        header_tokens = list(df.columns)
        lat_col_idx   = [i for i, tok in enumerate(header_tokens)
                         if tok.lower().startswith('lat')]
        if not lat_col_idx:
            raise ValueError('No "lat" columns found - malformed file.')

        lat_values = np.array([float(df.iloc[0, i]) for i in lat_col_idx])

        self._lat_blocks: dict[float, Dict[str, int]] = {}
        for j, col_lat in enumerate(lat_col_idx):
            lat_val   = lat_values[j]
            col_start = col_lat + 1
            col_end   = lat_col_idx[j + 1] if j + 1 < len(lat_col_idx) \
                       else len(header_tokens)

            block_map: Dict[str, int] = {}
            for col_idx in range(col_start, col_end):
                raw_name   = header_tokens[col_idx]
                clean_name = raw_name.split('.', 1)[0]
                if clean_name.lower().startswith('lat'):
                    continue
                block_map[clean_name] = col_idx
            self._lat_blocks[lat_val] = block_map

        available_lats  = np.array(list(self._lat_blocks))
        best_idx        = np.abs(available_lats - self.req_lat).argmin()
        self.lat_chosen = float(available_lats[best_idx])

        var_map = self._lat_blocks[self.lat_chosen]

        times_ls_raw = df.iloc[:, 0].to_numpy()
        sort_idx     = np.argsort(times_ls_raw)
        self._times_ls_sorted = times_ls_raw[sort_idx]
        self._var_data = {
            name: df.iloc[:, col_idx].to_numpy()[sort_idx]
            for name, col_idx in var_map.items()
        }
        self._cache = {}
        self._cache_size = 10

    def query(self, sol_number):
        """Look up climate variables at a given sol number."""
        ls_now = self._sol_to_ls(sol_number)
        cache_key = round(ls_now, 6)
        if cache_key in self._cache:
            return self._cache[cache_key]

        idx_sorted = np.searchsorted(self._times_ls_sorted, ls_now)
        if idx_sorted == 0:
            idx_final = 0
        elif idx_sorted >= len(self._times_ls_sorted):
            idx_final = len(self._times_ls_sorted) - 1
        else:
            dist_prev = abs(self._times_ls_sorted[idx_sorted - 1] - ls_now)
            dist_next = abs(self._times_ls_sorted[idx_sorted] - ls_now)
            idx_final = idx_sorted - 1 if dist_prev < dist_next else idx_sorted

        result = {name: arr[idx_final] for name, arr in self._var_data.items()}
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[cache_key] = result
        return result

    @staticmethod
    def _sol_to_ls(sol_number):
        return (sol_number % SOL_PER_MARS_YEAR) / SOL_PER_MARS_YEAR * DEG_PER_LS


def mars_insolation(dfrac, lat_deg=30.0, tau_dust=0.3, day_of_year=None,
                    single_scattering_albedo=0.96, return_components=False):
    """
    Physically correct Martian surface insolation (Levine et al. 1977).

    Parameters
    ----------
    dfrac       : float  Fractional sol (0 = midnight, 0.5 = local noon).
    lat_deg     : float  Planetocentric latitude [deg, +N].
    tau_dust    : float  Vertical dust optical depth.
    day_of_year : float  Sol-of-year from Ls=0 (None = ignore seasons).
    return_components : bool  If True, returns (global, beam, diffuse).

    Returns
    -------
    float or tuple  Global irradiance [W/m2].
    """
    lat = np.deg2rad(lat_deg)

    if day_of_year is not None:
        f_year = (day_of_year % MARS_YEAR_SOLS) / MARS_YEAR_SOLS
        LS = 2.0 * np.pi * f_year
        f_rel = LS - LS_PERIHELION
        r_factor = ((1 + MARS_ECCENTRICITY*np.cos(f_rel))
                    / (1 - MARS_ECCENTRICITY**2))**2
    else:
        LS = 0.0
        r_factor = 1.0

    delta = np.arcsin(np.sin(MARS_OBLIQUITY) * np.sin(LS))
    H = 2.0 * np.pi * (dfrac - 0.5)
    cos_z = (np.sin(lat)*np.sin(delta)
             + np.cos(lat)*np.cos(delta)*np.cos(H))

    if cos_z <= 0.0:
        return (0.0, 0.0, 0.0) if return_components else 0.0

    flux_toa = MARS_SOLAR_CONSTANT * r_factor * cos_z
    tau_eff = tau_dust / cos_z
    trans_dir = np.exp(-tau_eff)
    flux_direct = flux_toa * trans_dir
    flux_diffuse = flux_toa * single_scattering_albedo * (1.0 - trans_dir)
    flux_global = flux_direct + flux_diffuse

    return (flux_global, flux_direct, flux_diffuse) if return_components else flux_global


# ======================================================================
#  SECTION 11 -- Solar Sail Augmentation
# ======================================================================

SAIL_ALTITUDE_M = 509.0e3
SAIL_REFLECTIVITY = 0.9
OMEGA_SUN = 2.93e-5              # solid angle of the Sun from Mars [sr]


class SolarSailAugmentation:
    """
    Orbital solar sail fleet irradiance augmentation.

    Computes extra irradiance from N reflective sails of size L [m] that
    deliver supplemental sunlight during dawn and dusk windows.

    Energy scaling: total daily insolation -> (1 + N/N_double) * natural.
    N_double = 3e8 / L^2 (sails needed to double daily insolation).

    Parameters
    ----------
    N               : float  Number of sails.
    L               : float  Sail side length [m].
    T_w_minutes     : float  Duration of each dawn/dusk window [minutes].
    shape           : str    'raised_cosine' or 'uniform'.
    dawn_dusk_split : float  Fraction of energy at dawn (rest at dusk).
    """

    def __init__(self, N, L=75.0, T_w_minutes=60.0,
                 shape='raised_cosine', dawn_dusk_split=0.5):
        self.N = float(N)
        self.L = float(L)
        self.T_w_minutes = float(T_w_minutes)
        self.shape = shape
        self.dawn_dusk_split = float(dawn_dusk_split)

        self.N_double = 3.0e8 / (self.L ** 2)
        self.Omega_sail = (self.L ** 2) / (SAIL_ALTITUDE_M ** 2)
        self.T_w_frac = (self.T_w_minutes * 60.0) / SOL_SEC

        self._cached_sol = None
        self._sunrise_frac = None
        self._sunset_frac = None
        self._E_dawn = 0.0
        self._E_dusk = 0.0
        self._dawn_start = 0.0
        self._dusk_start = 0.0
        self._I_ceiling = 0.0
        self._peak_I_sail = 0.0
        self._clamp_triggered = False
        self._last_E_nat_sol = 0.0

    def _compute_terminator_fracs(self, day_of_year, lat_deg):
        """Return (sunrise_frac, sunset_frac) or (None, None) for polar night."""
        lat = math.radians(lat_deg)
        f_year = (day_of_year % MARS_YEAR_SOLS) / MARS_YEAR_SOLS
        Ls = 2.0 * math.pi * f_year
        delta = math.asin(math.sin(float(MARS_OBLIQUITY)) * math.sin(Ls))
        cos_H0 = -math.tan(lat) * math.tan(delta)
        if abs(cos_H0) > 1.0:
            return (None, None)
        H0 = math.acos(cos_H0)
        sunrise_frac = 0.5 - H0 / (2.0 * math.pi)
        sunset_frac = 0.5 + H0 / (2.0 * math.pi)
        return (sunrise_frac, sunset_frac)

    def precompute_sol(self, sol_number, lat_deg, dust_tau, dt):
        """Compute and cache per-sol quantities (called lazily)."""
        sol_int = int(sol_number)
        self._cached_sol = sol_int

        n_minutes = int(SOL_SEC / 60.0)
        E_nat_sol = 0.0
        for i_min in range(n_minutes):
            dfrac = (i_min + 0.5) / n_minutes
            I_nat = mars_insolation(dfrac, lat_deg, dust_tau, sol_number)
            E_nat_sol += I_nat * 60.0
        self._last_E_nat_sol = E_nat_sol

        self._sunrise_frac, self._sunset_frac = \
            self._compute_terminator_fracs(sol_number, lat_deg)

        E_add = (self.N / self.N_double) * E_nat_sol
        self._E_dawn = self.dawn_dusk_split * E_add
        self._E_dusk = (1.0 - self.dawn_dusk_split) * E_add

        if self._sunrise_frac is not None:
            self._dawn_start = self._sunrise_frac - self.T_w_frac / 2.0
            self._dusk_start = self._sunset_frac - self.T_w_frac / 2.0
        else:
            self._dawn_start = 0.0
            self._dusk_start = 0.0

        f_year = (sol_number % MARS_YEAR_SOLS) / MARS_YEAR_SOLS
        Ls = 2.0 * math.pi * f_year
        f_rel = Ls - float(LS_PERIHELION)
        r_factor = ((1.0 + MARS_ECCENTRICITY * math.cos(f_rel))
                    / (1.0 - MARS_ECCENTRICITY ** 2)) ** 2
        self._I_ceiling = (SAIL_REFLECTIVITY * MARS_SOLAR_CONSTANT * r_factor
                           * self.N * self.Omega_sail / OMEGA_SUN)

    def irradiance(self, sol_frac, sol_number, lat_deg, dust_tau, dt):
        """Return sail-augmented irradiance [W/m2] for this timestep."""
        if self.N <= 0:
            return 0.0
        sol_int = int(sol_number)
        if self._cached_sol != sol_int:
            self.precompute_sol(sol_number, lat_deg, dust_tau, dt)
        if self._sunrise_frac is None:
            return 0.0

        I_sail = self._window_irradiance(
            sol_frac, self._dawn_start, self.T_w_frac, self._E_dawn)
        if I_sail == 0.0:
            I_sail = self._window_irradiance(
                sol_frac, self._dusk_start, self.T_w_frac, self._E_dusk)

        if I_sail > self._I_ceiling:
            I_sail = self._I_ceiling
            self._clamp_triggered = True
        if I_sail > self._peak_I_sail:
            self._peak_I_sail = I_sail
        return I_sail

    def _window_irradiance(self, sol_frac, t_start, T_w_frac, E_window):
        """Return irradiance [W/m2] for a single augmentation window."""
        if E_window <= 0.0 or T_w_frac <= 0.0:
            return 0.0
        t_end = t_start + T_w_frac
        if sol_frac < t_start or sol_frac >= t_end:
            return 0.0
        if self.shape == 'raised_cosine':
            phase = 2.0 * math.pi * (sol_frac - t_start) / T_w_frac
            g = (1.0 / T_w_frac) * (1.0 - math.cos(phase))
            return E_window * g / SOL_SEC
        else:
            return E_window / (T_w_frac * SOL_SEC)

    def diagnostics(self):
        """Return diagnostic quantities dict."""
        ratio_expected = 1.0 + self.N / self.N_double
        ext_dawn = self.T_w_minutes * self.dawn_dusk_split if self.N > 0 else 0.0
        ext_dusk = self.T_w_minutes * (1.0 - self.dawn_dusk_split) if self.N > 0 else 0.0
        if self._last_E_nat_sol > 0:
            I_nat_noon_approx = self._last_E_nat_sol / SOL_SEC * math.pi
            peak_mult = self._peak_I_sail / I_nat_noon_approx if I_nat_noon_approx > 0 else 0.0
        else:
            peak_mult = 0.0
        return {
            'expected_ratio': ratio_expected,
            'peak_I_sail_Wm2': self._peak_I_sail,
            'peak_multiplier_vs_noon': peak_mult,
            'photoperiod_extension_dawn_min': ext_dawn,
            'photoperiod_extension_dusk_min': ext_dusk,
            'brightness_clamp_triggered': self._clamp_triggered,
            'N_sails': self.N, 'N_double': self.N_double,
            'I_ceiling_Wm2': self._I_ceiling,
        }


def make_sail_from_config(cfg):
    """Build a SolarSailAugmentation from a config dict, or None if SAIL_N <= 0."""
    N = cfg.get('SAIL_N', 0)
    if N <= 0:
        return None
    return SolarSailAugmentation(
        N=N, L=cfg.get('SAIL_L', 75.0),
        T_w_minutes=cfg.get('SAIL_WINDOW_MINUTES', 60.0),
        shape=cfg.get('SAIL_SHAPE', 'raised_cosine'),
        dawn_dusk_split=cfg.get('SAIL_DAWN_DUSK_SPLIT', 0.5))


# ======================================================================
#  SECTION 12 -- Main MartianGreenhouseModel Class
# ======================================================================

class MartianGreenhouseModel:
    """
    1-D transient thermal model of a Martian greenhouse.

    Orchestrates implicit conduction, Beer-Lambert solar heating, IR
    radiation exchange, and water phase changes through a vertical
    "sandwich" of material layers.  Environmental forcing comes from
    GCM CSV files via MarsClimateLookup.

    Parameters
    ----------
    layers          : list[dict]  Layer definitions: name, nodes, thickness.
    props           : dict        Material properties keyed by layer name.
    latitude        : float       Planetocentric latitude [deg].
    start_date      : int         Starting sol number.
    temp_csv        : str         Hourly temperature+pressure CSV.
    irdust_csv      : str         Weekly IR flux + dust opacity CSV.
    eps_envelope    : float       Outer envelope IR emissivity.
    eps_envelope_in : float       Inner envelope IR emissivity.
    eps_top_surface : float       Top soil/water surface IR emissivity.
    deep_reg_t      : float       Deep regolith temperature BC [K].
    initial_t       : float       Initial temperature everywhere [K].
    sealed          : bool        True = sealed greenhouse (tracks CO2+H2O).
    water_regolith_frac : float   Volume fraction of regolith in water layer.
    water_activity  : float       1.0 = pure water, 0.94 ~ 10% NaCl.
    (see source for full parameter list)
    """

    def __init__(self,
                 layers=None, props=None,
                 latitude=35.0, start_date=300,
                 temp_csv='MarsHourlyTempPressure_All_Lat.csv',
                 irdust_csv='MarsWeeklyIRFluxVisOD_All_Lat_consolidated.csv',
                 eps_envelope=0.8, eps_envelope_in=0.8,
                 eps_top_surface=0.96, deep_reg_t=220.0,
                 initial_t=200.0,
                 sealed=False, water_regolith_frac=0.30,
                 latent_heat_fusion=3.34e5, water_activity=1.0,
                 latent_heat_evap=2.50e6, latent_heat_subl=2.83e6,
                 prop_update_every=24,
                 soil_porosity=0.35, soil_tortuosity=2.5,
                 soil_vapor_D_ref=1.4e-5, planet=None):

        self.planet         = MARS if planet is None else planet
        self.latitude       = latitude
        self.start_date     = start_date
        self.eps_envelope    = eps_envelope
        self.eps_envelope_in = eps_envelope_in
        self.eps_top_surface = eps_top_surface
        self.deep_reg_t     = deep_reg_t
        self.initial_t      = initial_t
        self.layers         = layers
        self.props          = props
        self.water_regolith_frac = float(water_regolith_frac)
        self.latent_heat_fusion  = float(latent_heat_fusion)
        self.water_activity   = float(water_activity)
        self.melt_temperature = melt_point_from_aw(self.water_activity)
        self.latent_heat_evap  = float(latent_heat_evap)
        self.latent_heat_subl  = float(latent_heat_subl)
        self.prop_update_every = int(prop_update_every)
        self.soil_porosity    = float(soil_porosity)
        self.soil_tortuosity  = float(soil_tortuosity)
        self.soil_vapor_D_ref = float(soil_vapor_D_ref)

        self.sealed        = bool(sealed)
        self.p_inside      = np.nan
        self.mass_co2      = np.nan
        self.mass_h2o      = 0.0
        self._pending_air_update = False
        self.p_h2o_inside  = 0.0
        self.cum_condensed = 0.0

        self.dust_tau = np.nan
        self.ir_in    = np.nan
        # MSC-016 energy audit [J/m2]: external exchanges and stored-energy artefacts
        self.audit = dict(solar=0.0, ir=0.0, sensible_gain=0.0, latent_gain=0.0,
                          boundary=0.0, refresh=0.0, phase_sensible=0.0)

        if self.planet.site is None:
            self.temp_db  = MarsClimateLookup(temp_csv,   latitude)
            self.irdust_db= MarsClimateLookup(irdust_csv, latitude)
            self.earth = None
        else:                                   # MSC-016 E2: Earth hourly forcing
            from earth_climate import EarthClimateLookup
            self.earth = EarthClimateLookup(self.planet.site)
        self.clim = None

        self._build_grid()

        self.iinside  = self.layer_of_node.index('inside_air')
        self.isurface_solid = next(i for i in range(self.iinside + 1, self.Nx)
                                   if self.layer_of_node[i] != 'inside_air')
        self.V_inside = self.dx[self.iinside]

        self.iwater_nodes = [i for i, n in enumerate(self.layer_of_node)
                             if n == 'water']
        self.frac_ice = np.zeros(self.Nx)
        self.frac_liq = np.zeros(self.Nx)
        self.frac_ice[self.iwater_nodes] = 1.0

        self.conduction = None
        self.solar      = None
        self.T_store    = None
        self.time_store = None
        self.dt         = None

        self.water_mass = np.zeros(self.Nx)
        self.M_reg      = np.zeros(self.Nx)

        fr    = self.water_regolith_frac
        p_reg = self.props['regolith']
        p_ice = self.props['ice']
        for i in self.iwater_nodes:
            self.M_reg[i]      = fr * p_reg['rho'] * self.dx[i]
            self.water_mass[i] = (1.0 - fr) * p_ice['rho'] * self.dx[i]

        self.initial_water_mass = self.water_mass.copy()
        self.cum_water_loss = 0.0
        self.daily_loss_day = None
        self.daily_water_loss_kg_m2 = np.nan
        self.daily_water_loss_mm = np.nan
        self.daily_water_loss_series_kg_m2 = None
        self.daily_water_loss_series_mm = None

    # -- Grid builder --------------------------------------------------

    def _build_grid(self):
        dx, k, rho, cp, tau, sw_abs_frac, layer_of_node = [], [], [], [], [], [], []

        for layer in self.layers:
            name   = layer['name']
            Ncell  = layer['nodes']
            thick  = layer['thickness']
            props  = self.props[name]

            dx_i = thick / Ncell
            if 'tau_total' in props:
                tau_cell = props['tau_total'] ** (dx_i / thick)
            else:
                tau_cell = props.get('tau', 0.0)

            f_abs = props.get('sw_abs_frac', 1.0)

            dx  .extend([dx_i]        * Ncell)
            k   .extend([props['k']]  * Ncell)
            rho .extend([props['rho']]* Ncell)
            cp  .extend([props['cp']] * Ncell)
            tau .extend([tau_cell]    * Ncell)
            sw_abs_frac.extend([f_abs] * Ncell)
            layer_of_node.extend([name]*Ncell)

        self.dx   = np.asarray(dx)
        self.k    = np.asarray(k)
        self.rho  = np.asarray(rho)
        self.cp   = np.asarray(cp)
        self.tau  = np.asarray(tau)
        self.sw_abs_frac = np.asarray(sw_abs_frac, float)
        self.Nx   = len(self.dx)

        self.depth_centre   = np.cumsum(self.dx) - 0.5*self.dx
        self.layer_of_node  = layer_of_node

        self.env_indices = [i for i, n in enumerate(layer_of_node) if n == 'envelope']
        self.ienv_top    = self.env_indices[0]
        self.ienv_bottom = self.env_indices[-1]
        self.iwater = layer_of_node.index('water')

    # -- Inside-air state updates --------------------------------------

    def _update_inside_air(self, dM_vapor, T_inside):
        self.mass_h2o = max(0.0, self.mass_h2o + dM_vapor)
        p_tot, p_h2o, rho_new, cp_new, k_new = gas_mixture_state(
            self.mass_co2, self.mass_h2o, T_inside, self.V_inside)
        self.p_inside     = p_tot
        self.p_h2o_inside = p_h2o
        self.rho[self.iinside] = rho_new
        self.cp [self.iinside] = cp_new
        self.k  [self.iinside] = k_new
        self._pending_air_update = True

    def _set_inside_air_vented(self, p_ext, T_ext):
        self.p_inside     = float(p_ext)
        self.p_h2o_inside = 15
        self.mass_h2o     = 0.0
        rho_co2 = p_ext * M_CO2 / (R_GAS * T_ext)
        self.mass_co2 = rho_co2 * self.V_inside
        self.rho[self.iinside] = rho_co2
        self.cp [self.iinside] = CP_CO2
        self.k  [self.iinside] = K_CO2
        self._pending_air_update = True

    def _find_active_water_node(self):
        return next((i for i in self.iwater_nodes if self.water_mass[i] > 0.0), None)

    def _dry_barrier_thickness(self, i_active):
        if i_active is None:
            return 0.0
        z = 0.0
        for j in range(self.isurface_solid, i_active):
            lname = self.layer_of_node[j]
            if lname == 'water':
                if self.water_mass[j] <= 0.0:
                    z += self.dx[j]
                else:
                    break
            elif lname not in ('outside_air', 'envelope', 'inside_air'):
                z += self.dx[j]
        return float(z)

    def _surface_eq_vapor_pressure(self, i_node, T_node, eps_band=0.05):
        if i_node is None:
            return 0.0
        t_melt = self.melt_temperature
        if T_node >= t_melt + eps_band:
            return self.water_activity * _psat_liq(T_node)
        elif T_node <= t_melt - eps_band:
            return self.water_activity * _psat_ice(T_node)
        else:
            if self.frac_liq[i_node] > 0.0:
                return self.water_activity * _psat_liq(T_node)
            return self.water_activity * _psat_ice(T_node)

    # -- Water layer property refresh ----------------------------------

    def _refresh_water_layers(self):
        p_reg = self.props['regolith']
        p_ice = self.props['ice']
        p_liq = self.props['water_liq']

        for i in self.iwater_nodes:
            m_reg = self.M_reg[i]
            m_ice = self.frac_ice[i] * self.water_mass[i]
            m_liq = self.frac_liq[i] * self.water_mass[i]
            dx_new, p_mix = mix_props(p_reg, p_ice, p_liq, m_reg, m_ice, m_liq)
            self.dx [i] = dx_new
            self.rho[i] = p_mix['rho']
            self.cp [i] = p_mix['cp']
            self.k  [i] = p_mix['k']

        self._setup_conduction_substeps(Fo_max=1.0, max_substeps=10)
        self.conduction.update_medium(dx=self.dx, k=self.k, rho=self.rho,
                                      cp=self.cp, dt=self.dt_cond)
        self.solar.update_medium(dx=self.dx, rho=self.rho, cp=self.cp)
        self._pending_air_update = False

    # -- Automatic conduction sub-stepping -----------------------------

    def _setup_conduction_substeps(self, Fo_max=1.0,
                                   ignore_layers=('outside_air','inside_air'),
                                   max_substeps=10):
        alpha = self.k / (self.rho * self.cp)
        mask = np.array([lay not in ignore_layers for lay in self.layer_of_node])
        if mask.any():
            dx_min    = np.min(self.dx[mask])
            alpha_max = np.max(alpha[mask])
        else:
            dx_min    = np.min(self.dx)
            alpha_max = np.max(alpha)
        dt_limit = Fo_max * dx_min**2 / alpha_max
        n = max(1, int(np.ceil(self.dt / dt_limit)))
        if max_substeps is not None:
            n = min(n, max_substeps)
        self.n_cond_sub = n
        self.dt_cond    = self.dt / n

    # -- MSC-016 energy audit --------------------------------------------

    def _stored_energy(self, T):
        """Sensible energy of the free nodes [J/m2]: all but the two Dirichlet ends and
        the inside-air node, rho cp dx (T - 273.15 K).  The reference keeps property
        refreshes (cp of ice vs liquid) from showing up as large false jumps."""
        C = self.rho*self.cp*self.dx
        Tr = T - 273.15
        e = float(C[1:-1] @ Tr[1:-1])
        return e - C[self.iinside]*Tr[self.iinside]

    def latent_stored(self):
        """Latent heat of fusion held as liquid water in pond nodes [J/m2]."""
        return float(self.latent_heat_fusion*np.sum(self.frac_liq*self.water_mass))

    def _earth_inside_air(self):
        """True when the inside gas is Earth air handled by the envelope sub-solve (E7)."""
        return self.earth is not None and self.planet.inside_conv

    # -- Climate forcing (MSC-016 E2) ------------------------------------

    def _climate(self, sol_number):
        """(T_amb, p_surf, ir_in, dust_tau) at this time; Earth also sets self.clim."""
        if self.earth is None:
            clim_T  = self.temp_db .query(sol_number)
            clim_IR = self.irdust_db.query(sol_number)
            return clim_T['temp_bot'], clim_T['ps'], clim_IR['irdnflx_sfc'], clim_IR['taudust_VIS']
        c = self.earth.query(sol_number)
        self.clim = c
        return c['T_air'], c['P'], c['IR_down'], np.nan

    def _global_horizontal(self, sol_frac, sol_number):
        """Global horizontal sunlight [W/m2] (MSC-016 E3: Earth from the weather file)."""
        if self.earth is None:
            return mars_insolation(sol_frac, self.latitude, self.dust_tau, sol_number)
        return self.clim['GBH'] + self.clim['DHI']

    # -- Per-step hooks (overridden by multilayer.py) -------------------

    def _on_initial_state(self, T):
        """MSC-016 hook called once the initial temperatures are set."""
        return None

    def frozen_ground_step(self, T):
        """MSC-016 E10 hook: freeze/thaw in ground nodes (tundra; see frozen_ground.py)."""
        return None

    def _needs_refresh(self):
        """MSC-016: with Earth inside air there is no vapour bookkeeping to trigger the
        MSC-010 refresh, so Earth runs refresh pond properties on the same schedule."""
        return self.earth is not None

    def _make_conduction(self):
        return ImplicitConduction1D(
            self.Nx, self.dx, self.dt_cond, self.k, self.rho, self.cp)

    def _energy_step(self, T, sol_frac, sol_number, T_amb, dt, sail):
        """Solar heating, envelope IR boundary fluxes, then conduction."""
        I0 = self._global_horizontal(sol_frac, sol_number)
        if sail is not None:
            I_sail = sail.irradiance(sol_frac, sol_number, self.latitude, self.dust_tau, dt)
            I0 = I0 + I_sail

        T = self.solar.step(T, I0)

        # IR on outer envelope surface
        ia_top = self.ienv_top
        q_top = ir_surface_flux(T[ia_top], self.eps_envelope, self.ir_in)
        apply_boundary_flux(T, ia_top, q_top,
                            self.rho[ia_top], self.cp[ia_top], dt, self.dx[ia_top])

        # IR exchange: inner envelope <-> first solid below gap
        ia_bot = self.ienv_bottom
        isurf  = self.isurface_solid
        q_gap = ir_gap_flux(T[ia_bot], T[isurf],
                            self.eps_envelope_in, self.eps_top_surface)
        apply_boundary_flux(T, ia_bot, q_gap,
                            self.rho[ia_bot], self.cp[ia_bot], dt, self.dx[ia_bot])
        apply_boundary_flux(T, isurf, -q_gap,
                            self.rho[isurf], self.cp[isurf], dt, self.dx[isurf])

        # Conduction (sub-stepped)
        for _ in range(self.n_cond_sub):
            T = self.conduction.step(T, T_top=T_amb, T_bottom=self.deep_reg_t)
        return T

    # -- Main time-stepping loop ---------------------------------------

    def run(self, n_sols=10, dt=120.0, store_interval=3600.0,
            sweep=False, habitable_T=(277.15, 313.15),
            zone_threshold_K=None, daily_loss_day=None,
            daily_loss_series=False, sail=None):
        """
        Run the simulation.

        Parameters
        ----------
        n_sols          : int/float  Number of sols to simulate.
        dt              : float      Timestep [s].
        store_interval  : float      Recording interval [s] (non-sweep).
        sweep           : bool       If True, only track zone hours (no storage).
        habitable_T     : tuple      (T_min, T_max) for habitability [K].
        zone_threshold_K: float      Alternative: count hours above this T.
        daily_loss_day  : float      Track water loss on this specific sol.
        daily_loss_series : bool     Track daily water loss for all sols.
        sail            : SolarSailAugmentation or None.

        Returns
        -------
        If sweep: hours_in_zone (float), or daily loss data.
        If not sweep: None (results stored as model attributes).
        """
        self.dt      = dt
        self.n_sols  = n_sols

        if daily_loss_series and (daily_loss_day is not None):
            raise ValueError("Use either daily_loss_series=True or daily_loss_day=..., not both.")

        self.daily_loss_day = None
        self.daily_water_loss_kg_m2 = np.nan
        self.daily_water_loss_mm = np.nan
        self.daily_water_loss_series_kg_m2 = None
        self.daily_water_loss_series_mm = None

        self._setup_conduction_substeps(Fo_max=1.0, max_substeps=10)

        self.conduction = self._make_conduction()
        self.solar = SolarHeating1D(self.Nx, self.dx, dt,
                                    self.rho, self.cp, self.tau, self.sw_abs_frac)

        SOL_SEC   = self.planet.day_sec          # MSC-016 E1: planet day length
        N_steps   = int(n_sols * SOL_SEC / dt + 0.5)
        rec_int   = int(store_interval / dt)
        if rec_int < 1:
            raise ValueError('store_interval must be >= dt')

        t_wall_start = _time.time()
        t_last_report = t_wall_start

        if sweep:
            zone_seconds = 0.0
            day_loss_kg_m2 = 0.0
            if daily_loss_series:
                n_loss_days = int(np.ceil(n_sols))
                loss_series_kg_m2 = np.zeros(n_loss_days, dtype=float)
            else:
                n_loss_days = 0
                loss_series_kg_m2 = None
        else:
            N_rec     = N_steps // rec_int + 1
            T_store   = np.empty((N_rec, self.Nx))
            ice_store = np.empty_like(T_store)
            time_store= np.empty(N_rec)
            water_mass_store = np.empty_like(T_store)
            p_inside_store   = np.empty(N_rec)
            p_h2o_store      = np.empty(N_rec)

        # Initial condition
        T = np.full(self.Nx, self.initial_t, dtype=float)
        if getattr(self, 'initial_profile', None) is not None:   # MSC-016: spun-up ground
            T[:] = self.initial_profile
        if self.initial_t > self.melt_temperature + 0.05:     # MSC-016: warm start -> liquid pond
            self.frac_ice[self.iwater_nodes] = 0.0
            self.frac_liq[self.iwater_nodes] = 1.0
            self._refresh_water_layers()
        T0amb, p0, _, _ = self._climate(self.start_date)

        if self._earth_inside_air():
            pass                                    # MSC-016 E7: vapour handled in the sub-solve
        elif self.sealed:
            T_in0 = T[self.iinside]
            rho0  = p0 * M_CO2 / (R_GAS * T_in0)
            self.mass_co2 = rho0 * self.V_inside
            self.mass_h2o = 0.0
            self._update_inside_air(0.0, T_in0)
            self._pending_air_update = False
        else:
            T[self.iinside] = T0amb
            self._set_inside_air_vented(p0, T0amb)

        self._on_initial_state(T)                        # MSC-016 hook (frozen ground)
        # --- time loop ---
        self.E_sens_start = self._stored_energy(T)       # MSC-016 audit baseline
        self.L_start = self.latent_stored()
        irec = 0
        for istep in range(N_steps):
            t_sec      = istep * dt
            sol_frac   = (t_sec % SOL_SEC) / SOL_SEC
            sol_number = self.start_date + t_sec / SOL_SEC

            T_amb, self.p_surf, ir_in, dust_tau = self._climate(sol_number)

            earth_air = self._earth_inside_air()
            if not self.sealed and not earth_air:
                T[self.iinside] = T_amb
                self._set_inside_air_vented(self.p_surf, T_amb)

            self.dust_tau = dust_tau
            self.ir_in    = ir_in

            T = self._energy_step(T, sol_frac, sol_number, T_amb, dt, sail)

            # Water phase changes
            i_active_water = self._find_active_water_node()
            dry_thickness  = self._dry_barrier_thickness(i_active_water)

            E_ph0 = self._stored_energy(T)
            T, dM = water_phase_change_step(
                T, self.iwater_nodes, self.frac_ice, self.frac_liq,
                self.water_mass, self.rho, self.cp, self.dx,
                self.latent_heat_fusion, self.latent_heat_evap,
                self.latent_heat_subl, self.water_activity,
                P_ext=(self.p_h2o_inside if self.sealed else 5.0),
                do_vapor_exchange=(not self.sealed and not earth_air), dt=dt,
                dry_thickness=dry_thickness,
                P_gas_total=(self.p_inside if np.isfinite(self.p_inside) else self.p_surf),
                soil_porosity=self.soil_porosity,
                soil_tortuosity=self.soil_tortuosity,
                soil_vapor_D_ref=self.soil_vapor_D_ref)

            self.audit['phase_sensible'] += self._stored_energy(T) - E_ph0
            self.frozen_ground_step(T)

            dM_cond = 0.0
            dM_vapor = 0.0
            step_water_loss = 0.0

            if earth_air:
                pass
            elif self.sealed:
                T_in = T[self.iinside]
                i_surface = i_active_water if i_active_water is not None else self.iwater_nodes[0]

                max_evap_mass = None
                if i_active_water is not None:
                    p_eq_surface = self._surface_eq_vapor_pressure(i_surface, T[i_surface])
                    max_evap_mass = soil_diffusion_limited_mass(
                        T[i_surface], p_eq_surface, self.p_h2o_inside,
                        dt, dry_thickness, max(self.p_inside, 1.0),
                        self.soil_porosity, self.soil_tortuosity, self.soil_vapor_D_ref)

                T, dM_vapor = sealed_vapor_equilibrium_step(
                    T, i_surface, self.frac_ice, self.frac_liq,
                    self.water_mass, self.rho, self.cp, self.dx,
                    m_h2o_air=self.mass_h2o, T_air=T_in, V_air=self.V_inside,
                    latent_heat_evap=self.latent_heat_evap,
                    latent_heat_subl=self.latent_heat_subl,
                    water_activity=self.water_activity,
                    max_evap_mass=max_evap_mass)

                self._update_inside_air(dM_vapor, T_in)

                if dM_vapor > 0.0:
                    self.cum_water_loss += dM_vapor
                    step_water_loss = dM_vapor
                else:
                    dM_cond = -dM_vapor
                    self.cum_condensed += dM_cond
                    step_water_loss = 0.0
            else:
                self.cum_water_loss += dM
                step_water_loss = max(0.0, dM)

            # Occasional property rebuild after water loss
            if (istep % self.prop_update_every) == 0:
                if (dM > 0.0) or (dM_cond > 0.0) or (dM_vapor > 0.0) or self._needs_refresh():
                    E_r0 = self._stored_energy(T)
                    self._refresh_water_layers()
                    self.audit['refresh'] += self._stored_energy(T) - E_r0
                if self.sealed and self._pending_air_update:
                    self.conduction.update_medium(k=self.k, rho=self.rho,
                                                  cp=self.cp, dt=self.dt_cond)
                    self.solar.update_medium(rho=self.rho, cp=self.cp)
                    self._pending_air_update = False

            # Progress report
            if (_time.time() - t_last_report) >= 600.0:
                frac = (istep + 1) / N_steps
                sim_sols = frac * n_sols
                elapsed_min = (_time.time() - t_wall_start) / 60.0
                print(f"[progress] {100*frac:5.1f}%  "
                      f"({sim_sols:6.1f}/{n_sols} sols)  "
                      f"elapsed {elapsed_min:6.1f} min")
                t_last_report = _time.time()

            # Recording
            if sweep:
                t0_sol = t_sec / SOL_SEC
                t1_sol = (t_sec + dt) / SOL_SEC
                dt_sol = max(t1_sol - t0_sol, 1e-30)

                if daily_loss_series:
                    day_first = int(np.floor(t0_sol))
                    day_last  = int(np.floor(np.nextafter(t1_sol, -np.inf)))
                    for day_idx in range(day_first, day_last + 1):
                        if 0 <= day_idx < n_loss_days:
                            overlap = max(0.0, min(t1_sol, day_idx + 1.0) - max(t0_sol, day_idx))
                            if overlap > 0.0:
                                loss_series_kg_m2[day_idx] += step_water_loss * (overlap / dt_sol)

                if daily_loss_day is not None:
                    day0 = float(daily_loss_day)
                    day1 = day0 + 1.0
                    overlap = max(0.0, min(t1_sol, day1) - max(t0_sol, day0))
                    if overlap > 0.0:
                        frac_overlap = overlap / dt_sol
                        day_loss_kg_m2 += step_water_loss * frac_overlap

                sol_number = self.start_date + t_sec / SOL_SEC
                if (sol_number >= self.start_date + 2*SOL_PER_MARS_YEAR and
                    sol_number <  self.start_date + 3*SOL_PER_MARS_YEAR):
                    Ttop = T[self.iwater_nodes[0]]
                    if zone_threshold_K is not None:
                        if Ttop >= zone_threshold_K:
                            zone_seconds += dt
                    else:
                        if habitable_T[0] <= Ttop <= habitable_T[1]:
                            zone_seconds += dt

            if (not sweep) and (istep % rec_int == 0):
                T_store[irec]         = T
                time_store[irec]      = t_sec / SOL_SEC
                ice_store[irec]       = self.frac_ice
                water_mass_store[irec]= self.water_mass
                p_inside_store[irec]  = float(self.p_inside)
                p_h2o_store[irec]     = float(getattr(self, 'p_h2o_inside', 0.0))
                irec += 1

        self.T_final = T                                  # MSC-016 audit end state
        # Trim and expose
        if not sweep:
            self.T_store    = T_store[:irec]
            self.time_store = time_store[:irec]
            self.ice_frac_store = ice_store[:irec]
            self.water_mass_store = water_mass_store[:irec]
            self.p_inside_store   = p_inside_store[:irec]
            self.p_h2o_store      = p_h2o_store[:irec]

        print(f'Finished {n_sols} sols, {self.Nx} nodes, {N_steps} steps.')

        if sweep:
            if daily_loss_series:
                self.daily_water_loss_series_kg_m2 = loss_series_kg_m2
                self.daily_water_loss_series_mm = loss_series_kg_m2
                return loss_series_kg_m2
            if daily_loss_day is not None:
                self.daily_loss_day = float(daily_loss_day)
                self.daily_water_loss_kg_m2 = float(day_loss_kg_m2)
                self.daily_water_loss_mm = float(day_loss_kg_m2)
                return self.daily_water_loss_kg_m2
            self.hours_in_zone = zone_seconds / 3600.0
            self.hours_habitable = self.hours_in_zone
            return self.hours_in_zone


# ======================================================================
#  SECTION 13 -- Default Configuration + Model Builder
# ======================================================================

DEFAULT_CONFIG = dict(
    LATITUDE=30,
    START_SOL=0,
    DEEP_REGOLITH_T=220.0,
    INITIAL_TEMPERATURE=230.0,
    TEMP_CSV_FILE='MarsHourlyTempPressure_All_Lat.csv',
    IRDUST_CSV_FILE='MarsWeeklyIRFluxVisOD_All_Lat_consolidated.csv',

    EPS_ENVELOPE_OUTER=0.2,
    EPS_ENVELOPE_INNER=0.9,
    EPS_TOP_SURFACE=0.98,

    ENVELOPE_COND=0.02,
    THICKNESS_ENVELOPE=0.010,
    ALPHA_ENVELOPE=23,

    SEALED_GREENHOUSE=True,

    REGOLITH_FRAC_WATER_LAYER=0.50,
    WATER_ACTIVITY=0.94,
    LATENT_HEAT_FUSION=3.34e5,
    LATENT_HEAT_EVAP=2.50e6,
    LATENT_HEAT_SUBL=2.83e6,

    ENV_LAYER_THICKNESS=0.001,
    ALBEDO_SURFACE=0.4,
    AEROGEL_SW_ABS=0.02,

    WATER_THICKNESS=0.5,
    WATER_NODES=50,
    BOT_THICKNESS=1.0,

    TOPBURDEN_THICKNESS=0.00,
    TOPBURDEN_NODE_THICKNESS=0.01,
    TOPBURDEN_ALBEDO=0.4,

    SOIL_POROSITY=0.35,
    SOIL_TORTUOSITY=2.5,
    SOIL_VAPOR_D_REF=1.4e-5,

    SAIL_N=0,
    SAIL_L=75.0,
    SAIL_WINDOW_MINUTES=60.0,
    SAIL_SHAPE='raised_cosine',
    SAIL_DAWN_DUSK_SPLIT=0.5,
)

# Fixed material properties used by the config builder
REGOLITH_PROPS  = dict(k=2.00, rho=2500.0, cp=760.0)
ICE_PROPS       = dict(k=2.25, rho= 917.0, cp=2100.0)
LIQ_WATER_PROPS = dict(k=0.60, rho=1000.0, cp=4186.0)


def build_model_from_config(cfg, prop_update_every=30, planet=None):
    """
    Construct a fully initialised MartianGreenhouseModel from a flat
    parameter dictionary (same keys as DEFAULT_CONFIG).
    """
    env_nodes = max(1, math.ceil(
        cfg['THICKNESS_ENVELOPE'] / cfg['ENV_LAYER_THICKNESS']))

    tb = max(0.0, cfg.get('TOPBURDEN_THICKNESS', 0.0))
    tb_nodes = (max(1, math.ceil(tb / cfg['TOPBURDEN_NODE_THICKNESS']))
                if tb > 0 else 0)

    layers = [
        dict(name='outside_air', nodes=1,  thickness=0.014),
        dict(name='envelope',    nodes=env_nodes, thickness=cfg['THICKNESS_ENVELOPE']),
        dict(name='inside_air',  nodes=1,  thickness=0.05),
    ]
    if tb > 0:
        layers.append(dict(name='topburden', nodes=tb_nodes, thickness=tb))

    layers += [
        dict(name='water',      nodes=cfg.get('WATER_NODES', 50),
             thickness=cfg.get('WATER_THICKNESS', 0.5)),
        dict(name='bottom_ins', nodes=10, thickness=cfg['BOT_THICKNESS']),
        dict(name='regolith',   nodes=44, thickness=44.0),
    ]

    water_layer_info = next(l for l in layers if l['name'] == 'water')
    dx_w = water_layer_info['thickness'] / water_layer_info['nodes']
    m_reg_init = cfg['REGOLITH_FRAC_WATER_LAYER'] * REGOLITH_PROPS['rho'] * dx_w
    m_ice_init = (1.0 - cfg['REGOLITH_FRAC_WATER_LAYER']) * ICE_PROPS['rho'] * dx_w
    _, water_mix_props = mix_props(REGOLITH_PROPS, ICE_PROPS, LIQ_WATER_PROPS,
                                   m_reg_init, m_ice_init, 0.0)

    props = {
        'outside_air': dict(k=0.015, rho=0.020, cp=730, tau=1.0, sw_abs_frac=0.0),
        'envelope': dict(
            k=cfg['ENVELOPE_COND'], rho=120.0, cp=850.0,
            tau_total=np.exp(-cfg['ALPHA_ENVELOPE'] * cfg['THICKNESS_ENVELOPE']),
            sw_abs_frac=cfg['AEROGEL_SW_ABS']),
        'inside_air': dict(k=0.010, rho=0.015, cp=846.0, tau=1.0, sw_abs_frac=0.0),
        'water': dict(**water_mix_props, tau=0.0,
                       sw_abs_frac=(1.0 - cfg['ALBEDO_SURFACE'])),
        'bottom_ins': dict(k=2.0, rho=2500.0, cp=760.0, tau=0.0, sw_abs_frac=0.0),
        'regolith':   dict(k=2.0, rho=2500.0, cp=760.0, tau=0.0, sw_abs_frac=0.0),
        'ice':       ICE_PROPS,
        'water_liq': LIQ_WATER_PROPS,
    }
    if tb > 0:
        props['topburden'] = dict(
            **REGOLITH_PROPS, tau=0.0,
            sw_abs_frac=(1.0 - cfg.get('TOPBURDEN_ALBEDO', 0.4)))

    return MartianGreenhouseModel(
        layers=layers, props=props,
        latitude=cfg['LATITUDE'], start_date=cfg['START_SOL'],
        temp_csv=cfg['TEMP_CSV_FILE'], irdust_csv=cfg['IRDUST_CSV_FILE'],
        eps_envelope=cfg['EPS_ENVELOPE_OUTER'],
        eps_envelope_in=cfg['EPS_ENVELOPE_INNER'],
        eps_top_surface=cfg['EPS_TOP_SURFACE'],
        deep_reg_t=cfg['DEEP_REGOLITH_T'],
        initial_t=cfg['INITIAL_TEMPERATURE'],
        sealed=cfg['SEALED_GREENHOUSE'],
        water_regolith_frac=cfg['REGOLITH_FRAC_WATER_LAYER'],
        latent_heat_fusion=cfg['LATENT_HEAT_FUSION'],
        water_activity=cfg['WATER_ACTIVITY'],
        latent_heat_evap=cfg['LATENT_HEAT_EVAP'],
        latent_heat_subl=cfg['LATENT_HEAT_SUBL'],
        prop_update_every=prop_update_every,
        soil_porosity=cfg.get('SOIL_POROSITY', 0.35),
        soil_tortuosity=cfg.get('SOIL_TORTUOSITY', 2.5),
        soil_vapor_D_ref=cfg.get('SOIL_VAPOR_D_REF', 1.4e-5),
        planet=planet)


def run_sweep_worker(args):
    """
    Top-level picklable function for ProcessPoolExecutor-based sweeps.

    args = (base_config, overrides, sim_sols, dt_seconds,
            prop_update_every, run_kwargs)
    """
    base_config, overrides, sim_sols, dt_seconds, prop_update_every, run_kwargs = args
    cfg = base_config.copy()
    cfg.update(overrides)
    gh = build_model_from_config(cfg, prop_update_every=prop_update_every)
    sail = make_sail_from_config(cfg)
    return gh.run(n_sols=sim_sols, dt=dt_seconds,
                  store_interval=9999999, sail=sail, **run_kwargs)
