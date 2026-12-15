"""
Webapp model v2: fixes from model/PHYSICS_AUDIT_2026-12-10.md (notes/DECISIONS.md W9).

On top of ml_brine.BrineModel (W2 implicit step, W4 pond reflection, W6 albedo by
state, W8 DMM brine):

1. Vapour link, pond to inner sheet (audit Finding B). The snapshot's link
   (ml_implicit, multilayer.inner_latent_conductance) computes the pond's vapour
   pressure with one water activity and one melting point. Here it uses the brine:
   p = psat_ice(T) below first ice (-1.7 C; brine in equilibrium with ice), else
   AW_LIQ psat_liq(T), as ml_brine.brine_psat. Ice is present exactly when
   T < T_FIRST_ICE, because the brine phase step holds the pond on the
   equilibrium curve. Condensate drains back; no water is moved. The link is a
   symmetric conductance in the implicit matrix, so it conserves energy.

2. Slab optics by angle (audit Finding A; Devon 2026-12-11). Beer-Lambert path
   L/cos(theta) per node (n = 1, as the slab sheets), diffuse light at the
   hemispherical value. Light from below (pond reflection, W4) also uses the
   hemispherical values. The map tau stays the normal-incidence transmission.

3. Ground temperature (audit section 5; Devon 2026-12-11). Start and deep
   boundary at T_GROUND = 203.7 K, the 40 N annual mean of the model's own air
   forcing (temp_bot), as a stand-in for the mean surface temperature (ASSUMED).
"""
import math

import numpy as np

import ml_implicit
import multilayer as ML
from greenhouse_model import _psat_liq, _psat_ice, DEFAULT_CONFIG
from multilayer import P_CO2_INSIDE, DX_IN_AIR, M_H2O, R_GAS
from ml_brine import BrineModel, AW_LIQ, T_FIRST_ICE

T_GROUND = 203.7        # K, 40 N annual-mean temp_bot of the GCM forcing (ASSUMED stand-in)
GROUND_CFG = dict(INITIAL_TEMPERATURE=T_GROUND, DEEP_REGOLITH_T=T_GROUND)


# ---- 1. vapour link with the brine vapour pressure ----------------------------
def brine_inner_latent_flux(T_water, T_sheet, water_activity=None, P_co2=P_CO2_INSIDE,
                            L=DX_IN_AIR, D_ref=1.4e-5, L_evap=2.50e6, L_subl=2.83e6):
    """multilayer.inner_latent_flux with the brine source pressure.
    water_activity is ignored (kept for the call signature)."""
    if T_sheet >= T_water:
        return 0.0
    p_src = _psat_ice(T_water) if T_water < T_FIRST_ICE else AW_LIQ*_psat_liq(T_water)
    p_snk = _psat_liq(T_sheet) if T_sheet >= 273.15 else _psat_ice(T_sheet)
    if p_src <= p_snk:
        return 0.0
    Tm = 0.5*(T_water + T_sheet)
    P = P_co2*Tm/273.15 + p_src
    DP = D_ref*(Tm/273.15)**1.75*101325.0
    J = DP*M_H2O/(R_GAS*Tm*L) * math.log((P - p_snk)/(P - p_src))
    L_v = L_evap if T_sheet >= 273.15 else L_subl
    return L_v*J


def brine_inner_latent_conductance(T_water, T_sheet, water_activity=None):
    if T_sheet >= T_water:
        return 0.0
    return brine_inner_latent_flux(T_water, T_sheet)/(T_water - T_sheet)


# ---- 2. slab optics by angle ---------------------------------------------------
class AngularSlabOptics:
    """Beer-Lambert slab of n nodes at the true path length dx/cos(theta).
    Of the light a node removes, only sw_abs is absorbed; the rest counts as reflected."""

    def __init__(self, n, dx, alpha, sw_abs):
        self.theta = np.linspace(0.0, 89.5, 180)
        c = np.cos(np.radians(self.theta))[:, None]
        ti = np.exp(-alpha*dx/c)
        self.T_ang = (ti**n)[:, 0]
        self.A_ang = sw_abs*(1 - ti)*ti**np.arange(n)[None, :]
        w = np.sin(np.radians(2*self.theta)); w /= w.sum()      # cos sin weighting
        self.T_dif, self.A_dif = float(w @ self.T_ang), w @ self.A_ang
        self.T_normal, self.A_normal = float(self.T_ang[0]), self.A_ang[0]
        self.T = None                                           # keeps ml_reflect on its slab branch

    def at(self, theta_deg):
        x = theta_deg/(self.theta[1] - self.theta[0])
        i = int(min(max(x, 0.0), len(self.theta) - 2)); f = min(max(x - i, 0.0), 1.0)
        return (1-f)*self.T_ang[i] + f*self.T_ang[i+1], (1-f)*self.A_ang[i] + f*self.A_ang[i+1]


def angular_slab(stack, tau, L, n, sw_abs=None):
    """Swap a webapp_designs slab stack's FixedOptics for AngularSlabOptics (same tau at normal).
    sw_abs: absorbed share of the light removed (default the aerogel value)."""
    sw = DEFAULT_CONFIG['AEROGEL_SW_ABS'] if sw_abs is None else sw_abs
    stack.optics = AngularSlabOptics(n, L/n, -math.log(tau)/L, sw)
    return stack


# ---- the model -----------------------------------------------------------------
class V2Model(BrineModel):
    """BrineModel + brine vapour link (always on) + hemispherical upward light for angular slabs.
    Build with cfg updated by GROUND_CFG."""

    def __init__(self, *args, condense_inner=False, **kw):
        super().__init__(*args, condense_inner=False, **kw)     # BrineModel refuses the snapshot link
        self.condense_inner = True
        o = self.stack.optics
        if isinstance(o, AngularSlabOptics):                    # light from below: diffuse values
            self.A_b = np.asarray(o.A_dif, float)[::-1].copy()
            self.R_b = float(1.0 - o.T_dif - self.A_b.sum())
            self.gain = 1.0/(1.0 - self.rho_g*self.R_b)

    def run(self, *args, **kw):
        saved = ml_implicit.inner_latent_conductance, ML.inner_latent_conductance
        ml_implicit.inner_latent_conductance = brine_inner_latent_conductance
        ML.inner_latent_conductance = brine_inner_latent_conductance
        try:
            return super().run(*args, **kw)
        finally:
            ml_implicit.inner_latent_conductance, ML.inner_latent_conductance = saved
