"""
MSC-016 E8: open surface with no greenhouse (`open` pond at 40 N; `bare` tundra ground
uses the same surface balance).

The column is the MSC-010 one.  The outside-air, envelope and inside-air nodes are
kept only so the grid indices match; every link to them is cut.  The top water
(or ground) node takes, implicitly:
  sunlight (1 - albedo) * GHI
  IR       eps (IR_down - sigma T^4)
  sensible rho cp C_H U10 (T_air - T)                    bulk formula, 10 m wind
  latent   -L rho C_E U10 beta (q_sat(T) aw - q_air)      evaporation or sublimation
Evaporated water is replaced (D4) and reported as top-up.
"""
import math

import numpy as np

from greenhouse_model import (MartianGreenhouseModel, ImplicitConduction1D, SIGMA_SB,
                              _psat_liq, _psat_ice, M_H2O, R_GAS)
from multilayer import air_props, M_AIR
from earth_setup import earth_config
from greenhouse_model import build_model_from_config

# Bulk transfer coefficients C_E = C_H = 0.0013 at 10 m, neutral: GLM 3.0, Hipsey et al.
# 2019, Geosci. Model Dev. 12:473, Eqs. 22-23 and Table 1 (from Hicks 1972).  The GLM
# still-air free-convection floor (Eqs. 27-29) is not implemented: wind floored at 0.1 m/s.
C_BULK = 1.3e-3


def specific_humidity(e, p):
    """q [kg/kg] from vapour pressure e and total pressure p."""
    eps = M_H2O/M_AIR
    return eps*e/(p - (1.0 - eps)*e)


class _OpenConduction(ImplicitConduction1D):
    def __init__(self, *args, cut=(), **kw):
        self.cut = list(cut)
        super().__init__(*args, **kw)

    def _build_matrix(self):
        self.k_int[self.cut] = 0.0
        super()._build_matrix()


class OpenSurfaceModel(MartianGreenhouseModel):

    def __init__(self, albedo=0.4, eps_surface=0.98, evap_beta=1.0, c_bulk=C_BULK,
                 topup=True, **kw):
        self.albedo, self.eps_s, self.evap_beta, self.c_bulk = albedo, eps_surface, evap_beta, c_bulk
        self.topup = topup
        self.topup_kg = 0.0
        super().__init__(**kw)

    def _make_conduction(self):
        isurf = self.isurface_solid
        return _OpenConduction(self.Nx, self.dx, self.dt_cond, self.k, self.rho, self.cp,
                               cut=list(range(0, isurf)))

    def _earth_inside_air(self):
        return True                                 # no MSC-010 vapour bookkeeping

    def _surface_flux(self, Ts, liquid, c, T_amb):
        """Net flux into the surface [W/m2] (excluding conduction) and evaporation [kg/m2/s]."""
        p = self.p_surf
        k, mu, cp, rho = air_props(T_amb, p)
        U = max(c['wind10'], 0.1)
        q_sw = (1.0 - self.albedo)*(c['GBH'] + c['DHI'])
        q_ir = self.eps_s*(self.ir_in - SIGMA_SB*Ts**4)
        q_h = rho*cp*self.c_bulk*U*(T_amb - Ts)
        e_s = self.water_activity*(float(_psat_liq(Ts)) if liquid else float(_psat_ice(Ts)))
        e_s = min(e_s, 0.99*p)
        q_s, q_a = specific_humidity(e_s, p), specific_humidity(min(c['e_vap'], 0.99*p), p)
        E = rho*self.c_bulk*U*self.evap_beta*(q_s - q_a)
        L = self.latent_heat_evap if liquid else self.latent_heat_subl
        return q_sw + q_ir + q_h - L*E, q_sw, q_ir, q_h, -L*E, E

    def _energy_step(self, T, sol_frac, sol_number, T_amb, dt, sail):
        c, i = self.clim, self.isurface_solid
        a = self.audit
        liquid = self.frac_liq[i] > 0.0 or T[i] > self.melt_temperature + 0.05
        C = self.rho[i]*self.cp[i]*self.dx[i]
        f0 = self._surface_flux(T[i], liquid, c, T_amb)
        f1 = self._surface_flux(T[i] + 1e-3, liquid, c, T_amb)
        dq = (f1[0] - f0[0])/1e-3                    # negative (stabilising)
        Tn = T[i] + dt*f0[0]/(C - dt*dq)
        dT = Tn - T[i]
        T[i] = Tn
        # audit: split the implicit correction proportionally to each term's slope
        a['solar'] += dt*f0[1]
        a['ir'] += dt*(f0[2] + (f1[2] - f0[2])/1e-3*dT)
        a['sensible_gain'] += dt*(f0[3] + (f1[3] - f0[3])/1e-3*dT)
        a['latent_gain'] += dt*(f0[4] + (f1[4] - f0[4])/1e-3*dT)
        if self.topup:
            self.topup_kg += dt*(f0[5] + (f1[5] - f0[5])/1e-3*dT)
        E1 = self._stored_energy(T)
        for _ in range(self.n_cond_sub):
            T = self.conduction.step(T, T_top=T_amb, T_bottom=self.deep_reg_t)
        a['boundary'] += self._stored_energy(T) - E1
        T[:i] = T_amb                                # dummy nodes follow the air
        return T

    def _stored_energy(self, T):
        """Free nodes below the surface only (the dummy nodes above are excluded)."""
        C = self.rho*self.cp*self.dx
        i = self.isurface_solid
        return float(C[i:-1] @ (T[i:-1] - 273.15))


def build_open_pond(planet, **cfg_over):
    """`open`: the MSC-010 pond and ground column with no greenhouse."""
    cfg = earth_config(planet, **cfg_over)
    base = build_model_from_config(cfg)
    return OpenSurfaceModel(
        albedo=cfg['ALBEDO_SURFACE'], eps_surface=cfg['EPS_TOP_SURFACE'],
        layers=base.layers, props=base.props,
        latitude=cfg['LATITUDE'], start_date=cfg['START_SOL'],
        eps_top_surface=cfg['EPS_TOP_SURFACE'], deep_reg_t=cfg['DEEP_REGOLITH_T'],
        initial_t=cfg['INITIAL_TEMPERATURE'], sealed=False,
        water_regolith_frac=cfg['REGOLITH_FRAC_WATER_LAYER'],
        latent_heat_fusion=cfg['LATENT_HEAT_FUSION'], water_activity=cfg['WATER_ACTIVITY'],
        latent_heat_evap=cfg['LATENT_HEAT_EVAP'], latent_heat_subl=cfg['LATENT_HEAT_SUBL'],
        planet=planet)
