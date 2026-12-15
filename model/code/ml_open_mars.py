"""
Webapp: uncovered brine pond on Mars (notes/DECISIONS.md W11; Devon 2026-12-11).

The MSC-016 open-surface column (open_surface.OpenSurfaceModel: links above the
pond cut, top node takes the surface balance implicitly) with Mars forcing and
the webapp pond physics:
  - DMM brine phase step (ml_brine, W8); vapour pressure ml_brine.brine_psat.
  - Albedo by state, ice-fraction weighted 0.13 / 0.20 (W6). Once the top node
    has dried, bare regolith albedo ALBEDO_DRY 0.25 (ASSUMED).
  - Ground start and deep temperature 203.7 K (W9).
Surface exchange, free convection only (Devon: no wind):
  - Latent: Ingersoll (1970, Science 168:972) free convection,
        E = 0.17 dEta rho D ((drho/rho) g / nu^2)^(1/3),
    dEta the vapour mass-fraction difference, drho/rho the density contrast
    between surface and ambient gas (composition and temperature, ideal gas);
    zero when the surface gas is denser (stable).
  - Sensible: the matching free-convection form,
        H = 0.14 dT k ((cp nu rho / k) (g / nu^2) (drho/rho))^(1/3),
    as used for Mars ice (e.g. Dundas and Byrne 2010). Form written from memory:
    check against the source before citing (ASSUMED).
  - Ambient vapour pressure E_AIR 1 Pa (ASSUMED; near-surface Mars values are
    roughly 0.1-2 Pa; the base vented model used 5 Pa).
The pond is allowed to dry (Devon). Water leaves the shallowest node that still
holds water; once nodes above it are dry, vapour also diffuses through that dry
layer (greenhouse_model.soil_diffusion_limited_mass, porosity 0.35, tortuosity
2.5, base-model defaults) in series with free convection. Latent heat comes out
of the evaporating node. Salt left behind is ignored (the brine curve is fixed).
"""
import math

import numpy as np

import greenhouse_model as GM
from greenhouse_model import (DEFAULT_CONFIG, SIGMA_SB, R_GAS, M_H2O, M_CO2,
                              build_model_from_config, h2o_co2_binary_diffusivity)
from multilayer import co2_props
from open_surface import OpenSurfaceModel
from ml_brine import brine_phase_step, brine_psat, AW_LIQ, T_FIRST_ICE
from ml_v2 import GROUND_CFG

G_MARS = 3.71
E_AIR = 1.0                  # Pa, ambient vapour (ASSUMED)
ALBEDO_LIQ, ALBEDO_ICE, ALBEDO_DRY = 0.13, 0.20, 0.25


def _gas_density(T, p, e):
    return ((p - e)*M_CO2 + e*M_H2O)/(R_GAS*T)


def free_convection(Ts, Ta, p, e_s, e_a):
    """(H_coef W/m2K, h_m m/s): sensible H = H_coef (Ta - Ts); vapour E = h_m (rho_v,s - rho_v,a)."""
    Tm = 0.5*(Ts + Ta)
    k, mu, cp, _ = co2_props(Tm, p)
    rho_s, rho_a = _gas_density(Ts, p, e_s), _gas_density(Ta, p, e_a)
    rho = 0.5*(rho_s + rho_a)
    drho = (rho_a - rho_s)/rho
    if drho <= 0.0:
        return 0.0, 0.0
    nu = mu/rho
    D = h2o_co2_binary_diffusivity(Tm, p)
    grav = (drho*G_MARS/nu**2)**(1.0/3.0)
    H_coef = 0.14*k*((cp*nu*rho/k)*drho*G_MARS/nu**2)**(1.0/3.0)
    h_m = 0.17*D*grav                                  # Ingersoll: E = h_m * delta(rho_v)
    return H_coef, h_m


class MarsOpenPond(OpenSurfaceModel):

    def __init__(self, **kw):
        super().__init__(albedo=ALBEDO_ICE, topup=False, **kw)
        self.water_activity = AW_LIQ
        self.melt_temperature = T_FIRST_ICE
        self.evap_kg = 0.0                             # cumulative water lost (kg/m2)
        self._dried = False

    def _needs_refresh(self):
        r, self._dried = self._dried, False
        return r

    def _surface_albedo(self):
        i = self.isurface_solid
        tot = self.frac_ice[i] + self.frac_liq[i]
        if self.water_mass[i] <= 0.0 or tot <= 0.0:
            return ALBEDO_DRY
        f = self.frac_ice[i]/tot
        return f*ALBEDO_ICE + (1.0 - f)*ALBEDO_LIQ

    def _evap_node(self):
        return next((i for i in self.iwater_nodes if self.water_mass[i] > 0.0), None)

    def _fluxes(self, Ts, T_amb, GHI, iev, T_ev, dry):
        """Net non-latent flux into the surface node (W/m2), pieces, evaporation E (kg/m2/s),
        latent heat per kg used. Latent heat is taken out of the evaporating node explicitly."""
        p = self.p_surf
        q_sw = (1.0 - self._surface_albedo())*GHI
        q_ir = self.eps_s*(self.ir_in - SIGMA_SB*Ts**4)
        e_s = min(brine_psat(T_ev, self.frac_ice[iev]), 0.99*p) if iev is not None else 0.0
        H_coef, h_m = free_convection(Ts, T_amb, p, e_s if dry == 0.0 else 0.0, E_AIR)
        q_h = H_coef*(T_amb - Ts)
        E, Lv = 0.0, self.latent_heat_subl
        if iev is not None and e_s > E_AIR and h_m > 0.0:
            drho_v = (e_s/(R_GAS*T_ev) - E_AIR/(R_GAS*T_amb))*M_H2O
            if dry > 0.0:                               # dry layer in series
                D_eff = (h2o_co2_binary_diffusivity(max(T_ev, 180.0), p)
                         * self.soil_porosity/self.soil_tortuosity)
                h_m = 1.0/(1.0/h_m + dry/D_eff)
            E = max(0.0, h_m*drho_v)
            if self.frac_liq[iev] > 0.0 and self.frac_ice[iev] <= 0.0:
                Lv = self.latent_heat_evap
        return q_sw + q_ir + q_h, q_sw, q_ir, q_h, E, Lv

    def _energy_step(self, T, sol_frac, sol_number, T_amb, dt, sail):
        a, i = self.audit, self.isurface_solid
        GHI = self._global_horizontal(sol_frac, sol_number)
        iev = self._evap_node()
        dry = 0.0 if iev is None else float(np.sum(self.dx[i:iev]))
        T_ev = T[iev] if iev is not None else T[i]
        f0 = self._fluxes(T[i], T_amb, GHI, iev, T_ev, dry)
        f1 = self._fluxes(T[i] + 1e-3, T_amb, GHI, iev, T_ev, dry)
        C = self.rho[i]*self.cp[i]*self.dx[i]
        dq = min((f1[0] - f0[0])/1e-3, 0.0)
        Tn = T[i] + dt*f0[0]/(C - dt*dq)
        dT = Tn - T[i]
        T[i] = Tn
        a['solar'] += dt*f0[1]
        a['ir'] += dt*(f0[2] + (f1[2] - f0[2])/1e-3*dT)
        a['sensible_gain'] += dt*(f0[3] + (f1[3] - f0[3])/1e-3*dT)
        E, Lv = f0[4], f0[5]
        if iev is not None and E > 0.0:                 # remove water; latent heat from that node
            m = min(E*dt, self.water_mass[iev])
            T[iev] -= m*Lv/(self.rho[iev]*self.cp[iev]*self.dx[iev])
            a['latent_gain'] -= m*Lv
            w0 = self.water_mass[iev]
            m_ice, m_liq = self.frac_ice[iev]*w0, self.frac_liq[iev]*w0
            take_ice = min(m, m_ice) if Lv == self.latent_heat_subl else 0.0
            m_ice, m_liq = m_ice - take_ice, max(m_liq - (m - take_ice), 0.0)
            w = w0 - m
            self.water_mass[iev] = w
            self.frac_ice[iev] = m_ice/w if w > 0.0 else 0.0
            self.frac_liq[iev] = m_liq/w if w > 0.0 else 0.0
            if w <= 0.0:
                self.water_mass[iev] = 0.0
                self._dried = True
            self.evap_kg += m
        E1 = self._stored_energy(T)
        for _ in range(self.n_cond_sub):
            T = self.conduction.step(T, T_top=T_amb, T_bottom=self.deep_reg_t)
        a['boundary'] += self._stored_energy(T) - E1
        T[:i] = T_amb
        return T

    def run(self, *args, **kw):
        saved = GM.water_phase_change_step
        GM.water_phase_change_step = brine_phase_step
        try:
            return super().run(*args, **kw)
        finally:
            GM.water_phase_change_step = saved


def build_mars_open_pond(lat=40.0):
    cfg = dict(DEFAULT_CONFIG, LATITUDE=lat, **GROUND_CFG)
    base = build_model_from_config(cfg)
    return MarsOpenPond(
        eps_surface=cfg['EPS_TOP_SURFACE'],
        layers=base.layers, props=base.props,
        latitude=cfg['LATITUDE'], start_date=cfg['START_SOL'],
        eps_top_surface=cfg['EPS_TOP_SURFACE'], deep_reg_t=cfg['DEEP_REGOLITH_T'],
        initial_t=cfg['INITIAL_TEMPERATURE'], sealed=False,
        water_regolith_frac=cfg['REGOLITH_FRAC_WATER_LAYER'],
        latent_heat_fusion=cfg['LATENT_HEAT_FUSION'], water_activity=AW_LIQ,
        latent_heat_evap=cfg['LATENT_HEAT_EVAP'], latent_heat_subl=cfg['LATENT_HEAT_SUBL'])
