"""
Webapp model v3 (notes/DECISIONS.md W15, W16, W17).

1. Ground ice all the way down (W15). v2 (ml_v2.V2Model) has a 0.5 m icy pond
   (50 nodes) over 1 m + 44 m of dry regolith. deep_ice_hook relabels the two
   dry layers 'water', so the whole column to the fixed-temperature bottom
   (45.5 m) is the pond mix: regolith and ice 50/50 by volume
   (REGOLITH_FRAC_WATER_LAYER), DMM brine freezing (W8), mixed properties
   refreshed as it thaws. Same grid, nodes and bottom boundary (203.7 K,
   ml_v2.GROUND_CFG). As Wordsworth et al. 2019 (ice-saturated regolith, ice
   fraction 0.5), with our brine curve in place of pure ice. Dry and icy ground
   have nearly the same heat capacity here (1.90 and 1.91 MJ/m3 K; the
   snapshot's regolith is solid rock at 2500 kg/m3). The change is the latent
   heat, 153 MJ per m3 of ground, and the conductivity: 2.13 W/m K frozen,
   1.30 W/m K thawed (2.0 for dry rock).

2. Surface sunlight from the Mars Climate Database (W16). The snapshot's
   mars_insolation sends all dust-scattered light to the ground (98 % of the top
   of atmosphere at 40 N; MCD 82-85 %, model/WORDSWORTH_2019_COMPARISON.md
   section 4). Here, at each step:
     top     = the snapshot's own top-of-atmosphere flux on a horizontal surface
               (same orbit, same sun angle, so the cover optics see the same sun)
     global  = top x (MCD surface / MCD top) at this Ls, latitude and local time
     direct  = top x exp(-tau_MCD / cos z), capped at global
     diffuse = global - direct
   MCD v6.2, climatology scenario, zonal mean of 8 longitudes, Ls every 15 deg,
   hourly (model/data/mars_mcd/mcd_zonal.npz, fetch_mcd.py). Ls is the model's
   own Ls (uniform in sols, as the snapshot and the GCM CSVs). The dust tau the
   model reads from the GCM CSV is no longer used for sunlight.

3. Air temperature (10 m) and sky IR from MCD (W17), same tables, by Ls and
   local time. Ground start and deep-boundary temperature: MCD annual-mean
   surface temperature at the latitude (ground_cfg). Surface pressure still from
   the GCM CSV.

4. Uncovered pond (W11): MarsOpenPondV3 and build_mars_open_pond_v3, the same
   ground and forcing.

Use: build_multilayer_model(dict(cfg, **ground_cfg(lat)), stack, cls=V3Model or a subclass,
                            ground_hook=deep_ice_hook).
"""
import math
from pathlib import Path

import numpy as np

import greenhouse_model as GM
import multilayer as ML
import ml_open_mars as OP
from greenhouse_model import MARS_YEAR_SOLS, DEFAULT_CONFIG, build_model_from_config
from ml_v2 import V2Model

DRY_GROUND_LAYERS = ('bottom_ins', 'regolith')
MCD_FILE = Path(__file__).resolve().parents[1] / 'data' / 'mars_mcd' / 'mcd_zonal.npz'


# ---- 1. ground ice to the bottom ----------------------------------------------
def deep_ice_hook(layers, props):
    """build_multilayer_model ground_hook: the dry ground layers become pond mix."""
    out = []
    for l in layers:
        l = dict(l)
        if l['name'] in DRY_GROUND_LAYERS:
            l['name'] = 'water'
        out.append(l)
    return out, props


# ---- 2-3. MCD tables ------------------------------------------------------------
def _at_lat(a, lat, lat_deg):
    j = int(np.searchsorted(lat, lat_deg).clip(1, len(lat) - 1))
    f = (lat_deg - lat[j-1])/(lat[j] - lat[j-1])
    return (1 - f)*a[:, j-1] + f*a[:, j]


class MCDAtLat:
    """MCD zonal-mean tables at one latitude, bilinear in Ls (periodic) and local time."""

    def __init__(self, lat_deg, path=MCD_FILE):
        d = np.load(path)
        lat = d['lat']
        tab = {v: _at_lat(d[v], lat, lat_deg)[:, :24] for v in d.files
               if v not in ('ls', 'lat', 'lt', 'lon_used', 'source')}    # (Ls, LT 0..23)
        sfc, top = tab['fluxsurf_dn_sw'], tab['fluxtop_dn_sw']
        daily = sfc.sum(axis=1)/np.maximum(top.sum(axis=1), 1e-9)       # fill where the sun is low
        tab['ratio'] = np.where(top > 1.0, sfc/np.maximum(top, 1e-9), daily[:, None])
        tab['tauref'] = np.repeat(tab['tauref'].mean(axis=1, keepdims=True), 24, axis=1)
        self.ls = np.r_[d['ls'], 360.0]
        self.tab = {v: np.hstack([np.vstack([a, a[:1]]), np.vstack([a, a[:1]])[:, :1]])
                    for v, a in tab.items()}                             # periodic: (Ls+1, LT 0..24)
        self.annual = {v: float(a.mean()) for v, a in tab.items()}

    def __call__(self, var, ls_deg, lt_h):
        a = self.tab[var]
        i = int(np.searchsorted(self.ls, ls_deg, side='right').clip(1, len(self.ls) - 1))
        fl = (ls_deg - self.ls[i-1])/(self.ls[i] - self.ls[i-1])
        k = int(min(lt_h, 23.999)); ft = lt_h - k
        r0 = (1 - ft)*a[i-1, k] + ft*a[i-1, k+1]
        r1 = (1 - ft)*a[i, k] + ft*a[i, k+1]
        return (1 - fl)*r0 + fl*r1


_TABLES = {}


def mcd_at(lat_deg):
    if lat_deg not in _TABLES:
        _TABLES[lat_deg] = MCDAtLat(lat_deg)
    return _TABLES[lat_deg]


def _ls_of(sol_number):
    return 360.0*((sol_number % MARS_YEAR_SOLS)/MARS_YEAR_SOLS)


# ---- 2. MCD surface sunlight ----------------------------------------------------
_SNAPSHOT_INSOLATION = GM.mars_insolation


def mcd_insolation(dfrac, lat_deg=30.0, tau_dust=0.3, day_of_year=None,
                   single_scattering_albedo=0.96, return_components=False):
    """Drop-in for greenhouse_model.mars_insolation with MCD transmission.
    tau_dust and single_scattering_albedo are ignored (kept for the call signature)."""
    top = _SNAPSHOT_INSOLATION(dfrac, lat_deg, 0.0, day_of_year)
    if top <= 0.0:
        return (0.0, 0.0, 0.0) if return_components else 0.0
    m = mcd_at(lat_deg)
    doy = 0.0 if day_of_year is None else day_of_year
    ls, lt = _ls_of(doy), 24.0*(dfrac % 1.0)
    g = top*m('ratio', ls, lt)
    cz = ML.cos_zenith(dfrac, lat_deg, doy)
    d = min(top*math.exp(-m('tauref', ls, lt)/max(cz, 1e-6)), g)
    return (g, d, g - d) if return_components else g


# ---- 3. MCD air temperature, sky IR and ground temperature ------------------------
def ground_cfg(lat_deg):
    """Start and deep-boundary temperature: MCD annual-mean surface temperature at lat_deg
    (replaces ml_v2.T_GROUND, the annual mean of the GCM CSV air temperature at 40 N)."""
    T = mcd_at(lat_deg).annual['tsurf']
    return dict(INITIAL_TEMPERATURE=T, DEEP_REGOLITH_T=T)


class MCDForcing:
    """Mixin: MCD sunlight, air temperature (10 m) and sky IR; surface pressure from the GCM CSV.
    Put before the model class in the bases."""

    def _climate(self, sol_number):
        _, p_surf, _, dust_tau = super()._climate(sol_number)
        m = mcd_at(self.latitude)
        ls, lt = _ls_of(sol_number), 24.0*(sol_number % 1.0)
        return m('t', ls, lt), p_surf, m('fluxsurf_lw', ls, lt), dust_tau

    def run(self, *args, **kw):
        saved = GM.mars_insolation, ML.mars_insolation
        GM.mars_insolation = ML.mars_insolation = mcd_insolation
        try:
            return super().run(*args, **kw)
        finally:
            GM.mars_insolation, ML.mars_insolation = saved


class V3Model(MCDForcing, V2Model):
    """V2Model with MCD forcing. Build with ground_hook=deep_ice_hook (W15)
    and cfg updated by ground_cfg(lat)."""


# ---- uncovered pond (W11) on the v3 ground and forcing ----------------------------
class MarsOpenPondV3(MCDForcing, OP.MarsOpenPond):
    """ml_open_mars.MarsOpenPond with MCD forcing. Build with build_mars_open_pond_v3."""


def build_mars_open_pond_v3(lat=40.0):
    """ml_open_mars.build_mars_open_pond with ice to the bottom and the MCD ground temperature."""
    cfg = dict(DEFAULT_CONFIG, LATITUDE=lat, **ground_cfg(lat))
    base = build_model_from_config(cfg)
    layers, props = deep_ice_hook(base.layers, base.props)
    return MarsOpenPondV3(
        eps_surface=cfg['EPS_TOP_SURFACE'],
        layers=layers, props=props,
        latitude=cfg['LATITUDE'], start_date=cfg['START_SOL'],
        eps_top_surface=cfg['EPS_TOP_SURFACE'], deep_reg_t=cfg['DEEP_REGOLITH_T'],
        initial_t=cfg['INITIAL_TEMPERATURE'], sealed=False,
        water_regolith_frac=cfg['REGOLITH_FRAC_WATER_LAYER'],
        latent_heat_fusion=cfg['LATENT_HEAT_FUSION'], water_activity=OP.AW_LIQ,
        latent_heat_evap=cfg['LATENT_HEAT_EVAP'], latent_heat_subl=cfg['LATENT_HEAT_SUBL'])
