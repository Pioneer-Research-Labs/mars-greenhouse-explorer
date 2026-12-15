"""
MSC-016 E10: ice-rich permafrost ground for the tundra site (Utqiagvik).

Ground nodes carry saturated pore water that freezes and thaws at 0 C (pure water).
Per node: porosity phi, liquid fraction f of the pore water.  After each step,
nodes above 0 C melt ice using their excess sensible heat, and nodes below 0 C
freeze liquid, exactly as the pond's water_phase_change_step does.  Conductivity
and heat capacity follow the ice fraction and are refreshed every
prop_update_every steps.

Soil (notes/DECISIONS.md D11):
  peat 0-0.10 m over silty loam to the column base (Atchley et al. 2015, GMD 8:2701,
  p. 2705: peat 10/6/14 cm over silty loam to 50 m at Barrow).
  porosity, saturated k frozen / unfrozen [W/m K]: Atchley et al. 2015 Table 5
    peat 0.876, 1.73 / 0.427;  silty loam 0.596, 3.2 / 0.788  (model-calibrated values).
  pores saturated (ice-rich ground: Kholodov et al. 2014, AGU abstract, 70-80 % ice in
    organic active layer, about 70 % in upper permafrost)  -> ASSUMED saturation 1.
  k mixes linearly with the liquid fraction of pore water: ASSUMED.
  solid heat capacity: ASSUMED (no opened source): peat solids 1300 kg/m3 x 1920 J/kg K,
    mineral solids 2650 kg/m3 x 750 J/kg K.
Bottom boundary: fixed -9.5 C at 45 m below the ground surface (UAF Permafrost Lab,
  Barrow 2 borehole, -9.52 C at 46 m on 2023-07-27; single reading).
"""
import numpy as np

L_F = 3.34e5            # J/kg
RHO_W, RHO_I = 1000.0, 917.0
CP_W, CP_I = 4186.0, 2100.0
T_FREEZE = 273.15
EPS_BAND = 0.05

SOILS = {
    'peat': dict(phi=0.876, k_frozen=1.73, k_thawed=0.427, rho_s=1300.0, cp_s=1920.0),
    'silt': dict(phi=0.596, k_frozen=3.2, k_thawed=0.788, rho_s=2650.0, cp_s=750.0),
}
PEAT_DEPTH = 0.10
BOTTOM_DEPTH = 45.0
T_BOTTOM = 273.15 - 9.5

# grid below the ground surface: (thickness, node size)
GRID = [(0.10, 0.02), (1.90, 0.02), (8.0, 0.10), (35.0, 0.50)]


def soil_layers(grid=GRID):
    """MSC-010 layer dicts for the ground, plus per-node soil names (top-down)."""
    layers, names, z = [], [], 0.0
    for i, (thick, dz) in enumerate(grid):
        n = int(round(thick/dz))
        lname = f'soil{i}'
        layers.append(dict(name=lname, nodes=n, thickness=thick))
        for j in range(n):
            zc = z + (j + 0.5)*dz
            names.append('peat' if zc < PEAT_DEPTH else 'silt')
        z += thick
    return layers, names


def node_props(soil, f_liq):
    """Bulk (k, rho, cp) of saturated soil with liquid fraction f_liq of the pore water."""
    s = SOILS[soil]
    phi = s['phi']
    k = s['k_frozen'] + f_liq*(s['k_thawed'] - s['k_frozen'])
    m_s = (1 - phi)*s['rho_s']
    m_w = phi*f_liq*RHO_W
    m_i = phi*(1 - f_liq)*RHO_I
    rho = m_s + m_w + m_i
    cp = (m_s*s['cp_s'] + m_w*CP_W + m_i*CP_I)/rho
    return k, rho, cp


class FrozenGroundMixin:
    """Put before the model class in the bases.  Requires self.ground_idx (node indices,
    top-down) and self.ground_soil (soil name per ground node)."""

    def _init_frozen_ground(self, T):
        gi = np.asarray(self.ground_idx)
        self.g_phi = np.array([SOILS[s]['phi'] for s in self.ground_soil])
        # pore water mass per node [kg/m2] fixed by the frozen state (dx fixed)
        self.g_mw = self.g_phi*RHO_W*self.dx[gi]
        self.g_fliq = np.where(T[gi] > T_FREEZE, 1.0, 0.0)
        self._ground_props(update=False)

    def _ground_props(self, update=True):
        gi = self.ground_idx
        for j, i in enumerate(gi):
            self.k[i], self.rho[i], self.cp[i] = node_props(self.ground_soil[j], self.g_fliq[j])
        if update:
            self.conduction.update_medium(k=self.k, rho=self.rho, cp=self.cp, dt=self.dt_cond)
            self.solar.update_medium(rho=self.rho, cp=self.cp)

    def frozen_ground_step(self, T):
        gi = np.asarray(self.ground_idx)
        E0 = self._stored_energy(T)
        C = self.rho[gi]*self.cp[gi]*self.dx[gi]
        Tg = T[gi]
        f = self.g_fliq
        melt = (Tg > T_FREEZE + EPS_BAND) & (f < 1.0)
        frz = (Tg < T_FREEZE - EPS_BAND) & (f > 0.0)
        if melt.any() or frz.any():
            cap = self.g_mw*L_F                                   # J/m2 for full melt
            dE = C*(Tg - T_FREEZE)                                # >0 melt, <0 freeze
            df = np.zeros_like(f)
            df[melt] = np.minimum(dE[melt]/cap[melt], 1.0 - f[melt])
            df[frz] = np.maximum(dE[frz]/cap[frz], -f[frz])
            T[gi] = Tg - df*cap/C
            self.g_fliq = f + df
            self._ground_dirty = True
        self.audit['phase_sensible'] += self._stored_energy(T) - E0

    def _needs_refresh(self):
        return True

    def _refresh_water_layers(self):
        super()._refresh_water_layers()
        if getattr(self, 'g_phi', None) is not None and getattr(self, '_ground_dirty', True):
            self._ground_props(update=True)
            self._ground_dirty = False

    def latent_stored(self):
        base = super().latent_stored()
        if getattr(self, 'g_phi', None) is None:
            return base
        return base + float(np.sum(self.g_mw*self.g_fliq))*L_F

    def thaw_depth(self, T_ground_store, z_centres):
        """Deepest node centre above 0 C at any stored time [m below the ground top]."""
        warm = (T_ground_store > T_FREEZE).any(axis=0)
        return float(z_centres[warm].max()) if warm.any() else 0.0


# ---------------------------------------------------------------- builders
from multilayer import MultilayerGreenhouseModel, build_multilayer_model
from open_surface import OpenSurfaceModel
from earth_setup import earth_config
from greenhouse_model import build_model_from_config


def _tundra_ground_hook(layers, props):
    """Replace MSC-010 bottom_ins + regolith with tundra soil layers."""
    keep = [l for l in layers if l['name'] not in ('bottom_ins', 'regolith')]
    soil, _ = soil_layers()
    k, rho, cp = node_props('silt', 0.0)
    for l in soil:
        props[l['name']] = dict(k=k, rho=rho, cp=cp, tau=0.0, sw_abs_frac=0.0)
    return keep + soil, props


def _attach(m, profile):
    """Ground indices, soil names and the starting profile on a built model."""
    gi = [i for i, n in enumerate(m.layer_of_node) if n.startswith('soil')]
    _, names = soil_layers()
    m.ground_idx, m.ground_soil = gi, names
    m.g_phi = None
    if profile is not None:
        m.initial_profile = profile(m)
    return m


class TundraGreenhouse(FrozenGroundMixin, MultilayerGreenhouseModel):
    def _on_initial_state(self, T):
        self._init_frozen_ground(T)


class TundraOpen(FrozenGroundMixin, OpenSurfaceModel):
    def _on_initial_state(self, T):
        self._init_frozen_ground(T)


def tundra_config(planet, **over):
    return earth_config(planet, DEEP_REGOLITH_T=T_BOTTOM, INITIAL_TEMPERATURE=T_BOTTOM, **over)


def build_tundra_greenhouse(stack, planet, profile=None, angle_dependent=True):
    """MSC-010 pond on tundra soil.  profile(model) -> initial T array (pond starts at the
    ground-surface temperature, frozen if below its melt point)."""
    cfg = tundra_config(planet)
    m = build_multilayer_model(cfg, stack, angle_dependent=angle_dependent, planet=planet,
                               cls=TundraGreenhouse, ground_hook=_tundra_ground_hook)
    return _attach(m, profile)


# Bare tundra (no pond, no greenhouse): the MSC-010 'water' layer becomes the top 1 cm
# of peat with pure pore water (aw = 1), so the pond phase-change code freezes it.
BARE_ALBEDO = 0.18          # ASSUMED, snow-free tundra (no opened source); sensitivity run
BARE_EVAP_BETA = 1.0        # ASSUMED wet tundra surface


def build_tundra_bare(planet, profile=None, albedo=BARE_ALBEDO, evap_beta=BARE_EVAP_BETA):
    s = SOILS['peat']
    cfg = tundra_config(planet, WATER_THICKNESS=0.01, WATER_NODES=1,
                        REGOLITH_FRAC_WATER_LAYER=1.0 - s['phi'], WATER_ACTIVITY=1.0)
    base = build_model_from_config(cfg)
    layers, props = _tundra_ground_hook([dict(l) for l in base.layers],
                                        {k: dict(v) for k, v in base.props.items()})
    props['regolith'] = dict(k=0.25, rho=s['rho_s'], cp=s['cp_s'])   # peat solids in the top node
    m = TundraOpen(albedo=albedo, eps_surface=cfg['EPS_TOP_SURFACE'], evap_beta=evap_beta,
                   layers=layers, props=props, latitude=cfg['LATITUDE'], start_date=0,
                   eps_top_surface=cfg['EPS_TOP_SURFACE'], deep_reg_t=cfg['DEEP_REGOLITH_T'],
                   initial_t=cfg['INITIAL_TEMPERATURE'], sealed=False,
                   water_regolith_frac=cfg['REGOLITH_FRAC_WATER_LAYER'],
                   latent_heat_fusion=cfg['LATENT_HEAT_FUSION'], water_activity=1.0,
                   latent_heat_evap=cfg['LATENT_HEAT_EVAP'], latent_heat_subl=cfg['LATENT_HEAT_SUBL'],
                   planet=planet)
    m.topup = False
    return _attach(m, profile)
