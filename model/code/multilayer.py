"""
Multilayer Transparent Envelope -- Physics + Transient Model Extension
======================================================================

Models a greenhouse envelope built from N thin transparent sheets that are
NOT themselves insulating (polymer or glass sheets, films), separated by gas
gaps.  Insulation comes only from the gaps, so the physics that matters is:

  * Optics: every sheet adds two Fresnel interfaces.  Multiple reflections
    between sheets are tracked incoherently (adding method), per polarisation,
    as a function of incidence angle, plus bulk absorption.
  * Gap heat transfer: gas conduction (with rarefied-gas temperature jump and
    Rayleigh-Benard convection), rib conduction for extruded multiwall, and
    IR radiation through a full radiosity network (handles semi-transparent
    films and low-e faces).
  * Steady-state equivalent conductance G_eq: the slab conductance in the
    Memo 1.2 model that loses the same heat, so a stack can be placed on the
    memo's tau-vs-G habitability map.
  * MultilayerGreenhouseModel: drop-in subclass of MartianGreenhouseModel in
    which each sheet is its own node and gaps are resolved every timestep.

Surface boundary conditions (outer convective link, inner gas link) are set
to what the base model gives a k = 0.02 W/m/K slab, so multilayer results are
directly comparable with the slab results in Memo 1.2.

Dependencies: numpy, scipy (plus greenhouse_model.py in the same folder).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional

import numpy as np
from scipy.optimize import brentq

from greenhouse_model import (
    SIGMA_SB, R_GAS, M_CO2, M_H2O, K_CO2,
    _psat_liq, _psat_ice, melt_point_from_aw,
    ImplicitConduction1D, MartianGreenhouseModel, mars_insolation,
    MARS_OBLIQUITY, MARS_YEAR_SOLS, MARS_ECCENTRICITY, LS_PERIHELION,
    DEFAULT_CONFIG, build_model_from_config,
)


# ======================================================================
#  SECTION 1 -- Materials and stack description
# ======================================================================

G_MARS = 3.721                  # m s-2

# Base-model surface couplings are reproduced for a slab node with this k.
K_REF_ENV  = 0.02               # W m-1 K-1  (DEFAULT_CONFIG ENVELOPE_COND)
DX_REF_ENV = 0.001              # m          (DEFAULT_CONFIG ENV_LAYER_THICKNESS)
K_OUT_AIR, DX_OUT_AIR = 0.015, 0.014
DX_IN_AIR = 0.05
P_CO2_INSIDE = 800.0             # Pa, sealed CO2 at greenhouse temperature (base-model fill)

# Bulk sheet materials (IR-opaque at the thicknesses used here).
# a_sol is a broadband solar bulk absorption coefficient [1/m]; it is the
# least certain number in this table (NIR C-H bands dominate for polymers).
SHEET_MATERIALS = {
    'polycarbonate': dict(n=1.585, a_sol=10.0, k=0.20, rho=1200., cp=1250., eps_ir=0.90),
    'pmma':          dict(n=1.490, a_sol=5.0,  k=0.19, rho=1180., cp=1450., eps_ir=0.90),
    'glass_lowiron': dict(n=1.520, a_sol=2.0,  k=1.00, rho=2500., cp=840.,  eps_ir=0.84),
    'etfe_film':     dict(n=1.400, a_sol=20.0, k=0.24, rho=1750., cp=1000., eps_ir=0.60),
    'fep_film':      dict(n=1.340, a_sol=10.0, k=0.20, rho=2150., cp=1170., eps_ir=0.50),
}

# Materials built from published data (see MATERIALS_SOURCES.md for citations).
#   ir_bands : 2-band fit to Wallner et al. ISES 1999 Fig. 7 (fit_ir_bands.py)
#   a_sol    : Wallner: solar (300-2500 nm) absorption coeff. < 0.1 cm-1 for all
#              films -> 5 /m used, bounded 0-10 /m
#   scatter_back : half of Wallner's per-film surface-dominated solar scattering
#              (sigma_S * Z ~ 0.025 CA, ~0.017 PC); 'optical' grade uses the
#              TAC haze of 0.5 % per 3 stacked films (Konica Minolta 2014)
_CA = dict(n=1.49, a_sol=5.0, k=0.25, rho=1300., cp=1500., ir_n=1.49,
           ir_bands=[(0.4918, 1e6), (0.5082, 13392.4)])
SHEET_MATERIALS.update({
    'cellulose_acetate':         dict(_CA, scatter_back=0.0125),
    'cellulose_acetate_optical': dict(_CA, scatter_back=0.0008),
    'pc_wallner': dict(n=1.59, a_sol=5.0, k=0.20, rho=1200., cp=1250., ir_n=1.59,
                       ir_bands=[(0.3736, 1e6), (0.6264, 7451.0)], scatter_back=0.0085),
    'pmma_wallner': dict(n=1.49, a_sol=5.0, k=0.19, rho=1180., cp=1450., ir_n=1.49,
                         ir_bands=[(0.3684, 1e6), (0.6316, 7090.7)], scatter_back=0.025),
    'pet_wallner': dict(n=1.58, a_sol=5.0, k=0.15, rho=1380., cp=1100., ir_n=1.58,
                        ir_bands=[(0.3809, 1e6), (0.6191, 9799.1)], scatter_back=0.019),
})

_HEMI_TH = np.radians(np.arange(0.5, 90.0, 1.0))
_HEMI_W = np.sin(2*_HEMI_TH) / np.sin(2*_HEMI_TH).sum()


def gray_slab_hemispherical(kappa, Z, n):
    """
    Hemispherical (absorptance, transmittance) of a gray slab: Fresnel faces
    at constant n, internal path Z/cos(theta_t), both polarisations, incoherent.
    This is the forward model Wallner et al. (1999) inverted to get kappa_IR.
    """
    rs, rp, cos_t = _fresnel(n, np.cos(_HEMI_TH))
    ti = np.exp(-kappa*Z/cos_t)
    a = t = 0.0
    for r in (rs, rp):
        R, T, A = _plate(r, ti)
        a += 0.5*(_HEMI_W @ A)
        t += 0.5*(_HEMI_W @ T)
    return float(a), float(t)


def sheet_ir(material, thickness):
    """
    Broadband thermal-IR hemispherical (emissivity, transmittance) of a sheet.

    Materials with 'ir_bands' = [(planck_fraction, kappa [1/m]), ...] and 'ir_n'
    get thickness-dependent values (sum of gray bands, see fit_ir_bands.py).
    Others are treated as IR-opaque with emissivity 'eps_ir'.
    """
    m = SHEET_MATERIALS[material] if isinstance(material, str) else material
    if 'ir_bands' not in m:
        return m['eps_ir'], 0.0
    eps = tr = 0.0
    for f, kappa in m['ir_bands']:
        a, t = gray_slab_hemispherical(kappa, thickness, m['ir_n'])
        eps += f*a
        tr += f*t
    return eps, tr


# Optical penalty of one transparent low-e coating (pyrolytic FTO-class,
# "high solar gain").  Solar-band, angle-independent, per coating.
LOWE_OPTICS = dict(R=0.07, T=0.88, A=0.05)


@dataclass
class Sheet:
    n: float
    thickness: float            # m
    a_sol: float                # 1/m
    k: float
    rho: float
    cp: float
    eps_top: float              # IR emissivity of the upward-facing face
    eps_bot: float              # IR emissivity of the downward-facing face
    t_ir: float = 0.0           # broadband IR transmittance (films)
    ar_factor: float = 1.0      # multiplies Fresnel reflectance of each face
    coatings: int = 0           # number of low-e coatings on this sheet
    scatter_back: float = 0.0   # solar fraction back-scattered per sheet (surface haze)


@dataclass
class Gap:
    d: float                    # m
    p_gas: float = 600.0        # Pa, CO2
    rib_frac: float = 0.0       # rib area fraction (extruded multiwall)
    rib_k: float = 0.20
    rib_rho: float = 1200.0
    solid: bool = False         # MSC-016: conduction-only link inside a solid slab (no gas)


@dataclass
class Stack:
    sheets: List[Sheet]
    gaps: List[Gap]
    label: str = ''
    optics: object = None       # MSC-016: fixed optics (memo_slab); None = adding method

    @property
    def N(self):
        return len(self.sheets)

    @property
    def areal_mass(self):
        m = sum(s.rho * s.thickness for s in self.sheets)
        m += sum(g.rib_frac * g.rib_rho * g.d for g in self.gaps)
        return m

    @property
    def total_thickness(self):
        return sum(s.thickness for s in self.sheets) + sum(g.d for g in self.gaps)


def make_stack(n_sheets, material='polycarbonate', sheet_thickness=0.001,
               gap=0.010, p_gas=600.0, rib_frac=0.0,
               eps_outer=0.9, eps_inner=0.9, lowe_in_gaps=False, eps_lowe=0.15,
               ar=False, ar_factor=0.25, t_ir=None, label=''):
    """
    Build a uniform stack.  Sheet 0 is outermost.

    eps_outer      : emissivity of the outermost face (memo's outer-coating knob)
    eps_inner      : emissivity of the face looking down at the ground
    lowe_in_gaps   : one low-e face (eps_lowe) per internal gap, on the upper
                     face of the lower sheet, each costing LOWE_OPTICS
    ar             : anti-reflection on every face (Fresnel R x ar_factor)
    t_ir           : IR transmittance per sheet (None -> from material + thickness)
    """
    m = SHEET_MATERIALS[material]
    eps_bulk, t_bulk = sheet_ir(m, sheet_thickness)
    sheets = []
    for i in range(n_sheets):
        eps_t = eps_bulk
        eps_b = eps_bulk
        coats = 0
        if i == 0 and eps_outer is not None:
            eps_t = eps_outer
            if eps_outer < 0.5:
                coats += 1
        if i == n_sheets - 1 and eps_inner is not None:
            eps_b = eps_inner
        if lowe_in_gaps and i > 0:
            eps_t = eps_lowe
            coats += 1
        tir = t_bulk if t_ir is None else t_ir
        if coats:
            tir = 0.0                       # TCO / metal low-e layers are IR-opaque
        eps_t = min(eps_t, 1.0 - tir)
        eps_b = min(eps_b, 1.0 - tir)
        sheets.append(Sheet(n=m['n'], thickness=sheet_thickness, a_sol=m['a_sol'],
                            k=m['k'], rho=m['rho'], cp=m['cp'],
                            eps_top=eps_t, eps_bot=eps_b, t_ir=tir,
                            ar_factor=(ar_factor if ar else 1.0), coatings=coats,
                            scatter_back=m.get('scatter_back', 0.0)))
    gaps = [Gap(d=gap, p_gas=p_gas, rib_frac=rib_frac, rib_k=m['k'], rib_rho=m['rho'])
            for _ in range(n_sheets - 1)]
    return Stack(sheets, gaps, label=label)


# ======================================================================
#  SECTION 2 -- Solar optics (incoherent multi-sheet adding method)
# ======================================================================

def _fresnel(n, cos_i):
    """Air->n interface reflectances (Rs, Rp) and refracted cosine."""
    cos_i = np.clip(cos_i, 1e-9, 1.0)
    sin_t = np.sqrt(1.0 - cos_i**2) / n
    cos_t = np.sqrt(1.0 - sin_t**2)
    rs = ((cos_i - n*cos_t) / (cos_i + n*cos_t))**2
    rp = ((cos_t - n*cos_i) / (cos_t + n*cos_i))**2
    return rs, rp, cos_t


def _plate(r, ti):
    """Symmetric plate: two faces of reflectance r, internal transmittance ti."""
    den = 1.0 - r*r*ti*ti
    R = r + (1.0 - r)**2 * r * ti*ti / den
    T = (1.0 - r)**2 * ti / den
    return R, T, 1.0 - R - T


def _stack_elements(stack, cos_i, pol):
    """List of (R, T, A, owner_sheet) elements for one polarisation."""
    els = []
    for j, s in enumerate(stack.sheets):
        rs, rp, cos_t = _fresnel(s.n, cos_i)
        r = (rs if pol == 's' else rp) * s.ar_factor
        ti = np.exp(-s.a_sol * s.thickness / cos_t)
        R, T, A = _plate(r, ti)
        els.append((R, T, A, j))
        if s.scatter_back > 0.0:
            els.append((s.scatter_back, 1.0 - s.scatter_back, 0.0, j))
        for _ in range(s.coatings):
            els.append((LOWE_OPTICS['R'], LOWE_OPTICS['T'], LOWE_OPTICS['A'], j))
    return els


def _adding(els, n_sheets):
    """Transmittance to ground and absorptance per sheet (symmetric elements)."""
    n = len(els)
    Rb = np.zeros(n + 1)                        # reflectance of elements k.. from above
    for k in range(n - 1, -1, -1):
        R, T, A, _ = els[k]
        Rb[k] = R + T*T*Rb[k+1] / (1.0 - R*Rb[k+1])
    absorbed = np.zeros(n_sheets)
    D = 1.0                                     # downward flux just above element k
    for k in range(n):
        R, T, A, owner = els[k]
        D_next = D * T / (1.0 - R*Rb[k+1])
        U_below = D_next * Rb[k+1]
        absorbed[owner] += A * (D + U_below)
        D = D_next
    return D, absorbed


def stack_optics(stack, cos_i):
    """Unpolarised (T_to_ground, absorptance_per_sheet) at one incidence angle."""
    Ts, As = _adding(_stack_elements(stack, cos_i, 's'), stack.N)
    Tp, Ap = _adding(_stack_elements(stack, cos_i, 'p'), stack.N)
    return 0.5*(Ts + Tp), 0.5*(As + Ap)


class OpticsTable:
    """Angle lookup of stack transmission/absorption plus diffuse averages."""

    def __init__(self, stack, n_theta=180):
        self.theta = np.linspace(0.0, 89.5, n_theta)
        T, A = [], []
        for th in self.theta:
            t, a = stack_optics(stack, math.cos(math.radians(th)))
            T.append(t); A.append(a)
        self.T = np.asarray(T)
        self.A = np.asarray(A)                  # (n_theta, N)
        # Hemispherical (isotropic diffuse) average, weight 2 sin cos
        w = np.sin(np.radians(2*self.theta))
        w = w / w.sum()
        self.T_dif = float(w @ self.T)
        self.A_dif = w @ self.A
        self.T_normal = float(self.T[0])
        self.A_normal = self.A[0]

    def at(self, theta_deg):
        x = theta_deg / (self.theta[1] - self.theta[0])
        i = int(min(max(x, 0.0), len(self.theta) - 2))
        f = min(max(x - i, 0.0), 1.0)
        return ((1-f)*self.T[i] + f*self.T[i+1],
                (1-f)*self.A[i] + f*self.A[i+1])


def cos_zenith(dfrac, lat_deg, day_of_year):
    """Same geometry as mars_insolation()."""
    lat = math.radians(lat_deg)
    LS = 2.0*math.pi*((day_of_year % MARS_YEAR_SOLS) / MARS_YEAR_SOLS)
    delta = math.asin(math.sin(MARS_OBLIQUITY)*math.sin(LS))
    H = 2.0*math.pi*(dfrac - 0.5)
    return math.sin(lat)*math.sin(delta) + math.cos(lat)*math.cos(delta)*math.cos(H)


def insolation_weighted_tau(T_of_theta, T_dif, lat_deg=30.0, dust_fn=None,
                            n_sols=669, n_per_sol=48):
    """
    Annual energy-weighted transmittance using the model's own direct/diffuse
    split.  T_of_theta(theta_deg) -> transmittance of the direct beam.
    """
    num = den = 0.0
    for sol in np.linspace(0, MARS_YEAR_SOLS, n_sols, endpoint=False):
        tau_d = 0.45 if dust_fn is None else dust_fn(sol)
        for f in (np.arange(n_per_sol) + 0.5) / n_per_sol:
            g, d, s = mars_insolation(f, lat_deg, tau_d, sol, return_components=True)
            if g <= 0:
                continue
            cz = cos_zenith(f, lat_deg, sol)
            th = math.degrees(math.acos(min(max(cz, 0.0), 1.0)))
            num += d*T_of_theta(th) + s*T_dif
            den += g
    return num / den


# ======================================================================
#  SECTION 3 -- Gap heat transfer
# ======================================================================

def co2_props(T, p):
    """CO2 transport properties at temperature T [K], pressure p [Pa]."""
    k   = 0.0129 * (T/250.0)**1.36          # W/m/K   (200-300 K fit)
    mu  = 1.26e-5 * (T/250.0)**0.95         # Pa s
    cp  = 790.0 * (T/250.0)**0.40           # J/kg/K
    rho = p * M_CO2 / (R_GAS * T)
    return k, mu, cp, rho


M_AIR = 0.02897                  # kg mol-1, dry air
G_EARTH = 9.81                   # m s-2


def air_props(T, p):
    """
    Dry-air transport properties at temperature T [K], pressure p [Pa].
    MSC-016: ISO 15099:2003 linear fits as reproduced in LBNL Modelica Buildings 3.0.0,
    Buildings.HeatTransfer.Data.Gases (air: k, mu, cp coefficients, MM 28.97e-3), and
    LBNL Windows-CalcEngine GasCreator.cpp (same digits).  No validity range is stated.
    """
    k   = 2.873e-3 + 7.760e-5*T              # W/m/K
    mu  = 3.723e-6 + 4.94e-8*T               # Pa s
    cp  = 1002.737 + 1.2324e-2*T             # J/kg/K
    rho = p * M_AIR / (R_GAS * T)
    return k, mu, cp, rho


# MSC-016: gap gas is a planet setting (Planet.gap_gas); 'co2' reproduces MSC-010.
GASES = {
    'co2': dict(props=co2_props, M=M_CO2, gamma=1.29),
    'air': dict(props=air_props, M=M_AIR, gamma=1.40),
}

# Hollands et al. (1976) range of validity: Ra up to 1e5 (OSTI abstract 7361946;
# LBNL WINDOW Technical Documentation 2018, Eq. 5-49).  Steps beyond it are counted.
RA_MAX_HOLLANDS = 1.0e5
ra_out_of_range = [0]


def gap_rayleigh(T_up, T_lo, d, p, gas='co2', g=G_MARS):
    """Rayleigh number of a horizontal gap heated from below (0 if stable)."""
    if T_lo <= T_up:
        return 0.0
    Tm = 0.5*(T_up + T_lo)
    k, mu, cp, rho = GASES[gas]['props'](Tm, p)
    return g * (T_lo - T_up)/Tm * d**3 / ((mu/rho)*(k/(rho*cp)))


def gas_gap_conductance(T_up, T_lo, d, p, accommodation=0.9, convect=True,
                        gas='co2', g=G_MARS):
    """
    Conduction (+convection) across a horizontal gas gap [W/m2/K].
    T_up: upper (outer) sheet, T_lo: lower (inner) sheet.
    gas, g: gap gas key in GASES and gravity [m/s2] (MSC-016 planet settings).
    """
    Tm = 0.5*(T_up + T_lo)
    gp = GASES[gas]
    k, mu, cp, rho = gp['props'](Tm, p)
    gamma, Pr = gp['gamma'], mu*cp/k
    mfp = mu/p * math.sqrt(math.pi*R_GAS*Tm/(2.0*gp['M']))
    g_jump = (2.0 - accommodation)/accommodation * 2.0*gamma/(gamma + 1.0) * mfp / Pr
    h = k / (d + 2.0*g_jump)
    if convect and T_lo > T_up:                     # heated from below -> unstable
        nu = mu / rho
        alpha = k / (rho*cp)
        Ra = g * (T_lo - T_up)/Tm * d**3 / (nu*alpha)
        if Ra > RA_MAX_HOLLANDS:
            ra_out_of_range[0] += 1
        Nu = 1.0 + 1.44*max(0.0, 1.0 - 1708.0/Ra) + max(0.0, (Ra/5830.0)**(1/3) - 1.0) \
            if Ra > 0 else 1.0
        h *= Nu
    return h


def rib_conductance(gap):
    return gap.rib_k * gap.rib_frac / gap.d


def radiation_matrix(stack, eps_ground):
    """
    Linear map from sources s = [I_sky, E_1..E_N, E_ground] (E = sigma T^4)
    to net IR absorbed by each sheet and by the ground: q = Q @ s.
    Solves the 1-D radiosity network with transmitting, reflecting,
    emitting sheets.  Returns Q (N+1, N+2) and escape row u0 (N+2,).
    """
    N = stack.N
    # unknown vector x = [D_1..D_N, U_0..U_{N-1}];  D_0 = I_sky, U_N = eg E_g + (1-eg) D_N
    nx = 2*N
    A = np.zeros((nx, nx))
    B = np.zeros((nx, N + 2))
    iD = lambda j: j - 1                  # D_j, j = 1..N
    iU = lambda j: N + j                  # U_j, j = 0..N-1

    def add_D(row, j, coef):              # coef * D_j  (j may be 0 -> source)
        if j == 0:
            B[row, 0] -= coef
        else:
            A[row, iD(j)] += coef

    def add_U(row, j, coef):              # coef * U_j  (j may be N -> ground relation)
        if j == N:
            B[row, N + 1] -= coef * eps_ground
            A[row, iD(N)] += coef * (1.0 - eps_ground)
        else:
            A[row, iU(j)] += coef

    for j in range(1, N + 1):
        s = stack.sheets[j - 1]
        rho_t = 1.0 - s.eps_top - s.t_ir
        rho_b = 1.0 - s.eps_bot - s.t_ir
        # D_j = t D_{j-1} + rho_b U_j + eps_b E_j
        r = 2*(j - 1)
        A[r, iD(j)] += 1.0
        add_D(r, j - 1, -s.t_ir)
        add_U(r, j, -rho_b)
        B[r, j] += s.eps_bot
        # U_{j-1} = t U_j + rho_t D_{j-1} + eps_t E_j
        r += 1
        A[r, iU(j - 1)] += 1.0
        add_U(r, j, -s.t_ir)
        add_D(r, j - 1, -rho_t)
        B[r, j] += s.eps_top

    X = np.linalg.solve(A, B)             # x = X @ s

    def D(j):
        if j == 0:
            e = np.zeros(N + 2); e[0] = 1.0
            return e
        return X[iD(j)]

    def U(j):
        if j == N:
            e = np.zeros(N + 2); e[N + 1] = eps_ground
            return e + (1.0 - eps_ground) * X[iD(N)]
        return X[iU(j)]

    Q = np.zeros((N + 1, N + 2))
    for j in range(1, N + 1):
        s = stack.sheets[j - 1]
        Q[j - 1] = s.eps_top*D(j - 1) + s.eps_bot*U(j)
        Q[j - 1, j] -= (s.eps_top + s.eps_bot)
    Q[N] = eps_ground*D(N)
    Q[N, N + 1] -= eps_ground
    return Q, U(0)


# ======================================================================
#  SECTION 4 -- Surface couplings matching the base model
# ======================================================================

def _harm(a, b):
    return 2.0*a*b/(a + b)


def h_outer_base():
    """Base-model link: Dirichlet outside-air node -> envelope top node."""
    return _harm(K_OUT_AIR, K_REF_ENV) / (0.5*(DX_OUT_AIR + DX_REF_ENV))


def h_inner_base(k_gas=K_CO2, k_water=2.1, dx_water=0.01):
    """Base-model series link: envelope bottom node -> inside air -> water top."""
    r1 = 0.5*(DX_REF_ENV + DX_IN_AIR) / _harm(K_REF_ENV, k_gas)
    r2 = 0.5*(DX_IN_AIR + dx_water) / _harm(k_gas, k_water)
    return 1.0 / (r1 + r2)


def inner_latent_flux(T_water, T_sheet, water_activity=0.94, P_co2=P_CO2_INSIDE,
                      L=DX_IN_AIR, D_ref=1.4e-5, L_evap=2.50e6, L_subl=2.83e6):
    """
    Latent heat flux [W/m2] from the water surface to a colder inner
    sheet: vapour diffuses across the still inside air (L thick, no convection
    at these pressures), condenses or frosts on the sheet and drains back.
    Stefan diffusion through stagnant CO2; zero when the sheet is not colder
    or its saturation pressure is above the water's vapour pressure.
    """
    if T_sheet >= T_water:
        return 0.0
    liquid = T_water >= melt_point_from_aw(water_activity)
    p_src = water_activity*(_psat_liq(T_water) if liquid else _psat_ice(T_water))
    p_snk = _psat_liq(T_sheet) if T_sheet >= 273.15 else _psat_ice(T_sheet)
    if p_src <= p_snk:
        return 0.0
    Tm = 0.5*(T_water + T_sheet)
    P = P_co2*Tm/273.15 + p_src                      # total pressure, sealed cell
    DP = D_ref*(Tm/273.15)**1.75*101325.0            # D*P is pressure-independent
    J = DP*M_H2O/(R_GAS*Tm*L) * math.log((P - p_snk)/(P - p_src))   # kg/m2/s
    L_v = L_evap if T_sheet >= 273.15 else L_subl
    return L_v*J


def inner_latent_conductance(T_water, T_sheet, water_activity=0.94):
    """inner_latent_flux expressed as a conductance [W/m2/K]."""
    if T_sheet >= T_water:
        return 0.0
    return inner_latent_flux(T_water, T_sheet, water_activity)/(T_water - T_sheet)


# ======================================================================
#  SECTION 5 -- Steady state and equivalent slab conductance
# ======================================================================

@dataclass
class SteadyResult:
    q_loss: float               # W/m2 leaving the ground
    T_sheets: np.ndarray
    G_stack: float              # q / (T_inner_sheet - T_outer_sheet)
    G_eq: float                 # slab G in the base model with the same loss
    h_gas_mean: float           # mean per-gap gas+rib conductance (no radiation)


def steady_state(stack, T_ground=277.15, T_amb=209.0, I_sky=37.0,
                 eps_ground=0.98, k_gas_inside=K_CO2, eps_in_slab=0.9,
                 L_slab=0.020, iters=200, condense_inner=False, water_activity=0.94,
                 gas='co2', g=G_MARS, p_gap=None):
    """Night-time steady state of ground + stack, no sun.  condense_inner adds
    latent transport from the water to the inner sheet (inner_latent_conductance).
    gas, g, p_gap: MSC-016 gap-gas switch (p_gap None = each Gap's p_gas)."""
    N = stack.N
    Q, _ = radiation_matrix(stack, eps_ground)
    h_out = h_outer_base()
    h_in = h_inner_base(k_gas_inside)
    T = np.linspace(T_amb + 0.3*(T_ground - T_amb), T_ground - 0.2*(T_ground - T_amb), N) \
        if N > 1 else np.array([0.5*(T_ground + T_amb)])
    E_g = SIGMA_SB*T_ground**4
    for _ in range(iters):
        g_ = np.array([gas_gap_conductance(T[j], T[j+1], gp.d, gp.p_gas if p_gap is None else p_gap,
                                           gas=gas, g=g) + rib_conductance(gp)
                       for j, gp in enumerate(stack.gaps)])
        s = np.concatenate([[I_sky], SIGMA_SB*T**4, [E_g]])
        F = Q[:N] @ s
        Jm = Q[:N, 1:N+1] * (4.0*SIGMA_SB*T**3)[None, :]
        F = F.copy()
        L = np.zeros((N, N))
        for j in range(N - 1):
            F[j]   += g_[j]*(T[j+1] - T[j])
            F[j+1] += g_[j]*(T[j] - T[j+1])
            L[j, j] -= g_[j]; L[j+1, j+1] -= g_[j]
            L[j, j+1] += g_[j]; L[j+1, j] += g_[j]
        F[0]  += h_out*(T_amb - T[0]);   L[0, 0] -= h_out
        F[-1] += h_in*(T_ground - T[-1]); L[-1, -1] -= h_in
        if condense_inner:                          # latent flux and its slope (Newton)
            q0 = inner_latent_flux(T_ground, T[-1], water_activity)
            q1 = inner_latent_flux(T_ground, T[-1] + 1e-3, water_activity)
            F[-1] += q0; L[-1, -1] += (q1 - q0)/1e-3
        dT = np.linalg.solve(L + Jm, -F)
        T = T + np.clip(dT, -20 if not condense_inner else -2, 20 if not condense_inner else 2)
        if np.max(np.abs(dT)) < 1e-7:
            break
    s = np.concatenate([[I_sky], SIGMA_SB*T**4, [E_g]])
    q_lat = inner_latent_flux(T_ground, T[-1], water_activity) if condense_inner else 0.0
    q_ground = float(Q[N] @ s) + h_in*(T[-1] - T_ground) - q_lat
    q_loss = -q_ground
    dT_stack = T[-1] - T[0]
    G_stack = q_loss/dT_stack if (N > 1 and dT_stack > 1e-9) else np.inf
    h_gaps = [gas_gap_conductance(T[j], T[j+1], gp.d, gp.p_gas if p_gap is None else p_gap,
                                  gas=gas, g=g) + rib_conductance(gp)
              for j, gp in enumerate(stack.gaps)]
    G_eq = equivalent_slab_G(q_loss, T_ground, T_amb, I_sky,
                             stack.sheets[0].eps_top, eps_in_slab, eps_ground,
                             h_out, h_in, L_slab)
    return SteadyResult(q_loss, T, G_stack, G_eq,
                        float(np.mean(h_gaps)) if h_gaps else np.nan)


def slab_loss(G, T_ground, T_amb, I_sky, eps_out, eps_in, eps_ground, h_out, h_in,
              L_slab=0.020, dx=DX_REF_ENV):
    """Heat loss of the base-model slab envelope of nominal G = k/L."""
    Gn = G * L_slab / (L_slab - dx)            # node-centre to node-centre
    eff = 1.0/(1.0/eps_in + 1.0/eps_ground - 1.0)

    def resid(Tb):
        q = eff*SIGMA_SB*(T_ground**4 - Tb**4) + h_in*(T_ground - Tb)
        Tt = Tb - q/Gn
        # max(.,0) keeps q_out monotone in Tt so the bracket is valid
        q_out = eps_out*(SIGMA_SB*max(Tt, 0.0)**4 - I_sky) + h_out*(Tt - T_amb)
        return q - q_out
    Tb = brentq(resid, 50.0, T_ground)
    return eff*SIGMA_SB*(T_ground**4 - Tb**4) + h_in*(T_ground - Tb)


def equivalent_slab_G(q, T_ground, T_amb, I_sky, eps_out, eps_in, eps_ground,
                      h_out, h_in, L_slab=0.020):
    """Nominal slab G giving loss q; inf if q exceeds the G -> inf limit."""
    args = (T_ground, T_amb, I_sky, eps_out, eps_in, eps_ground, h_out, h_in, L_slab)
    if q >= slab_loss(1e4, *args):
        return np.inf
    if q <= slab_loss(1e-3, *args):
        return 1e-3
    return brentq(lambda G: slab_loss(G, *args) - q, 1e-3, 1e4, xtol=1e-6)


# ======================================================================
#  SECTION 5b -- Earth surface and inside-air physics (MSC-016 E6-E7)
# ======================================================================

# Water vapour in air: D = D_H2O_AIR_REF (T/273.15)^1.81 (101325/p), Massman (1998)
# form; value pending source check (notes/DECISIONS.md).
D_H2O_AIR_REF = 2.178e-5          # m2/s at 273.15 K, 101325 Pa
P_CAP_FRAC = 0.99                 # D2: vapour pressure capped below total pressure
K_AIR_STILL = 0.025               # W/m/K, still air near 290 K, for latent transfer without convection


def wind_at_height(v10, z, z0):
    """Neutral log-law wind at height z from the 10 m wind [m/s]."""
    return v10 * math.log(z/z0) / math.log(10.0/z0)


def h_outer_wind(v10, corr='iso6946', z=2.0, z0=0.03):
    """Outer convective coefficient [W/m2/K] from the 10 m wind (E6).
    iso6946: h_c = 4 + 4v, convection only (LBNL Modelica Buildings 14.0.0,
      ExteriorConvectionCoefficient, attributed to TARCOG 2006; ISO 6946 not opened).
    mcadams: h = 5.7 + 3.8v, w < 5 m/s (KOLEKTOR 2.2 handbook Eq. 2.13); said to include
      free convection and radiation (MDPI Fluids 9(1):17, Eq. 6), so sensitivity only.
    Neither source states the wind height; v is taken at roof height (ASSUMED)."""
    v = wind_at_height(max(v10, 0.0), z, z0)
    if corr == 'iso6946':
        return 4.0 + 4.0*v
    if corr == 'mcadams':
        return 5.7 + 3.8*v
    raise ValueError(corr)


def inside_convection(T_water, T_sheet, p, d=DX_IN_AIR):
    """Air layer between water (below) and inner sheet (above): Hollands, 1 atm air."""
    return gas_gap_conductance(T_sheet, T_water, d, p, gas='air', g=G_EARTH)


def psat_surface(T):
    """Saturation vapour pressure over liquid (T >= 273.15 K) or ice [Pa]."""
    return float(_psat_liq(T)) if T >= 273.15 else float(_psat_ice(T))


def vapour_density(p_v, T):
    return p_v*M_H2O/(R_GAS*T)


def mass_transfer_coeff(h_c, T, p):
    """Chilton-Colburn analogy h_m = h_c / (rho cp Le^(2/3)) [m/s] for vapour in air."""
    k, mu, cp, rho = air_props(T, p)
    D = D_H2O_AIR_REF*(T/273.15)**1.81*(101325.0/p)
    Le = k/(rho*cp)/D
    return h_c/(rho*cp*Le**(2.0/3.0))


def latent_fluxes(T_w, T_s, h_c, p, Q, rho_v_out, water_activity, liquid, L_w, L_s):
    """
    Vapour balance of a well-mixed inside air layer between the water surface and
    the inner sheet, exchanging Q [m3/s per m2 floor] with outside air (Q = 0: sealed).
    Each face has mass conductance b = 2 h_m (the layer's h_m split in two).
    Returns (q_water_loss, q_sheet_gain [W/m2], E evaporation, C condensation [kg/m2/s]).
    Low mass-flux form; vapour pressures capped at P_CAP_FRAC p (D2).
    """
    Tm = 0.5*(T_w + T_s)
    b = 2.0*mass_transfer_coeff(max(h_c, 1e-6), Tm, p)
    p_w = water_activity*(float(_psat_liq(T_w)) if liquid else float(_psat_ice(T_w)))
    p_w = min(p_w, P_CAP_FRAC*p)
    p_s = min(psat_surface(T_s), P_CAP_FRAC*p)
    rw, rs = vapour_density(p_w, T_w), vapour_density(p_s, T_s)
    ra = (b*rw + Q*rho_v_out)/(b + Q) if (b + Q) > 0 else rw
    if ra > rs:                                     # condensing on the inner sheet
        ra = (b*rw + Q*rho_v_out + b*rs)/(2.0*b + Q)
    E = b*(rw - ra)
    C = max(0.0, b*(ra - rs))
    L_evap = L_w if liquid else L_s
    L_cond = L_w if T_s >= 273.15 else L_s
    return L_evap*E, L_cond*C, E, C


def exchange_split(h, m):
    """
    A conductance h between two surfaces through a well-mixed air volume that is
    flushed with outside air at heat-capacity rate m [W/m2/K]: each face couples to
    the air with 2h.  Returns (g_between, g_each_face_to_outside).
    """
    if m <= 0.0:
        return h, 0.0
    a = 2.0*h
    return a*a/(2.0*a + m), a*m/(2.0*a + m)


# ======================================================================
#  SECTION 6 -- Transient model with a resolved multilayer envelope
# ======================================================================

class _GapCutConduction(ImplicitConduction1D):
    """
    Conduction solver with selected interfaces removed (gaps are handled by
    the envelope sub-solve) and the two envelope surface links pinned to the
    base model's k = K_REF_ENV values.
    """

    def __init__(self, *args, cut=(), i_out=None, i_in=None, i_air=None,
                 cut_outer=False, cut_inner=False, **kw):
        self.cut, self.i_out, self.i_in, self.i_air = list(cut), i_out, i_in, i_air
        self.cut_outer, self.cut_inner = cut_outer, cut_inner
        super().__init__(*args, **kw)

    def _build_matrix(self):
        if self.cut_outer or self.cut_inner:       # MSC-016: links moved to the envelope sub-solve
            if self.cut:
                self.k_int[self.cut] = 0.0
            if self.cut_outer:
                self.k_int[self.i_out] = 0.0
            if self.cut_inner:
                self.k_int[self.i_in] = 0.0         # last sheet -> inside air
                self.k_int[self.i_air] = 0.0        # inside air -> water
            if not self.cut_outer:
                self.k_int[self.i_out] = _harm(K_OUT_AIR, K_REF_ENV) * \
                    (0.5*(self.dx[self.i_out] + self.dx[self.i_out + 1])) / \
                    (0.5*(DX_OUT_AIR + DX_REF_ENV))
            if not self.cut_inner:
                self.k_int[self.i_in] = _harm(K_REF_ENV, self.k[self.i_air]) * \
                    (0.5*(self.dx[self.i_in] + self.dx[self.i_in + 1])) / \
                    (0.5*(DX_REF_ENV + DX_IN_AIR))
            ImplicitConduction1D._build_matrix(self)
            return
        if self.cut:
            self.k_int[self.cut] = 0.0
        # interface i joins nodes i and i+1
        self.k_int[self.i_out] = _harm(K_OUT_AIR, K_REF_ENV) * \
            (0.5*(self.dx[self.i_out] + self.dx[self.i_out + 1])) / \
            (0.5*(DX_OUT_AIR + DX_REF_ENV))
        k_gas = self.k[self.i_air]
        self.k_int[self.i_in] = _harm(K_REF_ENV, k_gas) * \
            (0.5*(self.dx[self.i_in] + self.dx[self.i_in + 1])) / \
            (0.5*(DX_REF_ENV + DX_IN_AIR))
        super()._build_matrix()


class MultilayerGreenhouseModel(MartianGreenhouseModel):
    """
    MartianGreenhouseModel whose envelope is a resolved stack of sheets.

    Each sheet is one node.  Per timestep:
      1. Solar: per-sheet absorption and transmission from the optics table
         (direct beam at the true zenith angle, diffuse hemispherical), or
         normal-incidence for everything if angle_dependent=False (the
         Memo 1.2 convention).
      2. Envelope sub-solve (implicit, radiation linearised): gap gas
         conduction/convection, ribs, full IR network incl. sky and ground.
      3. Column conduction as in the base model, with gap interfaces cut.
    """

    def __init__(self, stack: Stack, angle_dependent=True, condense_inner=False, **kwargs):
        self.stack = stack
        self.angle_dependent = angle_dependent
        self.condense_inner = condense_inner
        self.q_latent_sum = 0.0                     # J/m2 carried to the inner sheet
        self.topup_kg = 0.0                         # MSC-016 D4: water replaced [kg/m2]
        self.h_out_last = np.nan
        super().__init__(**kwargs)

        env = self.env_indices
        if len(env) != stack.N:
            raise ValueError('envelope layer must have one node per sheet')
        for i, s in zip(env, stack.sheets):
            self.dx[i], self.k[i], self.rho[i], self.cp[i] = s.thickness, s.k, s.rho, s.cp
            self.tau[i], self.sw_abs_frac[i] = 1.0, 0.0
        self.depth_centre = np.cumsum(self.dx) - 0.5*self.dx

        self.optics = stack.optics if stack.optics is not None else OpticsTable(stack)
        self.Qrad, self.u0_rad = radiation_matrix(stack, self.eps_top_surface)
        self.C_sheet = np.array([s.rho*s.cp*s.thickness for s in stack.sheets])

    def _gap_p(self, gp):
        """Gap gas pressure [Pa] under the planet's gap_p setting (MSC-016 E5)."""
        mode = self.planet.gap_p
        if mode is None or gp.solid:
            return gp.p_gas
        if mode == 'ambient':
            return self.p_surf
        return float(mode)

    def _make_conduction(self):
        env = self.env_indices
        earth = self.earth is not None
        return _GapCutConduction(
            self.Nx, self.dx, self.dt_cond, self.k, self.rho, self.cp,
            cut=env[:-1], i_out=env[0] - 1, i_in=env[-1], i_air=self.iinside,
            cut_outer=earth and self.planet.wind_outer,
            cut_inner=earth and self.planet.inside_conv)

    # -- MSC-016 Earth envelope step --------------------------------------

    def _exchange_m(self, T_amb):
        """Heat-capacity rate of the exchange air flow [W/m2/K] (0 when sealed)."""
        pl = self.planet
        if pl.air_mode == 'sealed':
            return 0.0
        Q = pl.exchange_ach*pl.exchange_height/3600.0          # m3/s per m2 floor
        k, mu, cp, rho = air_props(T_amb, self.p_surf)
        return rho*cp*Q

    def _energy_step_earth(self, T, sol_frac, sol_number, T_amb, dt):
        """
        Sheets and the top water node solved together, implicitly: IR network,
        gap gas, outer wind convection (E6), inside convection, latent transfer
        and air exchange (E7), all linearised about the old temperatures.
        Unknowns x = [T_sheet_0 .. T_sheet_N-1, T_water_top].
        """
        pl, c = self.planet, self.clim
        env, N, iw = self.env_indices, self.stack.N, self.isurface_solid
        a = self.audit
        E0 = self._stored_energy(T)
        I_trans, S = self._solar_split(sol_frac, sol_number)
        T = self.solar.step(T, I_trans)
        a['solar'] += self._stored_energy(T) - E0 + dt*S.sum()

        x0 = np.append(T[env], T[iw])
        Cw = self.rho[iw]*self.cp[iw]*self.dx[iw]
        Cx = np.append(self.C_sheet, Cw)
        src = np.concatenate([[self.ir_in], SIGMA_SB*x0**4])
        R0 = self.Qrad @ src                                   # (N+1,)
        Jm = self.Qrad[:, 1:] * (4.0*SIGMA_SB*x0**3)[None, :]
        M = np.diag(Cx/dt) - Jm
        rhs = Cx/dt*x0 + np.append(S, 0.0) + R0 - Jm @ x0
        ext = np.zeros(N + 1)                                  # coefficient to T_amb per row
        m_ex = self._exchange_m(T_amb)

        for j, gp in enumerate(self.stack.gaps):
            gj = gas_gap_conductance(x0[j], x0[j+1], gp.d, self._gap_p(gp),
                                     gas=pl.gap_gas, g=pl.gap_g) + rib_conductance(gp)
            g_amb = 0.0
            if pl.air_mode == 'leaky_stack':
                gj, g_amb = exchange_split(gj, m_ex)
            M[j, j] += gj; M[j+1, j+1] += gj
            M[j, j+1] -= gj; M[j+1, j] -= gj
            ext[j] += g_amb; ext[j+1] += g_amb

        if pl.wind_outer:
            h_out = h_outer_wind(c['wind10'], pl.outer_corr, pl.roof_height, pl.z0)
            ext[0] += h_out
            self.h_out_last = h_out

        h_c = 0.0
        if pl.inside_conv:
            h_c = inside_convection(x0[N], x0[N-1], self.p_surf)
            g_ws, g_amb = exchange_split(h_c, m_ex)
            M[N-1, N-1] += g_ws; M[N, N] += g_ws
            M[N-1, N] -= g_ws; M[N, N-1] -= g_ws
            ext[N-1] += g_amb; ext[N] += g_amb
            T_a = (2*h_c*(x0[N] + x0[N-1]) + m_ex*T_amb)/(4*h_c + m_ex) if (4*h_c + m_ex) > 0 \
                else 0.5*(x0[N] + x0[N-1])
            T[self.iinside] = T_a                              # bookkeeping only (isolated node)

        lat = None
        if pl.inside_latent:
            Q = 0.0 if pl.air_mode == 'sealed' else pl.exchange_ach*pl.exchange_height/3600.0
            rv_out = vapour_density(min(c['e_vap'], P_CAP_FRAC*self.p_surf), T_amb)
            liquid = self.frac_liq[iw] > 0.0 or x0[N] > self.melt_temperature + 0.05
            hc_lat = h_c if pl.inside_conv else h_inner_base(K_AIR_STILL)
            args = (hc_lat, self.p_surf, Q, rv_out, self.water_activity, liquid,
                    self.latent_heat_evap, self.latent_heat_subl)
            f0 = latent_fluxes(x0[N], x0[N-1], *args)
            fw = latent_fluxes(x0[N] + 1e-3, x0[N-1], *args)
            fs = latent_fluxes(x0[N], x0[N-1] + 1e-3, *args)
            # water loses qw, sheet gains qs; linearise both in (T_w, T_s)
            aw, as_ = (fw[0] - f0[0])/1e-3, (fs[0] - f0[0])/1e-3
            cw, cs = (fw[1] - f0[1])/1e-3, (fs[1] - f0[1])/1e-3
            M[N, N] += aw; M[N, N-1] += as_
            rhs[N] += -f0[0] + aw*x0[N] + as_*x0[N-1]
            M[N-1, N-1] -= cs; M[N-1, N] -= cw
            rhs[N-1] += f0[1] - cw*x0[N] - cs*x0[N-1]
            lat = (f0, aw, as_, cw, cs)

        M[np.diag_indices(N + 1)] += ext
        rhs += ext*T_amb
        x = np.linalg.solve(M, rhs)
        T[env] = x[:N]
        T[iw] = x[N]

        # audit of external exchanges over this step [J/m2]
        a['ir'] += dt*float(np.sum(R0 + Jm @ (x - x0)))
        a['sensible_gain'] += dt*float(np.sum(ext*(T_amb - x)))
        if lat is not None:
            f0, aw, as_, cw, cs = lat
            qw = f0[0] + aw*(x[N] - x0[N]) + as_*(x[N-1] - x0[N-1])
            qs = f0[1] + cw*(x[N] - x0[N]) + cs*(x[N-1] - x0[N-1])
            a['latent_gain'] += -dt*(qw - qs)
            self.topup_kg += dt*(f0[2] - f0[3])
            self.q_latent_sum += qs*dt

        E1 = self._stored_energy(T)
        for _ in range(self.n_cond_sub):
            T = self.conduction.step(T, T_top=T_amb, T_bottom=self.deep_reg_t)
        a['boundary'] += self._stored_energy(T) - E1
        return T

    def _solar_split(self, sol_frac, sol_number):
        if self.earth is None:
            g, d, s = mars_insolation(sol_frac, self.latitude, self.dust_tau, sol_number,
                                      return_components=True)
        else:                                       # MSC-016 E3: weather-file beam + diffuse
            d, s = self.clim['GBH'], self.clim['DHI']
            g = d + s
        if g <= 0.0:
            return 0.0, np.zeros(self.stack.N)
        o = self.optics
        if not self.angle_dependent:
            return g*o.T_normal, g*o.A_normal
        cz = (cos_zenith(sol_frac, self.latitude, sol_number) if self.earth is None
              else self.clim['cosz'])
        th = math.degrees(math.acos(min(max(cz, 0.0), 1.0)))
        T_d, A_d = o.at(th)
        return d*T_d + s*o.T_dif, d*A_d + s*o.A_dif

    def _energy_step(self, T, sol_frac, sol_number, T_amb, dt, sail):
        if sail is not None:
            raise NotImplementedError('solar sails not wired into multilayer model')
        if self.earth is not None:
            return self._energy_step_earth(T, sol_frac, sol_number, T_amb, dt)
        env = self.env_indices
        N = self.stack.N
        isurf = self.isurface_solid

        I_trans, S = self._solar_split(sol_frac, sol_number)
        T = self.solar.step(T, I_trans)             # envelope nodes pass it through

        # --- envelope sub-solve ---
        Ts = T[env].copy()
        E_g = SIGMA_SB*T[isurf]**4
        src = np.concatenate([[self.ir_in], SIGMA_SB*Ts**4, [E_g]])
        R0 = self.Qrad[:N] @ src
        Jm = self.Qrad[:N, 1:N+1] * (4.0*SIGMA_SB*Ts**3)[None, :]
        M = np.diag(self.C_sheet/dt) - Jm
        rhs = self.C_sheet/dt*Ts + S + R0 - Jm @ Ts
        pl = self.planet
        for j, gp in enumerate(self.stack.gaps):
            gj = gas_gap_conductance(Ts[j], Ts[j+1], gp.d, self._gap_p(gp),
                                     gas=pl.gap_gas, g=pl.gap_g) + rib_conductance(gp)
            M[j, j] += gj; M[j+1, j+1] += gj
            M[j, j+1] -= gj; M[j+1, j] -= gj
        h_lat = (inner_latent_conductance(T[isurf], Ts[-1], self.water_activity)
                 if self.condense_inner else 0.0)
        M[-1, -1] += h_lat
        rhs[-1] += h_lat*T[isurf]
        Ts_new = np.linalg.solve(M, rhs)
        T[env] = Ts_new
        q_lat = h_lat*(T[isurf] - Ts_new[-1])     # condensate assumed to drain back
        self.q_latent_sum += q_lat*dt

        src[1:N+1] = SIGMA_SB*Ts_new**4
        q_ground = float(self.Qrad[N] @ src) - q_lat
        T[isurf] += dt*q_ground / (self.rho[isurf]*self.cp[isurf]*self.dx[isurf])

        for _ in range(self.n_cond_sub):
            T = self.conduction.step(T, T_top=T_amb, T_bottom=self.deep_reg_t)
        return T


def build_multilayer_model(cfg, stack, angle_dependent=True, prop_update_every=30,
                           condense_inner=False, planet=None, cls=None, ground_hook=None,
                           **cls_kw):
    """
    Same as build_model_from_config, but with the slab envelope replaced by
    `stack`.  Envelope-related cfg keys (thickness, k, alpha, emissivities of
    the envelope) are ignored; the stack carries them.
    """
    base = build_model_from_config(dict(cfg, THICKNESS_ENVELOPE=stack.N*0.001,
                                        ENV_LAYER_THICKNESS=0.001),
                                   prop_update_every=prop_update_every)
    layers = [dict(l) for l in base.layers]
    props = {k: dict(v) for k, v in base.props.items()}
    props['envelope'] = dict(k=stack.sheets[0].k, rho=stack.sheets[0].rho,
                             cp=stack.sheets[0].cp, tau=1.0, sw_abs_frac=0.0)
    for l in layers:
        if l['name'] == 'envelope':
            l['nodes'] = stack.N
            l['thickness'] = stack.N*stack.sheets[0].thickness
    if ground_hook is not None:                     # MSC-016: replace the ground layers
        layers, props = ground_hook(layers, props)
    return (cls or MultilayerGreenhouseModel)(
        stack, angle_dependent=angle_dependent, condense_inner=condense_inner, **cls_kw,
        layers=layers, props=props,
        latitude=cfg['LATITUDE'], start_date=cfg['START_SOL'],
        temp_csv=cfg['TEMP_CSV_FILE'], irdust_csv=cfg['IRDUST_CSV_FILE'],
        eps_envelope=stack.sheets[0].eps_top,
        eps_envelope_in=stack.sheets[-1].eps_bot,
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
