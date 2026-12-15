"""
MSC-016 Phase 2.1: glazing U-values through the full Earth model.

Steady state, no sun, no latent transfer.  The "pond" is held at T_in by an infinite
heat capacity.  Outside air T_out with the sky at air temperature (IR_down = sigma T_out^4,
the usual U-value convention).  U = heat loss / (T_in - T_out).  The inside film is the
model's own 5 cm air layer (Hollands) plus IR to the warm surface.

Conditions (DECISIONS D15): T_in 20 C, T_out 0 C, roof wind 4 m/s, which makes
h_c = 4 + 4v = 20 W/m2K (with radiation, about the ISO/EN external film of 25 W/m2K
used by MSC-010's earth_U).  Wind is also swept 0-7 m/s.

Usage: python glazing_check.py
Output: outputs/glazing_check.csv
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from earth_setup import earth_planet, build_earth_multilayer
from multilayer import make_stack, SHEET_MATERIALS, OpticsTable

OUT = Path(__file__).resolve().parent.parent / 'outputs'
SIGMA = 5.670374419e-8
T_IN, T_OUT = 293.15, 273.15

# Polyethylene film, 0.15 mm (6 mil).  ASSUMED (no opened source): broadband IR
# transmittance 0.80 and emissivity 0.15 (PE is largely IR-transparent); n 1.51.
SHEET_MATERIALS.setdefault('pe_film', dict(n=1.51, a_sol=20.0, k=0.33, rho=920., cp=2300., eps_ir=0.15))

CASES = [
    # name, stack builder, U refs (UGA B792 R -> U, ASAE EP406.4 Table 1)
    ('single glass 3 mm', lambda: make_stack(1, 'glass_lowiron', sheet_thickness=0.003, eps_outer=None, eps_inner=None),
     6.24, 6.2),
    ('double glass, 6.35 mm gap', lambda: make_stack(2, 'glass_lowiron', sheet_thickness=0.003, gap=0.00635,
                                                       eps_outer=None, eps_inner=None), 2.84, 3.7),
    ('single PE film 0.15 mm', lambda: make_stack(1, 'pe_film', sheet_thickness=0.00015, t_ir=0.80,
                                                   eps_outer=None, eps_inner=None), 6.84, 6.2),
    ('10 mm PC twin-wall', lambda: make_stack(2, 'polycarbonate', sheet_thickness=0.0005, gap=0.009, rib_frac=0.035),
     3.0, np.nan),
    ('16 mm PC triple-wall', lambda: make_stack(3, 'polycarbonate', sheet_thickness=0.0005, gap=0.0075, rib_frac=0.035),
     2.225, np.nan),
]


def wind10_for_roof(v_roof, z=2.0, z0=0.03):
    return v_roof*math.log(10.0/z0)/math.log(z/z0)


def steady_U(stack, v_roof, n_steps=4000):
    pl = earth_planet('philly', inside_latent=False)
    m = build_earth_multilayer(stack, pl)
    m.run(n_sols=120/86400, dt=120.0, store_interval=120.0)
    m.clim = dict(T_air=T_OUT, P=101325.0, e_vap=0.0, wind10=wind10_for_roof(v_roof),
                  IR_down=SIGMA*T_OUT**4, GBH=0.0, DHI=0.0, cosz=-1.0)
    m.ir_in, m.p_surf = SIGMA*T_OUT**4, 101325.0
    T = m.T_final.copy()
    iw = m.isurface_solid
    m.rho[iw] *= 1e9
    for _ in range(n_steps):
        T[iw] = T_IN
        a0 = m.audit['ir'] + m.audit['sensible_gain']
        T = m._energy_step_earth(T, 0.0, 0.0, T_OUT, 120.0)
    loss = -(m.audit['ir'] + m.audit['sensible_gain'] - a0)/120.0
    return loss/(T_IN - T_OUT)


def main():
    rows = []
    for name, build, U_uga, U_ep in CASES:
        st = build()
        row = dict(case=name, U_ref_UGA_B792=U_uga, U_ref_EP406=U_ep, tau_normal=OpticsTable(st).T_normal)
        for v in (0.0, 2.0, 4.0, 7.0):
            row[f'U_model_v{v:g}'] = steady_U(st, v)
        rows.append(row)
        print(name, {k: round(v, 2) for k, v in row.items() if k.startswith('U')}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'glazing_check.csv', index=False)


if __name__ == '__main__':
    main()
