"""
Real multiwall polycarbonate panels for the webapp presets (Memo 1.2 sources).

Thermaglas (Green-Tek, green-tek.com/thermaglas, read 2026-12-11), triple-wall
16 mm clear: 76 % light (ASTM D-1003 PAR), U 0.42 Btu/h ft2 F = 2.38 W/m2K
(ASTM C-177), 2670 g/m2, ribs every 20 mm.
TopGal (Plaskolite/Polygal brochure fab020_pgl_eu.pdf p. 59), 20 mm X-brace
multiwall clear: 49 % light, K 1.5 W/m2K, 3200 g/m2.

Built as stacks of polycarbonate walls (multilayer.make_stack):
  - wall count from the datasheet / drawing; gaps fill the rest of the thickness;
  - wall thickness from the weight, walls and ribs taken as equally thick (ASSUMED);
  - rib area fraction = rib thickness / rib spacing (TopGal: X-braces counted as
    ribs of 1.5x length, ASSUMED);
  - per-wall back-scatter set so the panel's normal transmission equals the
    published clear light transmission (visible/PAR used for broadband, ASSUMED).
Earth U-value from the model (glazing_check.steady_U) is compared with the datasheet.
"""
import sys
from pathlib import Path

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'model' / 'code'))
from multilayer import make_stack, OpticsTable  # noqa: E402

RHO_PC = 1200.0

PRODUCTS = {
    # key: (label, total mm, walls, weight g/m2, rib spacing mm, rib length factor, LT, U datasheet W/m2K)
    'thermaglas_16_triple': ('Thermaglas 16 mm triple-wall, clear', 16.0, 3, 2670.0, 20.0, 1.0, 0.76, 2.38),
    'topgal_20_x': ('TopGal 20 mm X-brace multiwall, clear', 20.0, 5, 3200.0, 25.0, 1.5, 0.49, 1.5),
}


def geometry(total_mm, walls, weight, spacing_mm, rib_len):
    """Wall thickness t (m), gap (m), rib_frac from weight: walls*t + rib_len*(t/s)*(D - walls*t) = V."""
    V = weight/1000.0/RHO_PC                              # m of solid PC per m2
    D, s = total_mm/1000.0, spacing_mm/1000.0
    t = brentq(lambda t: walls*t + rib_len*(t/s)*(D - walls*t) - V, 1e-6, D/walls)
    gap = (D - walls*t)/(walls - 1)
    return t, gap, rib_len*t/s


def build(key, eps_outer=0.9, walls=None):
    label, D, N, wt, s, rl, LT, _ = PRODUCTS[key]
    N = walls or N
    t, gap, rf = geometry(D, N, wt, s, rl)

    def stack(scatter):
        st = make_stack(N, 'polycarbonate', sheet_thickness=t, gap=gap, rib_frac=rf,
                        eps_outer=eps_outer, eps_inner=None, label=label)
        for sh in st.sheets:
            sh.scatter_back = scatter
        return st
    T0 = OpticsTable(stack(0.0)).T_normal
    if T0 <= LT:
        st = stack(0.0)
    else:
        sc = brentq(lambda x: OpticsTable(stack(x)).T_normal - LT, 0.0, 0.5)
        st = stack(sc)
    st.label = label
    return st, dict(walls=N, wall_mm=t*1e3, gap_mm=gap*1e3, rib_frac=rf, T_clear=T0,
                    T_normal=OpticsTable(st).T_normal, scatter=st.sheets[0].scatter_back)


# ---- noble rhubarb (Rheum nobile) bract glasshouse -----------------------------
# Feng et al. 2023, Commun. Biol. 6:706 (reference/s42003-023-05044-1.pdf): one bract
# transmits 60-80 % at 400-1100 nm (integrating sphere), blocks >95 % of UV, and
# reflects a negligible share, so the loss is absorption. Not in the paper (ASSUMED):
# 2 overlapping bract layers (Devon's earlier estimate), 0.3 mm water-rich leaf
# (k 0.5 W/mK, rho 1000, cp 4000), IR-opaque with emissivity 0.95, n 1.33, 10 mm gap.
RHUBARB = dict(n=1.33, a_sol=0.0, k=0.5, rho=1000., cp=4000., eps_ir=0.95)


def build_rhubarb(T1, layers=2, thick=0.3e-3, gap=0.010):
    from multilayer import SHEET_MATERIALS
    SHEET_MATERIALS['rhubarb_bract'] = RHUBARB

    def stack(a):
        RHUBARB['a_sol'] = a
        return make_stack(layers, 'rhubarb_bract', sheet_thickness=thick, gap=gap,
                          eps_outer=None, eps_inner=None, t_ir=0.0,
                          label=f'Noble rhubarb, {layers} bracts at {T1:.0%}')
    one = lambda a: OpticsTable(make_stack(1, 'rhubarb_bract', sheet_thickness=thick, eps_outer=None,
                                           eps_inner=None, t_ir=0.0)).T_normal
    a = brentq(lambda a: (RHUBARB.__setitem__('a_sol', a), one(a))[1] - T1, 0.0, 5000.0)
    return stack(a)


# ---- abiological glazing (Devon 2026-12-11: glass panes and plastic films) ------
# Stacks as MSC-016 glazing_check.py (Earth U-values checked there). Polyethylene
# film IR (t_ir 0.80, eps 0.15) ASSUMED as in MSC-016 D15. ASSUMED here: double-poly
# inflated gap 50 mm (typical 50-100 mm), ETFE film 0.2 mm. Gaps hold Mars CO2 (600 Pa).
PE_FILM = dict(n=1.51, a_sol=20.0, k=0.33, rho=920., cp=2300., eps_ir=0.15)
GLAZING = {
    'glass1': ('Single glass, 3 mm', dict(n_sheets=1, material='glass_lowiron', sheet_thickness=0.003)),
    'glass2': ('Double glass, 3 mm panes, 6.35 mm gap',
               dict(n_sheets=2, material='glass_lowiron', sheet_thickness=0.003, gap=0.00635)),
    'pe1': ('Single polyethylene film, 0.15 mm', dict(n_sheets=1, material='pe_film', sheet_thickness=0.00015, t_ir=0.80)),
    'pe2': ('Double polyethylene film, 50 mm inflated gap',
            dict(n_sheets=2, material='pe_film', sheet_thickness=0.00015, gap=0.050, t_ir=0.80)),
    'etfe1': ('Single ETFE film, 0.2 mm', dict(n_sheets=1, material='etfe_film', sheet_thickness=0.0002)),
}
# more panes (Devon 2026-12-14, W28; 7-12 added 2026-12-16, W37): 3-12 panes of 3 mm glass, 6.35 mm gaps as glass2 (ASSUMED)
GLAZING.update({f'glass{n}': (f'{n} glass panes, 3 mm, 6.35 mm gaps',
                              dict(n_sheets=n, material='glass_lowiron', sheet_thickness=0.003, gap=0.00635))
                for n in range(3, 13)})


def build_glazing(name):
    from multilayer import SHEET_MATERIALS
    SHEET_MATERIALS.setdefault('pe_film', PE_FILM)
    label, kw = GLAZING[name]
    return make_stack(eps_outer=None, eps_inner=None, label=label, **kw)
