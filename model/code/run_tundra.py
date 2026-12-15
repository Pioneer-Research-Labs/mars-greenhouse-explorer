"""
MSC-016 Q2 / Phase 2.3: tundra runs at Utqiagvik.

  python run_tundra.py bare [YEARS] [name=value ...]
      Spin up bare ground from a borehole-shaped profile (DECISIONS D14).
      name=value overrides: albedo, evap_beta.
  python run_tundra.py gh KEY MODE [YEARS]
      Greenhouse KEY on the spun-up bare ground (outputs/tundra_bare_final.npz).

Outputs: outputs/tundra_<tag>_by_year.csv (thaw depth, talik, ground T at 1, 5, 10 m, H),
         outputs/tundra_<tag>.npz (6-hourly ground temperatures), ..._audit.csv
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from earth_setup import earth_planet, EARTH_YEAR_DAYS
from frozen_ground import TundraOpen, build_tundra_bare, build_tundra_greenhouse, T_FREEZE, T_BOTTOM, BOTTOM_DEPTH
from run_earth import parse_mode
from audit import audit_report
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
STORE_S = 6*3600.0


def ground_depths(m):
    """Depth of each ground node centre below the ground top [m]: the pond bottom for a
    greenhouse, the surface for bare ground (whose top 1 cm peat node sits above soil0)."""
    gi = np.asarray(m.ground_idx)
    i_top = m.isurface_solid if isinstance(m, TundraOpen) else gi[0]
    top = np.cumsum(m.dx)[i_top - 1]
    return m.depth_centre[gi] - top


def borehole_profile(m):
    """Starting profile: -9.0 C to 20 m, linear to -9.5 C at 45 m (UAF BR2: about -9 C at
    20 m, -9.5 C at 46 m).  Nodes above the ground (pond, air, sheets) start at -9.0 C."""
    T = np.full(m.Nx, T_FREEZE - 9.0)
    z = ground_depths(m)
    gi = np.asarray(m.ground_idx)
    T[gi] = np.where(z < 20.0, T_FREEZE - 9.0,
                     T_FREEZE - 9.0 + (T_BOTTOM - (T_FREEZE - 9.0))*(z - 20.0)/(BOTTOM_DEPTH - 20.0))
    return T


def thaw_depth(Tmax, z):
    """Deepest point where the yearly maximum temperature reaches 0 C (linear between nodes)."""
    warm = Tmax > T_FREEZE
    if not warm.any():
        return 0.0
    j = np.nonzero(warm)[0].max()
    if j + 1 >= len(z):
        return float(z[j])
    f = (Tmax[j] - T_FREEZE)/(Tmax[j] - Tmax[j + 1])
    return float(z[j] + f*(z[j + 1] - z[j]))


def yearly(m, Tg, t, z, T_top=None):
    rows = []
    n_years = int(round(t.max()/EARTH_YEAR_DAYS))
    for y in range(n_years):
        sel = (t >= y*EARTH_YEAR_DAYS) & (t < (y + 1)*EARTH_YEAR_DAYS)
        if not sel.any():
            continue
        G = Tg[sel]
        Tmax, Tmin = G.max(0), G.min(0)
        # talik: ground that thaws and does not refreeze during the following winter
        talik = bool(((Tmin > T_FREEZE) & (z > 0.05)).any())
        row = dict(year=y + 1, thaw_depth_m=thaw_depth(Tmax, z), talik=talik,
                   T_1m_C=float(np.interp(1.0, z, G.mean(0)) - 273.15),
                   T_5m_C=float(np.interp(5.0, z, G.mean(0)) - 273.15),
                   T_10m_C=float(np.interp(10.0, z, G.mean(0)) - 273.15),
                   T_20m_C=float(np.interp(20.0, z, G.mean(0)) - 273.15))
        if T_top is not None:
            Tt = T_top[sel]
            row.update(H=float(np.mean((Tt >= 4) & (Tt <= 40))), T_top_mean_C=float(Tt.mean()),
                       T_top_min_C=float(Tt.min()), T_top_max_C=float(Tt.max()))
        rows.append(row)
    return pd.DataFrame(rows)


def run_bare(years, over):
    pl = earth_planet('utqiagvik', frozen_ground=True)
    tag = 'bare' + ''.join(f'_{k}{v}' for k, v in over.items())
    m = build_tundra_bare(pl, profile=borehole_profile, **over)
    t0 = time.time()
    m.run(n_sols=years*EARTH_YEAR_DAYS + 1, dt=120.0, store_interval=STORE_S)
    wall = time.time() - t0
    z = ground_depths(m)
    gi = np.asarray(m.ground_idx)
    Tg = m.T_store[:, gi]
    df = yearly(m, Tg, m.time_store, z)
    df.to_csv(OUT / f'tundra_{tag}_by_year.csv', index=False)
    np.savez_compressed(OUT / f'tundra_{tag}.npz', day=m.time_store, z=z,
                        T_ground=(Tg - 273.15).astype(np.float32))
    np.savez_compressed(OUT / f'tundra_{tag}_final.npz', z=z, T=m.T_final[gi], fliq=m.g_fliq)
    aud = audit_report(m, m.E_sens_start, m.L_start, m.T_final)
    pd.DataFrame([dict(tag=tag, wall_s=wall, **aud)]).to_csv(OUT / f'tundra_{tag}_audit.csv', index=False)
    print(df.round(3).to_string(index=False))
    print(f'{tag}: {years} y in {wall:.0f} s, audit resid {aud["residual_frac_of_throughput"]:.1e}', flush=True)


def run_gh(key, mode, years):
    air_mode, kw = parse_mode(mode)
    pl = earth_planet('utqiagvik', frozen_ground=True, air_mode=air_mode, **kw)
    bare = np.load(OUT / 'tundra_bare_final.npz')

    def profile(m):
        T = np.full(m.Nx, bare['T'][0])          # pond, air, sheets start at the ground-top T
        gi = np.asarray(m.ground_idx)
        T[gi] = np.interp(ground_depths(m), bare['z'], bare['T'])
        return T

    stack = D.memo_slab_stack() if key == 'memo_slab' else D.stack(key)
    m = build_tundra_greenhouse(stack, pl, profile=profile, angle_dependent=(key != 'memo_slab'))
    tag = f"gh_{key}_{mode.replace(':', '_').replace('=', '')}"
    t0 = time.time()
    m.run(n_sols=years*EARTH_YEAR_DAYS + 1, dt=120.0, store_interval=STORE_S)
    wall = time.time() - t0
    z = ground_depths(m)
    gi = np.asarray(m.ground_idx)
    Tg = m.T_store[:, gi]
    T_top = m.T_store[:, m.iwater_nodes[0]] - 273.15
    df = yearly(m, Tg, m.time_store, z, T_top)
    df.insert(0, 'mode', mode); df.insert(0, 'key', key)
    df.to_csv(OUT / f'tundra_{tag}_by_year.csv', index=False)
    np.savez_compressed(OUT / f'tundra_{tag}.npz', day=m.time_store, z=z,
                        T_ground=(Tg - 273.15).astype(np.float32), T_top=T_top.astype(np.float32))
    aud = audit_report(m, m.E_sens_start, m.L_start, m.T_final)
    pd.DataFrame([dict(tag=tag, wall_s=wall, **aud)]).to_csv(OUT / f'tundra_{tag}_audit.csv', index=False)
    print(df.round(3).to_string(index=False))
    print(f'{tag}: {years} y in {wall:.0f} s, audit resid {aud["residual_frac_of_throughput"]:.1e}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'bare':
        years = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        over = {k: float(v) for k, v in (a.split('=') for a in sys.argv[3:])}
        run_bare(years, over)
    else:
        run_gh(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 20)
