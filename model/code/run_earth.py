"""
MSC-016: run designs at an Earth site.

Usage: python run_earth.py SITE MODE KEY [KEY ...]
  SITE : denver, philly, beijing, utqiagvik
  MODE : sealed, exchange, leaky_stack  (append :ach=0.5 etc. to override planet fields)
  KEY  : a designs.STACK_KEYS design, 'memo_slab' or 'open'
  env ML_DAYS (default 3 years + 1 day), ML_STORE (s, default 1200)
Output: outputs/earth_<site>_<mode>_<key>.npz, ..._by_year.csv, ..._audit.csv
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import melt_point_from_aw, DEFAULT_CONFIG
from multilayer import ra_out_of_range
from earth_setup import earth_planet, build_earth_multilayer, build_earth_base, EARTH_YEAR_DAYS
from audit import audit_report
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
STORE_S = float(os.environ.get('ML_STORE', 1200))
DT = 120.0
T_MELT_C = melt_point_from_aw(DEFAULT_CONFIG['WATER_ACTIVITY']) - 273.15


def parse_mode(mode):
    """'exchange:exchange_ach=0.5:outer_corr=mcadams' -> ('exchange', {...})."""
    parts = mode.split(':')
    kw = {}
    for p in parts[1:]:
        k, v = p.split('=')
        try:
            v = float(v)
        except ValueError:
            v = {'True': True, 'False': False}.get(v, v)
        kw[k] = v
    return parts[0], kw


def yearly_stats(t_day, T_C, year_days=EARTH_YEAR_DAYS):
    rows = []
    n_years = int(t_day.max() // year_days)
    for y in range(max(n_years, 1)):
        sel = (t_day >= y*year_days) & (t_day < (y + 1)*year_days)
        T = T_C[sel]
        rows.append(dict(year=y + 1, H=float(np.mean((T >= 4) & (T <= 40))),
                         frac_below_melt=float(np.mean(T < T_MELT_C)),
                         frac_above_40C=float(np.mean(T > 40)),
                         frac_above_100C=float(np.mean(T > 100)),
                         T_mean_C=float(T.mean()), T_min_C=float(T.min()), T_max_C=float(T.max())))
    return rows


def build(site, air_mode, kw, key):
    pl = earth_planet(site, air_mode=air_mode, **kw)
    if key == 'memo_slab':                       # D9: slab as a solid stack, normal-incidence optics
        return build_earth_multilayer(D.memo_slab_stack(), pl, angle_dependent=False)
    if key == 'open':
        from open_surface import build_open_pond
        return build_open_pond(pl)
    return build_earth_multilayer(D.stack(key), pl)


def run(args):
    site, mode, key = args
    air_mode, kw = parse_mode(mode)
    n_days = float(os.environ.get('ML_DAYS', 3*EARTH_YEAR_DAYS + 1))
    m = build(site, air_mode, kw, key)
    t0 = time.time()
    m.run(n_sols=n_days, dt=DT, store_interval=STORE_S)
    wall = time.time() - t0
    i_top = m.iwater_nodes[0]
    T_top = m.T_store[:, i_top] - 273.15
    tag = f"earth_{site}_{mode.replace(':', '_').replace('=', '')}_{key}"
    years = pd.DataFrame(yearly_stats(m.time_store, T_top))
    years.insert(0, 'key', key); years.insert(0, 'mode', mode); years.insert(0, 'site', site)
    years['topup_mm_per_yr'] = 1e3*getattr(m, 'topup_kg', 0.0)/1000.0/(n_days/EARTH_YEAR_DAYS)
    years.to_csv(OUT / f'{tag}_by_year.csv', index=False)
    aud = audit_report(m, m.E_sens_start, m.L_start, m.T_final)
    pd.DataFrame([dict(tag=tag, wall_s=wall, ra_gt_1e8=ra_out_of_range[0], **aud)]).to_csv(
        OUT / f'{tag}_audit.csv', index=False)
    extra = {}
    if hasattr(m, 'env_indices') and key != 'open':
        extra['T_sheets'] = (m.T_store[:, m.env_indices] - 273.15).astype(np.float32)
    np.savez_compressed(OUT / f'{tag}.npz', day=m.time_store, T_top=T_top,
                        T_ground=(m.T_store[:, i_top:] - 273.15).astype(np.float32),
                        depth=m.depth_centre[i_top:] - m.depth_centre[i_top] + 0.5*m.dx[i_top],
                        ice_top=m.ice_frac_store[:, i_top], **extra)
    y3 = years.iloc[-1]
    msg = (f"{tag}: {n_days:g} d in {wall:.0f} s; year {int(y3.year)} H {y3.H:.3f}, "
           f"mean {y3.T_mean_C:.1f} C, min {y3.T_min_C:.1f}, max {y3.T_max_C:.1f}, "
           f">100C {y3.frac_above_100C:.3f}; audit resid {aud['residual_frac_of_throughput']:.1e}")
    print(msg, flush=True)
    return msg


if __name__ == '__main__':
    site, mode, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
    with ProcessPoolExecutor(max_workers=len(keys)) as ex:
        list(ex.map(run, [(site, mode, k) for k in keys]))
