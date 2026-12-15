"""
MSC-016 D10: time-step convergence check.  Mars path (MSC-010 operator splitting) and
Earth path (implicit sub-solve), dt 120 s vs 12 s, mean top-node T on the last day.

Usage: python dt_check.py
Output: outputs/dt_check.csv
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from greenhouse_model import DEFAULT_CONFIG
from multilayer import build_multilayer_model
from earth_setup import earth_planet, build_earth_multilayer
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
CASES = [('mars', k, 30) for k in ('example', 'p20_8_088', 'p5_12_092', 'le20_4', 'ca12', 'memo_slab')] + \
        [('denver', k, 20) for k in ('example', 'p20_8_088', 'ca12', 'memo_slab')]


def stack(key):
    return D.memo_slab_stack() if key == 'memo_slab' else D.stack(key)


def one(args):
    where, key, days, dt = args
    ang = key != 'memo_slab'
    if where == 'mars':
        m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=40.0), stack(key), angle_dependent=ang)
    else:
        m = build_earth_multilayer(stack(key), earth_planet(where), angle_dependent=ang)
    m.run(n_sols=days, dt=dt, store_interval=600.0)
    last = m.time_store >= days - 1
    return dict(where=where, key=key, days=days, dt=dt,
                T_top_last_day_C=float(m.T_store[last, m.iwater_nodes[0]].mean() - 273.15),
                T_sheet0_last_day_C=float(m.T_store[last, m.env_indices[0]].mean() - 273.15))


if __name__ == '__main__':
    jobs = [(w, k, d, dt) for w, k, d in CASES for dt in (120.0, 12.0)]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=['where', 'key'], columns='dt', values='T_top_last_day_C')
    w['error_120s_K'] = w[120.0] - w[12.0]
    df.to_csv(OUT / 'dt_check.csv', index=False)
    print(w.round(2))
