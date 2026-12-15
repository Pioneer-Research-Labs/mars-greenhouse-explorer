"""
MSC-016 Q0, Mars-climate cells of the gas grid: run MSC-010 designs at Mars 40 N
for 3 Mars years with a chosen gap gas (designs.PLANETS).

Usage: python run_gas_grid.py PLANET KEY [KEY ...]   (env ML_SOLS to shorten)
Output: outputs/gasgrid_<planet>_<key>.npz, outputs/gasgrid_<planet>_<key>_by_year.csv
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import DEFAULT_CONFIG
from multilayer import build_multilayer_model, ra_out_of_range
import ml_transient
import ml_timecourse as TC
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
STORE_S = float(os.environ.get('ML_STORE', 1200))


def run(args):
    pname, key = args
    pl = D.PLANETS[pname]
    n_sols = int(os.environ.get('ML_SOLS', int(round(3*pl.year_days)) + 2))
    desc, spec = D.spec(key)
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=TC.LAT), D.stack(key),
                               angle_dependent=True, condense_inner=spec.get('condense', False),
                               planet=pl)
    t0 = time.time()
    m.run(n_sols=n_sols, dt=ml_transient.DT, store_interval=STORE_S)
    i_top = m.iwater_nodes[0]
    T_top = m.T_store[:, i_top] - 273.15
    years = pd.DataFrame(TC.yearly_stats(m.time_store, T_top))
    years.insert(0, 'key', key)
    years.insert(0, 'planet', pname)
    tag = f'gasgrid_{pname}_{key}'
    years.to_csv(OUT / f'{tag}_by_year.csv', index=False)
    np.savez_compressed(OUT / f'{tag}.npz', sol=m.time_store, T_top=T_top,
                        T_sheets=m.T_store[:, m.env_indices] - 273.15, desc=desc)
    msg = (f'{tag}: {n_sols} sols in {time.time() - t0:.0f} s, '
           f'Ra>1e8 count {ra_out_of_range[0]}, year-3 H {years.H.iloc[-1]:.3f}')
    print(msg, flush=True)
    return msg


if __name__ == '__main__':
    pname, keys = sys.argv[1], sys.argv[2:]
    with ProcessPoolExecutor(max_workers=len(keys)) as ex:
        for _ in ex.map(run, [(pname, k) for k in keys]):
            pass
