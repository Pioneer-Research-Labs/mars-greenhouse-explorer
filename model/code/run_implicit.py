"""
Webapp Phase 0: 3-Mars-year runs at Mars 40 N with the implicit step (ml_implicit.py).

Usage: python run_implicit.py DT KEY [KEY ...]   (KEY: see webapp_designs.py;
       env ML_SOLS to shorten for tests)
Env ML_REFLECT=1 adds the pond-reflection fix (ml_reflect.py), output to reflect_dt<DT>/.
Output: outputs/implicit_dt<DT>/hourly_<key>.npz (same fields as run_hourly.py),
        outputs/implicit_dt<DT>/<key>_by_year.csv
"""
import os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR
from multilayer import build_multilayer_model
from ml_implicit import ImplicitMultilayerModel
from ml_reflect import ReflectImplicitModel
import ml_timecourse as TC
import webapp_designs as W

STORE_S = float(os.environ.get('ML_STORE', 1200))
REFLECT = os.environ.get('ML_REFLECT', '0') == '1'   # Phase 0 step 4


def run(key, dt, out):
    n_sols = int(os.environ.get('ML_SOLS', int(round(3*SOL_PER_MARS_YEAR)) + 2))
    st, ang = W.get(key)
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=TC.LAT), st, angle_dependent=ang,
                               cls=ReflectImplicitModel if REFLECT else ImplicitMultilayerModel)
    t0 = time.time()
    m.run(n_sols=n_sols, dt=dt, store_interval=STORE_S)
    i_top = m.iwater_nodes[0]
    T_top = m.T_store[:, i_top] - 273.15
    np.savez_compressed(out / f'hourly_{key.replace(":", "_")}.npz', sol=m.time_store, T_top=T_top,
                        ice_top=m.ice_frac_store[:, i_top], dt=dt)
    y = pd.DataFrame(TC.yearly_stats(m.time_store, T_top))
    y.to_csv(out / f'{key.replace(":", "_")}_by_year.csv', index=False)
    print(y.round(4).to_string(index=False))
    print(f'{key}: {n_sols} sols at dt {dt:g} s in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    dt = float(sys.argv[1])
    out = Path(__file__).resolve().parent.parent / 'outputs' / \
        (f'reflect_dt{dt:g}' if REFLECT else f'implicit_dt{dt:g}')
    out.mkdir(exist_ok=True)
    for key in sys.argv[2:]:
        run(key, dt, out)
