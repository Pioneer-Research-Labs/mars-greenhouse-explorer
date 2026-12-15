"""
MSC-016 D9 check: memo_slab as a solid stack in the sheet-resolved model, Mars 40 N,
3 Mars years; compare with the base-model run (outputs/gate_memo_slab_by_year.csv).

Usage: python gate_memo_slab_ml.py
Output: outputs/gate_memo_slab_ml_by_year.csv
"""
from pathlib import Path
import time

import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR
from multilayer import build_multilayer_model
import ml_timecourse as TC
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'

if __name__ == '__main__':
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=TC.LAT), D.memo_slab_stack(),
                               angle_dependent=False)
    t0 = time.time()
    m.run(n_sols=int(round(3*SOL_PER_MARS_YEAR)) + 2, dt=120, store_interval=1200)
    y = pd.DataFrame(TC.yearly_stats(m.time_store, m.T_store[:, m.iwater_nodes[0]] - 273.15))
    y.to_csv(OUT / 'gate_memo_slab_ml_by_year.csv', index=False)
    print(y.round(4).to_string(index=False))
    print(pd.read_csv(OUT / 'gate_memo_slab_by_year.csv').round(4).to_string(index=False))
    print(f'wall {time.time() - t0:.0f} s')
