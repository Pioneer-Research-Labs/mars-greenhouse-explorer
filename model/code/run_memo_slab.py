"""
MSC-016 Phase 0 step 4: Memo 1.2 slab (DEFAULT_CONFIG envelope: 10 mm, k 0.02 W/m K,
alpha 23 /m, outer eps 0.2) in the base model at Mars 40 N, sealed, 3 Mars years.

Usage: python run_memo_slab.py   (env ML_SOLS to shorten for tests)
Output: outputs/gate_memo_slab.npz, outputs/gate_memo_slab_by_year.csv
"""
import os, time
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR, build_model_from_config
import ml_transient
import ml_timecourse as TC

OUT = Path(__file__).resolve().parent.parent / 'outputs'
STORE_S = float(os.environ.get('ML_STORE', 1200))
DT = float(os.environ.get('ML_DT', ml_transient.DT))   # MSC-016 D10: 12 s for a converged slab run


def main():
    n_sols = int(os.environ.get('ML_SOLS', int(round(3*SOL_PER_MARS_YEAR)) + 2))
    m = build_model_from_config(dict(DEFAULT_CONFIG, LATITUDE=TC.LAT))
    t0 = time.time()
    m.run(n_sols=n_sols, dt=DT, store_interval=STORE_S)
    i_top = m.iwater_nodes[0]
    T_top = m.T_store[:, i_top] - 273.15
    years = pd.DataFrame(TC.yearly_stats(m.time_store, T_top))
    tag = 'gate_memo_slab' + ('' if DT == ml_transient.DT else f'_dt{DT:g}')
    years.to_csv(OUT / f'{tag}_by_year.csv', index=False)
    np.savez_compressed(OUT / f'{tag}.npz', sol=m.time_store, T_top=T_top)
    print(years.to_string(index=False))
    print(f'memo_slab: {n_sols} sols in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
