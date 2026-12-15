"""
Re-run selected 40 N designs (sheet-resolved) for 3 Mars years with 20-min
recording, and save the top water node (and 5 cm node) temperatures so year 3
can be resampled onto a local-time grid.

Usage: python run_hourly.py KEY [KEY ...]   (env ML_SOLS to shorten for tests)
Output: outputs/hourly_<key>.npz
"""
import os, sys, time
from pathlib import Path
import numpy as np

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR
from multilayer import build_multilayer_model
import ml_transient
import ml_timecourse as TC

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
# extra designs aimed at a ~10 C year-3 mean (not in ml_timecourse.py)
DESIGNS_10C_NEW = [
    ('p20_8_090', '8 plain sheets, T1 0.90, 20 mm gaps', TC._g(8, 0.90, 20)),
    ('c_p5_14_092', 'Condensing: 14 plain sheets, T1 0.92, 5 mm gaps', TC._c(TC._g(14, 0.92, 5))),
    ('c_hyb10_075', 'Condensing: hazy outer T1 0.75 + 9 clear T1 0.92, 20 mm gaps',
     TC._c(TC._g(10, 0.92, 20, outer_T1=0.75))),
    ('c_le20_3_088', 'Condensing: 3 low-e sheets, T1 0.88 bare, 20 mm gaps', TC._c(TC._g(3, 0.88, 20, 0.15))),
]
SPECS = {k: (d, s) for k, d, s in TC.DESIGNS + TC.DESIGNS_COLD + TC.DESIGNS_CONDENSE + DESIGNS_10C_NEW}
STORE_S = float(os.environ.get('ML_STORE', 1200))


def run(key):
    desc, spec = SPECS[key]
    n_sols = int(os.environ.get('ML_SOLS', int(round(3*SOL_PER_MARS_YEAR)) + 2))
    st = TC.build_stack(spec)
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=TC.LAT), st, angle_dependent=True,
                               condense_inner=spec.get('condense', False))
    t0 = time.time()
    m.run(n_sols=n_sols, dt=ml_transient.DT, store_interval=STORE_S)
    i_top, i_deep = m.iwater_nodes[0], m.iwater_nodes[TC.DEPTH_NODE]
    np.savez_compressed(OUT / f'hourly_{key}.npz', sol=m.time_store,
                        T_top=m.T_store[:, i_top] - 273.15,
                        T_5cm=m.T_store[:, i_deep] - 273.15,
                        ice_top=m.ice_frac_store[:, i_top],
                        dx_top=m.dx[i_top], desc=desc)
    print(f'{key}: {n_sols} sols in {time.time() - t0:.0f} s, Nx={m.Nx}, dx_top={m.dx[i_top]:.4f} m',
          flush=True)


if __name__ == '__main__':
    for k in sys.argv[1:]:
        run(k)
