"""
Webapp Phase 0 step 2: short convergence check of the implicit step (ml_implicit.py)
against MSC-010's split step, Mars 40 N.

Cases: memo_slab as a stack, p20_8_088; old and new step at several dt; the base
model slab for comparison. Reports mean top-water T over the last sol and the
energy-audit residual.

Usage: python dt_check_implicit.py   (env ML_SOLS, default 30)
Output: outputs/dt_check_implicit.csv
"""
from concurrent.futures import ProcessPoolExecutor
import os, time
from pathlib import Path

import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, build_model_from_config
from multilayer import build_multilayer_model
from ml_implicit import ImplicitMultilayerModel
from audit import audit_report
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
N_SOLS = int(os.environ.get('ML_SOLS', 30))
MAX_WORKERS = min(int(os.environ.get('ML_WORKERS', 86)), int(0.9*os.cpu_count()))
CFG = dict(DEFAULT_CONFIG, LATITUDE=40.0)


def one(args):
    key, step, dt = args
    if step == 'base':
        m = build_model_from_config(CFG)
    else:
        st, ang = (D.memo_slab_stack(), False) if key == 'memo_slab' else (D.stack(key), True)
        m = build_multilayer_model(CFG, st, angle_dependent=ang,
                                   cls=ImplicitMultilayerModel if step == 'implicit' else None)
    t0 = time.time()
    m.run(n_sols=N_SOLS, dt=dt, store_interval=600.0)
    last = m.time_store >= N_SOLS - 1
    aud = audit_report(m, m.E_sens_start, m.L_start, m.T_final)
    return dict(key=key, step=step, dt=dt, n_sub=m.n_cond_sub, wall_s=round(time.time() - t0, 1),
                T_top_last_sol_C=float(m.T_store[last, m.iwater_nodes[0]].mean() - 273.15),
                audit_resid_frac=aud['residual_frac_of_throughput'])


if __name__ == '__main__':
    jobs = [('memo_slab', 'base', dt) for dt in (120.0, 3.0)] + \
           [(k, s, dt) for k in ('memo_slab', 'p20_8_088') for s, dts in
            (('split', (120.0, 3.0)), ('implicit', (120.0, 30.0, 12.0, 3.0))) for dt in dts]
    with ProcessPoolExecutor(max_workers=min(len(jobs), MAX_WORKERS)) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs)))
    df.to_csv(OUT / 'dt_check_implicit.csv', index=False)
    print(df.to_string(index=False))
