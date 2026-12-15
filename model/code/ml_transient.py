"""
Full 3-Mars-year transient runs of selected multilayer envelopes at 30 N,
with the envelope resolved sheet-by-sheet (MultilayerGreenhouseModel).

Also runs the equivalent slab (tau_normal, G_eq) in the unchanged base model
for two stacks, to test whether placing a stack on the memo's tau-G map by
(tau, G_eq) predicts its habitability.

Usage:  python ml_transient.py      (~25 min on 16 cores)
Output: outputs/transient_results.csv, outputs/transient_yr3.npz
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import math

import numpy as np
import pandas as pd

from greenhouse_model import (DEFAULT_CONFIG, build_model_from_config,
                              SOL_PER_MARS_YEAR, melt_point_from_aw)
from multilayer import make_stack, build_multilayer_model, steady_state, OpticsTable

OUT = Path(__file__).resolve().parent.parent / 'outputs'   # MSC-016: project outputs/, never MSC-010/
N_SOLS = int(os.environ.get("ML_SOLS", 2100))
DT = 120
MAX_WORKERS = int(os.environ.get("ML_WORKERS", 15))

PC10  = dict(material='polycarbonate', sheet_thickness=0.001, gap=0.010)
PCMW  = dict(material='polycarbonate', sheet_thickness=0.0005, gap=0.008, rib_frac=0.035)
PCAR  = dict(PC10, ar=True)
PCARL = dict(material='polycarbonate', sheet_thickness=0.001, gap=0.030, ar=True,
             lowe_in_gaps=True)

# (label, stack kwargs, N, eps_out, angle_dependent)
DESIGNS = [
    ('PC 10mm gaps', PC10, 4, 0.9, True),
    ('PC 10mm gaps', PC10, 6, 0.9, True),
    ('PC 10mm gaps', PC10, 8, 0.9, True),
    ('PC 10mm gaps', PC10, 10, 0.9, True),
    ('PC 10mm gaps', PC10, 12, 0.9, True),
    ('PC 10mm gaps (normal-incidence optics)', PC10, 8, 0.9, False),
    ('PC extruded multiwall', PCMW, 8, 0.9, True),
    ('PC extruded multiwall', PCMW, 10, 0.9, True),
    ('PC + AR', PCAR, 4, 0.9, True),
    ('PC + AR', PCAR, 6, 0.9, True),
    ('PC + AR', PCAR, 8, 0.9, True),
    ('PC + AR + low-e', PCARL, 2, 0.9, True),
    ('PC + AR + low-e', PCARL, 3, 0.9, True),
    ('PC 10mm gaps', PC10, 4, 0.2, True),
    ('PC 10mm gaps', PC10, 6, 0.2, True),
    ('PC + AR', PCAR, 4, 0.2, True),
]
# Equivalent-slab checks: run the base model at (tau_normal, G_eq) of these.
SLAB_CHECKS = [('PC 10mm gaps', PC10, 6, 0.9), ('PC 10mm gaps', PC10, 8, 0.9)]


def _summarise(model, kind):
    t = model.time_store
    yr3 = (t >= 2*SOL_PER_MARS_YEAR) & (t < 3*SOL_PER_MARS_YEAR)
    if not yr3.any():                       # short test runs: use the whole record
        yr3[:] = True
    Tw = model.T_store[yr3, model.iwater_nodes[0]]
    t_melt = melt_point_from_aw(model.water_activity)
    out = dict(H=float(np.mean((Tw >= 277.15) & (Tw <= 313.15))),
               frac_below_melt=float(np.mean(Tw < t_melt)),
               frac_above_40C=float(np.mean(Tw > 313.15)),
               T_mean_C=float(Tw.mean() - 273.15),
               T_min_C=float(Tw.min() - 273.15), T_max_C=float(Tw.max() - 273.15),
               p_inside_max_Pa=float(np.nanmax(model.p_inside_store[yr3])))
    return out, Tw.astype(np.float32)


def _opts(rest):
    """Optional trailing dict: 'cfg' = config overrides (e.g. LATITUDE),
    'ss' = steady_state() reference conditions used for G_eq."""
    o = rest[0] if rest else {}
    return o.get('cfg', {}), o.get('ss', {})


def run_design(args):
    label, kw, N, eps_out, angle, *rest = args
    cfg_over, ss_kw = _opts(rest)
    st = make_stack(N, eps_outer=eps_out, **kw)
    cfg = dict(DEFAULT_CONFIG, **cfg_over)
    m = build_multilayer_model(cfg, st, angle_dependent=angle)
    m.run(n_sols=N_SOLS, dt=DT, store_interval=3600)
    summ, Tw = _summarise(m, 'multilayer')
    ss = steady_state(st, **ss_kw)
    summ.update(kind='multilayer', label=label, N=N, eps_out=eps_out, angle_dependent=angle,
                tau_normal=OpticsTable(st).T_normal, G_eq=ss.G_eq, lat=cfg['LATITUDE'])
    return summ, Tw


def run_slab(args):
    label, kw, N, eps_out, *rest = args
    cfg_over, ss_kw = _opts(rest)
    st = make_stack(N, eps_outer=eps_out, **kw)
    tau, G = OpticsTable(st).T_normal, steady_state(st, **ss_kw).G_eq
    L = 0.020
    cfg = dict(DEFAULT_CONFIG, **cfg_over)
    cfg.update(THICKNESS_ENVELOPE=L, ENVELOPE_COND=G*L, ALPHA_ENVELOPE=-math.log(tau)/L,
               EPS_ENVELOPE_OUTER=eps_out)
    m = build_model_from_config(cfg)
    m.run(n_sols=N_SOLS, dt=DT, store_interval=3600)
    summ, Tw = _summarise(m, 'slab')
    summ.update(kind='equivalent slab', label=label, N=N, eps_out=eps_out,
                angle_dependent=False, tau_normal=tau, G_eq=G, lat=cfg['LATITUDE'])
    return summ, Tw


def _dispatch(job):
    kind, args = job
    return run_design(args) if kind == 'ml' else run_slab(args)


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [('ml', d) for d in DESIGNS] + [('slab', s) for s in SLAB_CHECKS]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        res = list(ex.map(_dispatch, jobs))
    df = pd.DataFrame([r[0] for r in res])
    cols = ['kind', 'label', 'N', 'eps_out', 'angle_dependent', 'tau_normal', 'G_eq', 'H',
            'frac_below_melt', 'frac_above_40C', 'T_mean_C', 'T_min_C', 'T_max_C',
            'p_inside_max_Pa']
    df = df[cols]
    df.to_csv(OUT / 'transient_results.csv', index=False)
    np.savez_compressed(OUT / 'transient_yr3.npz',
                        **{f'run{i}': r[1] for i, r in enumerate(res)})
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
