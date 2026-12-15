"""
Webapp Phase 0 step 5: how far the habitable ridge moves. Ten points of MSC-010's
base_heatmap_lat40.csv (20 mm slab, eps_out 0.9, Mars 40 N, dt 120 s) rerun as:

  implicit      time-step fix only (ml_implicit.py), pond albedo 0.4
  reflect_0.4   plus the pond-reflection fix (ml_reflect.py), albedo 0.4
  reflect_0.07  same, albedo 0.07 (open water; MSC-016 Phase 2)
  reflect_0.2   same, albedo 0.2 (muddy pond guess, ASSUMED)
  reflect_switch  same, albedo 0.13 liquid / 0.20 frozen (DECISIONS.md W6)
  brine_switch    reflect_switch plus DMM 80X brine freezing (ml_brine.py, W8)

Env ML_VARIANTS (comma list) runs a subset and appends to the CSV.

Usage: python step5_ridge.py   (env ML_SOLS to shorten for tests)
Output: outputs/step5_ridge.csv
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import pandas as pd

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR
from multilayer import build_multilayer_model
from ml_implicit import ImplicitMultilayerModel
from ml_reflect import ReflectImplicitModel
from ml_brine import BrineModel
import ml_timecourse as TC
import webapp_designs as W

ROOT = Path(__file__).resolve().parent.parent
POINTS = [(0.3, 0.15), (0.3, 0.25), (0.4, 0.15), (0.5, 0.30), (0.5, 0.60),
          (0.6, 0.25), (0.7, 0.50), (0.7, 1.00), (0.8, 0.85), (0.9, 1.50)]   # (tau, G)
VARIANTS = {'implicit': (ImplicitMultilayerModel, 0.4),
            'reflect_0.4': (ReflectImplicitModel, 0.4),
            'reflect_0.07': (ReflectImplicitModel, 0.07),
            'reflect_0.2': (ReflectImplicitModel, 0.2),   # muddy pond, ASSUMED (Devon, 2026-12-09)
            'reflect_switch': (ReflectImplicitModel, 0.13),
            'brine_switch': (BrineModel, 0.13)}   # liquid 0.13 / frozen 0.20 (DECISIONS.md W6)
SWITCH = dict(albedo_liq=0.13, albedo_ice=0.20)
MAX_WORKERS = min(int(os.environ.get('ML_WORKERS', 86)), int(0.9*os.cpu_count()))


def one(args):
    (tau, G), var = args
    cls, albedo = VARIANTS[var]
    n_sols = int(os.environ.get('ML_SOLS', int(round(3*SOL_PER_MARS_YEAR)) + 2))
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=40.0, ALBEDO_SURFACE=albedo),
                               W.slab_stack(tau, G, 0.9), angle_dependent=False, cls=cls,
                               **(SWITCH if var.endswith('_switch') else {}))
    m.run(n_sols=n_sols, dt=120.0, store_interval=1200.0)
    i = m.iwater_nodes[0]
    y = TC.yearly_stats(m.time_store, m.T_store[:, i] - 273.15)[-1]
    y3 = m.time_store >= 2*SOL_PER_MARS_YEAR
    return dict(tau=tau, G=G, variant=var, liq_mean=float(1.0 - m.ice_frac_store[y3, i].mean()), **y)


if __name__ == '__main__':
    want = os.environ.get('ML_VARIANTS')
    jobs = [(p, v) for p in POINTS for v in (want.split(',') if want else VARIANTS)]
    with ProcessPoolExecutor(max_workers=min(len(jobs), MAX_WORKERS)) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs)))
    old = pd.read_csv(ROOT.parent / 'reference' / 'data' / 'base_heatmap_lat40.csv')
    df = df.merge(old[['tau', 'G', 'H']].rename(columns={'H': 'H_old_map'}), on=['tau', 'G'])
    f = ROOT / 'outputs' / 'step5_ridge.csv'
    if want and f.exists():
        prev = pd.read_csv(f)
        df = pd.concat([prev[~prev.variant.isin(df.variant.unique())], df], ignore_index=True)
    df.to_csv(ROOT / 'outputs' / 'step5_ridge.csv', index=False)
    print(df.pivot_table(index=['tau', 'G', 'H_old_map'], columns='variant', values='H').round(3))
    print(df.pivot_table(index=['tau', 'G'], columns='variant', values='T_mean_C').round(1))
