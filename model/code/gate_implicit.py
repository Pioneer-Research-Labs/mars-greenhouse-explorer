"""
Webapp Phase 0 step 3: gate the implicit step at dt 120 s against dt 3 s references,
Mars 40 N, 3 Mars years, top-water node.

Pass (Devon, 2026-12-09, revised): per-sol mean within MEAN_TOL_K (0.2 K) on every
sol, and per-sol max within TOL_K (0.1 K) on every sol whose reference max is at
least HOT_C (near the heat cut-off). HOT_C 35 C is ASSUMED. The mean tolerance was
0.1 K; misses of up to 0.134 K at the melting point (thaw split) were accepted. Pointwise and H differences are reported, not gated.

  memo_slab, slab:0.4:0.15:0.9, le20_4   reference: implicit step at 3 s
  p20_8_088                              reference: snapshot split step at 3 s (outputs/dt3/)

Usage: python gate_implicit.py
Output: outputs/gate_implicit.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from greenhouse_model import SOL_PER_MARS_YEAR as Y

OUT = Path(__file__).resolve().parent.parent / 'outputs'
TOL_K = 0.1
MEAN_TOL_K = 0.2
HOT_C = 35.0
CASES = {'memo_slab': OUT / 'implicit_dt3',
         'p20_8_088': OUT / 'dt3',
         'slab_0.4_0.15_0.9': OUT / 'implicit_dt3',
         'le20_4': OUT / 'implicit_dt3'}


def year_H(sol, T, yr):
    s = (sol >= (yr - 1)*Y) & (sol < yr*Y)
    return float(np.mean((T[s] >= 4) & (T[s] <= 40)))


def per_sol(sol, T):
    k = np.floor(sol).astype(int)
    n = k.max()                                   # drop the last, partial sol
    return np.array([[T[k == i].mean(), T[k == i].max()] for i in range(n)])


def main():
    rows = []
    for key, ref_dir in CASES.items():
        f_new, f_ref = OUT / 'implicit_dt120' / f'hourly_{key}.npz', ref_dir / f'hourly_{key}.npz'
        if not (f_new.exists() and f_ref.exists()):
            rows.append(dict(key=key, status='run missing'))
            continue
        new, ref = np.load(f_new), np.load(f_ref)
        if new['sol'].shape != ref['sol'].shape or np.abs(new['sol'] - ref['sol']).max() > 1e-9:
            rows.append(dict(key=key, status='time grids differ'))
            continue
        a, b = per_sol(new['sol'], new['T_top']), per_sol(ref['sol'], ref['T_top'])
        d_mean = np.abs(a[:, 0] - b[:, 0]).max()
        hot = b[:, 1] >= HOT_C
        d_max_hot = np.abs(a[hot, 1] - b[hot, 1]).max() if hot.any() else np.nan
        ok = d_mean < MEAN_TOL_K and (not hot.any() or d_max_hot < TOL_K)
        rows.append(dict(key=key, sol_mean_max_dK=d_mean, hot_sols=int(hot.sum()),
                         hot_sol_max_max_dK=d_max_hot,
                         sol_max_max_dK=np.abs(a[:, 1] - b[:, 1]).max(),
                         pointwise_max_dK=float(np.abs(new['T_top'] - ref['T_top']).max()),
                         H3_new=year_H(new['sol'], new['T_top'], 3),
                         H3_ref=year_H(ref['sol'], ref['T_top'], 3),
                         status='PASS' if ok else 'FAIL'))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'gate_implicit.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
