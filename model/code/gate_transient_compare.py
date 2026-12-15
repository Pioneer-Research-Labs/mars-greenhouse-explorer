"""
MSC-016 Phase 0 step 3/5: compare a rerun of p20_8_088 (Mars 40 N, 3 Mars years) with
MSC-010/outputs/hourly_p20_8_088.npz. Pass: top-node trace within 0.01 K, year-3 H 0.468.

Usage: python run_hourly.py p20_8_088 && python gate_transient_compare.py
"""
from pathlib import Path
import sys

import numpy as np

from greenhouse_model import SOL_PER_MARS_YEAR as Y

ROOT = Path(__file__).resolve().parent.parent
TOL_K = 0.01


def year_H(sol, T, yr):
    s = (sol >= (yr - 1)*Y) & (sol < yr*Y)
    return float(np.mean((T[s] >= 4) & (T[s] <= 40)))


def main():
    new = np.load(ROOT / 'outputs' / 'hourly_p20_8_088.npz')
    ref = np.load(ROOT / 'MSC-010' / 'outputs' / 'hourly_p20_8_088.npz')
    if new['sol'].shape != ref['sol'].shape or np.abs(new['sol'] - ref['sol']).max() > 0:
        sys.exit('FAIL: time grids differ')
    dT = float(np.abs(new['T_top'] - ref['T_top']).max())
    H3 = year_H(new['sol'], new['T_top'], 3)
    ok = dT < TOL_K and abs(H3 - 0.468) < 0.005
    print(f'max |dT_top| = {dT:.2e} K (tol {TOL_K}), year-3 H = {H3:.4f} (ref 0.468): '
          f'{"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
