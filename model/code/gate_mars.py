"""
MSC-016 Phase 0: Mars regression gate, quick parts (no transient).

1. Gap table at 600 Pa CO2, 260 K, 10 K across the gap (MSC-010/MULTILAYER_PHYSICS.md):
   5.97, 4.62, 3.94, 3.53, 3.40 W/m2K for 5, 10, 20, 50, 100 mm.
2. steady_state for 8 sheets of 200 um cellulose acetate, 20 mm gaps:
   G about 0.44-0.45 W/m2K, tau about 0.60 (MSC-010/MULTILAYER_PHYSICS.md).

Usage: python gate_mars.py
Output: outputs/gate_mars_quick.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from multilayer import gas_gap_conductance, make_stack, steady_state, OpticsTable
import rules_of_thumb as R
import ml_lat40 as L
from ml_physics import h_rad, T_GAP, DT_GAP

OUT = Path(__file__).resolve().parent.parent / 'outputs'
GAP_REF = {5: 5.97, 10: 4.62, 20: 3.94, 50: 3.53, 100: 3.40}


def main():
    rows = []
    lo, hi = T_GAP - DT_GAP/2, T_GAP + DT_GAP/2
    for d_mm, ref in GAP_REF.items():
        h = gas_gap_conductance(lo, hi, d_mm/1e3, 600) + h_rad(T_GAP)
        rows.append(dict(check=f'gap {d_mm} mm, 600 Pa, 260 K', model=round(h, 2), reference=ref,
                         passed=abs(round(h, 2) - ref) < 0.005))
    st = make_stack(8, gap=0.020, eps_outer=0.9, **L.MATERIALS['Cellulose acetate, optical grade'])
    tau = OpticsTable(st).T_normal
    for lat in (30, 40):
        G = steady_state(st, **R.SS_REF[lat]).G_eq
        rows.append(dict(check=f'CA 8 x 200 um, 20 mm: G_eq at SS_REF[{lat}]', model=round(G, 3),
                         reference='0.44-0.45', passed=0.435 <= G <= 0.455))
    rows.append(dict(check='CA 8 x 200 um, 20 mm: tau_normal', model=round(tau, 3), reference='0.60',
                     passed=abs(tau - 0.60) < 0.005))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'gate_mars_quick.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
