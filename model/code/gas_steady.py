"""
MSC-016 Q0: night-time steady state of each MSC-010 stack at the Mars 40 N
reference (rules_of_thumb.SS_REF[40], ground 4 C) with Mars gap gas (CO2, 600 Pa,
3.721 m/s2) and Earth gap gas (air, 101325 Pa, 9.81 m/s2).  Only the gap gas changes.

Usage: python gas_steady.py
Output: outputs/gas_steady.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from multilayer import steady_state, gas_gap_conductance, gap_rayleigh, G_MARS, G_EARTH
import rules_of_thumb as R
import designs as D

OUT = Path(__file__).resolve().parent.parent / 'outputs'
GASES = {'mars_gas': dict(gas='co2', g=G_MARS, p_gap=600.0),
         'earth_gas': dict(gas='air', g=G_EARTH, p_gap=101325.0)}


def main():
    rows = []
    for key in D.STACK_KEYS:
        st = D.stack(key)
        for gname, kw in GASES.items():
            r = steady_state(st, **R.SS_REF[40], **kw)
            T = r.T_sheets
            Ra, h_gas, h_cond = [], [], []
            for j, gp in enumerate(st.gaps):
                Ra.append(gap_rayleigh(T[j], T[j+1], gp.d, kw['p_gap'], kw['gas'], kw['g']))
                h_gas.append(gas_gap_conductance(T[j], T[j+1], gp.d, kw['p_gap'], gas=kw['gas'], g=kw['g']))
                h_cond.append(gas_gap_conductance(T[j], T[j+1], gp.d, kw['p_gap'], convect=False,
                                                  gas=kw['gas'], g=kw['g']))
            Ra, h_gas, h_cond = map(np.array, (Ra, h_gas, h_cond))
            rows.append(dict(key=key, gas=gname, G_eq=r.G_eq, q_loss_W_m2=r.q_loss,
                             T_outer_C=T[0] - 273.15, T_inner_C=T[-1] - 273.15,
                             dT_per_gap_K=float(np.mean(np.diff(-T))) if len(T) > 1 else np.nan,
                             Ra_max=Ra.max(), Nu_max=float((h_gas/h_cond).max()),
                             h_gas_mean=h_gas.mean(), h_gas_conduction_only=h_cond.mean(),
                             convective_share_of_gas=float(1 - h_cond.sum()/h_gas.sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'gas_steady.csv', index=False)
    w = df.pivot(index='key', columns='gas', values='G_eq').loc[D.STACK_KEYS]
    w['ratio'] = w.earth_gas / w.mars_gas
    print(df.round(3).to_string(index=False))
    print(w.round(3))


if __name__ == '__main__':
    main()
