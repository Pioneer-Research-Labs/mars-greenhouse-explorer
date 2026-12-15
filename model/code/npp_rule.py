"""
Webapp NPP rule (notes/DECISIONS.md W7, approved by Devon 2026-12-09).

Year average rate, g C m-2 per Earth year:
    (1/sols) * sum over sols of f_liq * c(T_mean) * h_sol * L(x)
and zero for KILL_SOLS sols after any sample at or above T_LETHAL.

  c(T)   broken stick fitted to Luyssaert et al. 2007 Fig. 4 (npp_fit.py, all sites)
  h      heat factor, per 20-minute sample, averaged over the sol
  L(x)   light factor, x = sol-mean sunlight at the pond / EARTH_REF_W
         (Laub et al. 2022 supplement, forages)
  f_liq  sol-mean liquid fraction of the top pond node

A sol adds c * SOL_S / EARTH_YEAR_S g C m-2; the year average rate is unchanged by
that factor, the Mars-year total is rate * MARS_YEAR_IN_EARTH_YEARS.
"""
import numpy as np

N_SAT, SLOPE, T_B = 769.0, 40.0, 11.1         # g C m-2 yr-1; per C; C
T_FULL, T_ZERO, T_LETHAL = 35.0, 45.0, 50.0   # C
KILL_SOLS = 30
EARTH_REF_W = 170.4                           # W m-2, Philadelphia PVGIS typical year
SOL_S, EARTH_YEAR_S = 88775.0, 365.25*86400.0
MARS_YEAR_IN_EARTH_YEARS = 668.6*SOL_S/EARTH_YEAR_S
# Laub et al. 2022, forages: relative yield at shade 0, 5, ..., 90 % (0 % set to 1)
_SHADE = np.arange(0, 91, 5)/100.0
_YIELD = np.array([100.0, 102.1, 103.3, 103.7, 103.3, 101.9, 99.7, 96.8, 93.2, 88.9, 84.1,
                   78.9, 73.4, 67.7, 62.0, 56.2, 50.6, 45.1, 39.9])/100.0


def curve(T):
    """c(T), g C m-2 per Earth year at a steady temperature T (C)."""
    return np.maximum(0.0, N_SAT - SLOPE*np.maximum(0.0, T_B - np.asarray(T, float)))


def heat(T):
    """Heat factor for instantaneous temperature T (C)."""
    return np.clip((T_ZERO - np.asarray(T, float))/(T_ZERO - T_FULL), 0.0, 1.0)


def light(x):
    """Light factor for x = sunlight at the pond / EARTH_REF_W. Capped at 1; L(0) = 0."""
    x = np.asarray(x, float)
    shade = 1.0 - np.clip(x, 0.0, 1.0)
    L = np.minimum(1.0, np.interp(shade, _SHADE, _YIELD))
    beyond = shade > _SHADE[-1]                    # past 90 % shade: straight line to 0
    L[beyond] = _YIELD[-1]*(1.0 - shade[beyond])/(1.0 - _SHADE[-1])
    return L


def per_sol(sol_idx, T, f_liq_sol, sun_sol):
    """
    Per-sol NPP rate (g C m-2 per Earth year) from a sampled trace.
    sol_idx: integer sol of each sample; T: sample temperatures (C);
    f_liq_sol, sun_sol: per-sol liquid fraction and mean sunlight at the pond (W m-2),
    indexed by sol 0..n-1.
    """
    sol_idx = np.asarray(sol_idx, int)
    T = np.asarray(T, float)
    n = len(f_liq_sol)
    cnt = np.bincount(sol_idx, minlength=n)[:n]
    T_mean = np.bincount(sol_idx, T, minlength=n)[:n]/np.maximum(cnt, 1)
    h_sol = np.bincount(sol_idx, heat(T), minlength=n)[:n]/np.maximum(cnt, 1)
    rate = np.asarray(f_liq_sol)*curve(T_mean)*h_sol*light(np.asarray(sun_sol)/EARTH_REF_W)
    lethal = np.zeros(n, bool)
    lethal[np.unique(sol_idx[T >= T_LETHAL])] = True
    dead_until = -1
    for s in range(n):
        if lethal[s]:
            dead_until = s + KILL_SOLS
        if s <= dead_until:
            rate[s] = 0.0
    return rate


def year_rate(rate_sol, sols):
    """Average rate over the given sol indices (g C m-2 per Earth year)."""
    return float(np.mean(np.asarray(rate_sol)[sols]))
