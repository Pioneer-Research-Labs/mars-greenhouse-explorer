"""
MSC-016 design list (TASK.md, Designs) and planet variants.

Stacks are built with ml_timecourse.build_stack from the MSC-010 specs.
Mars H values are year-3 H at 40 N from MSC-010.
"""
from greenhouse_model import MARS
from multilayer import G_EARTH
import ml_timecourse as TC

_SPECS = {k: (d, s) for k, d, s in TC.DESIGNS + TC.DESIGNS_COLD}

STACK_KEYS = ['example', 'p20_8_088', 'p20_8_092', 'p5_12_092', 'le20_4', 'ca12']
MARS_H = {'example': 0.0, 'p20_8_088': 0.468, 'p20_8_092': 0.706, 'p5_12_092': 0.571,
          'le20_4': 0.700, 'ca12': 0.770, 'memo_slab': 0.300}   # memo_slab: base model at dt 12 s (D10)


def spec(key):
    return _SPECS[key]


def stack(key):
    return TC.build_stack(_SPECS[key][1])


# Gas grid (TASK.md, Changes agreed 2026-12-04).  Earth gas in a Mars climate is
# dry air at 1 atm with Earth gravity; only the gap gas changes.
PLANETS = {
    'mars': MARS,
    'mars_earthgas': MARS.with_(name='mars_earthgas', gap_gas='air', gap_g=G_EARTH, gap_p=101325.0),
}


# ---- memo_slab as a solid stack (MSC-016 D9) ---------------------------------
class FixedOptics:
    """Normal-incidence Beer-Lambert optics of the Memo 1.2 slab, as in the base model:
    per-node transmission exp(-alpha dx); of the light removed, only sw_abs is absorbed."""

    def __init__(self, n, dx, alpha, sw_abs):
        import numpy as np
        ti = np.exp(-alpha*dx)
        down = ti**np.arange(n)
        self.T_normal = self.T_dif = float(ti**n)
        self.A_normal = self.A_dif = sw_abs*(1.0 - ti)*down
        self.T, self.A = None, None

    def at(self, theta_deg):
        return self.T_normal, self.A_normal


def memo_slab_stack(cfg=None):
    """DEFAULT_CONFIG envelope (10 mm, k 0.02, rho 120, cp 850, alpha 23 /m, 2 % of
    extinction absorbed, outer eps 0.2, inner eps 0.9) as ten 1 mm solid layers."""
    from greenhouse_model import DEFAULT_CONFIG
    from multilayer import Sheet, Gap, Stack
    c = dict(DEFAULT_CONFIG, **(cfg or {}))
    n = int(round(c['THICKNESS_ENVELOPE']/c['ENV_LAYER_THICKNESS']))
    dx, k = c['ENV_LAYER_THICKNESS'], c['ENVELOPE_COND']
    tiny = 1e-6                                     # internal faces do not radiate
    sheets = [Sheet(n=1.0, thickness=dx, a_sol=0.0, k=k, rho=120.0, cp=850.0,
                    eps_top=(c['EPS_ENVELOPE_OUTER'] if i == 0 else tiny),
                    eps_bot=(c['EPS_ENVELOPE_INNER'] if i == n - 1 else tiny), t_ir=0.0)
              for i in range(n)]
    gaps = [Gap(d=dx, p_gas=1e-9, rib_frac=1.0, rib_k=k, rib_rho=120.0, solid=True)
            for _ in range(n - 1)]
    return Stack(sheets, gaps, label='memo_slab',
                 optics=FixedOptics(n, dx, c['ALPHA_ENVELOPE'], c['AEROGEL_SW_ABS']))
