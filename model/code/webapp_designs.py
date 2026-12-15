"""
Webapp designs: stacks by key, for run_implicit.py and the precompute.

  memo_slab                  Memo 1.2 slab (designs.memo_slab_stack)
  slab:<tau>:<G>:<eps_out>   slab set by tau and G, as MSC-010's sweep_base_heatmap:
                             20 mm thick, k = G L, alpha = -ln(tau)/L, as 10 solid
                             2 mm layers (MSC-016 D9 form); aerogel rho, cp and 2 %
                             of extinction absorbed, as DEFAULT_CONFIG
  panel:<T1>:<N>:<lowe>      panel lattice (TASK.md round 2): N sheets of 200 um
                             cellulose acetate, 20 mm gaps, uncoated sheet
                             transmission T1. Loss beyond Fresnel is back-scatter
                             (Wallner 1999); above the Fresnel limit, an
                             anti-reflection coating (Fresnel R scaled down).
                             lowe 1: emissivity 0.1 on the upward face of every
                             sheet, each costing LOWE_OPTICS; else 0.9.
  <designs.py key>           MSC-010 sheet-resolved design, angle-dependent optics
"""
import math

from scipy.optimize import brentq

import designs as D
from multilayer import SHEET_MATERIALS, OpticsTable, Sheet, Gap, Stack
from rules_of_thumb import sheet_loss_for, A_SOL_CLEAR

SLAB_L = 0.020
SLAB_LAYERS = 10


def slab_stack(tau, G, eps_out, L=SLAB_L, n=SLAB_LAYERS):
    return D.memo_slab_stack(dict(THICKNESS_ENVELOPE=L, ENV_LAYER_THICKNESS=L/n,
                                  ENVELOPE_COND=G*L, ALPHA_ENVELOPE=-math.log(tau)/L,
                                  EPS_ENVELOPE_OUTER=eps_out))


PANEL_THICK = 200e-6
PANEL_GAP = 0.020
EPS_LOWE, EPS_PLAIN = 0.1, 0.9
_CA = SHEET_MATERIALS['cellulose_acetate']


def _sheet(a_sol, scatter, ar=1.0, eps_top=EPS_PLAIN, coats=0):
    return Sheet(n=_CA['n'], thickness=PANEL_THICK, a_sol=a_sol, k=_CA['k'], rho=_CA['rho'],
                 cp=_CA['cp'], eps_top=eps_top, eps_bot=EPS_PLAIN, coatings=coats,
                 scatter_back=scatter, ar_factor=ar)


def fresnel_limit():
    """Normal-incidence transmission of one clear uncoated sheet."""
    return OpticsTable(Stack([_sheet(A_SOL_CLEAR, 0.0)], [])).T_normal


def panel_stack(T1, N, lowe):
    if T1 <= fresnel_limit():
        a, s = sheet_loss_for(T1, _CA['n'], PANEL_THICK, 'scatter')
        ar = 1.0
    else:
        a, s = A_SOL_CLEAR, 0.0
        ar = brentq(lambda x: OpticsTable(Stack([_sheet(a, 0.0, x)], [])).T_normal - T1, 1e-4, 1.0)
    eps, coats = (EPS_LOWE, 1) if lowe else (EPS_PLAIN, 0)
    sheets = [_sheet(a, s, ar, eps, coats) for _ in range(N)]
    return Stack(sheets, [Gap(PANEL_GAP) for _ in range(N - 1)],
                 label=f'{N} x {T1:.2f} sheet' + (' low-e' if lowe else ''))


def get(key):
    """(stack, angle_dependent) for a key."""
    if key == 'memo_slab':
        return D.memo_slab_stack(), False
    if key.startswith('slab:'):
        tau, G, eps = map(float, key.split(':')[1:])
        return slab_stack(tau, G, eps), False
    if key.startswith('panel:'):
        T1, N, lowe = key.split(':')[1:]
        return panel_stack(float(T1), int(N), bool(int(lowe))), True
    return D.stack(key), True
