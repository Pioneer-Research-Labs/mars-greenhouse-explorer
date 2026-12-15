"""
Webapp Phase 0 step 4: keep the sunlight the pond reflects.

In the snapshot, the pond column absorbs 1 - albedo of the light reaching it and
the rest is dropped: the stack optics treat the ground as black
(multilayer._adding, Rb[n] = 0) and nothing goes back up through the cover.

Here the reflected light leaves the pond as diffuse light and meets the underside
of the cover. Part is absorbed by the sheets on the way up, part is reflected
back down to the pond, the rest escapes. Summing the bounces:

    G = I / (1 - rho_g R_b)          light reaching the pond, all passes
    S = S_down + A_b rho_g G         sunlight absorbed per sheet

I and S_down are the snapshot's single-pass values. rho_g is the pond column's
own reflectance from its absorption arrays. R_b and A_b are the cover's diffuse
reflectance and per-sheet absorptance for light from below (hemispherical
average, as OpticsTable does from above).

A slab (designs.FixedOptics) has total transmission tau and absorbs a fraction
sw_abs of the light it removes. The rest of the removed light counts as
reflected, so R_b = 1 - tau - sum(A_b). Same reasoning as for sheets, where the
loss beyond Fresnel is scattering (Wallner 1999; TASK.md round 3).

tau on the webapp map stays the cover's single-pass transmission (TASK.md OPEN 8).
"""
import math

import numpy as np

from multilayer import _stack_elements, _adding
from ml_implicit import ImplicitMultilayerModel


def diffuse_from_below(stack, n_theta=180):
    """(R_b, A_b): diffuse reflectance and per-sheet absorptance for light from below."""
    if stack.optics is not None and getattr(stack.optics, 'T', None) is None:
        o = stack.optics                            # FixedOptics: Beer-Lambert slab
        A_b = np.asarray(o.A_normal, float)[::-1].copy()
        return float(1.0 - o.T_normal - A_b.sum()), A_b
    theta = np.linspace(0.0, 89.5, n_theta)
    w = np.sin(np.radians(2*theta))
    w = w/w.sum()
    R, A = np.zeros(n_theta), np.zeros((n_theta, stack.N))
    for k, th in enumerate(theta):
        c = math.cos(math.radians(th))
        for pol in ('s', 'p'):
            els = _stack_elements(stack, c, pol)[::-1]
            t, a = _adding(els, stack.N)
            R[k] += 0.5*(1.0 - t - a.sum())
            A[k] += 0.5*a
    return float(w @ R), w @ A


class ReflectImplicitModel(ImplicitMultilayerModel):
    """
    Implicit step plus the pond's reflected sunlight.

    albedo_liq, albedo_ice: optional pond albedo by state (notes/DECISIONS.md W6).
    When given, the top pond node's albedo is set each step from its ice fraction f:
    f albedo_ice + (1 - f) albedo_liq. The top node is opaque (tau 0), so its albedo
    is the whole column's reflectance. Otherwise ALBEDO_SURFACE applies throughout.
    """

    def __init__(self, *args, albedo_liq=None, albedo_ice=None, **kw):
        super().__init__(*args, **kw)
        ig = self.isurface_solid
        tau, sw = self.tau[ig:], self.sw_abs_frac[ig:]
        reach = np.cumprod(np.r_[1.0, tau[:-1]])
        self.rho_g = float(np.sum((1.0 - tau)*(1.0 - sw)*reach))
        self.R_b, self.A_b = diffuse_from_below(self.stack)
        self.gain = 1.0/(1.0 - self.rho_g*self.R_b)
        self.albedo_liq, self.albedo_ice = albedo_liq, albedo_ice
        if (albedo_liq is None) != (albedo_ice is None):
            raise ValueError('give both albedo_liq and albedo_ice, or neither')
        if albedo_liq is not None and self.tau[ig] != 0.0:
            raise ValueError('albedo switch needs an opaque top pond node')

    def _set_pond_albedo(self):
        i = self.isurface_solid
        tot = self.frac_ice[i] + self.frac_liq[i]
        f = self.frac_ice[i]/tot if tot > 0.0 else 1.0
        a = f*self.albedo_ice + (1.0 - f)*self.albedo_liq
        self.rho_g = a
        self.gain = 1.0/(1.0 - a*self.R_b)
        self.sw_abs_frac[i] = 1.0 - a
        self.solar.sw_abs_frac[i] = 1.0 - a
        self.solar.absorb[i] = 1.0 - a              # (1 - tau) sw_abs with tau 0

    def _solar_split(self, sol_frac, sol_number):
        if self.albedo_liq is not None:
            self._set_pond_albedo()
        I, S = super()._solar_split(sol_frac, sol_number)
        if I <= 0.0:
            return I, S
        G = I*self.gain
        return G, S + self.A_b*self.rho_g*G
