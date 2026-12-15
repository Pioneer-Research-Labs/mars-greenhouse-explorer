"""
Webapp Phase 0 step 2: one implicit step for slabs and stacks on Mars.

MSC-010's Mars step (multilayer.py MultilayerGreenhouseModel._energy_step) solves
the sheets, gaps and IR network in a sub-solve, then runs conduction with the
outer link (outside air -> sheet 0) and the inner link (last sheet -> inside air
-> pond) on their own. The ground's IR is applied explicitly. That split costs
0.2-0.4 K for MSC-010 stacks and 4.7 K for a slab as a stack at dt 120 s
(MSC-016 D10).

Here every coupling goes into one backward-Euler system over the whole column:
conduction (gap interfaces cut, surface links pinned as before), gap gas and
rib conductance, the IR network linearised about the old temperatures (sheets
and pond surface), solar sources and the optional condensing link. The system is
banded: tridiagonal outside the envelope block, dense inside it.

Physics is unchanged; only the time integration differs. Slabs run as stacks
(designs.memo_slab_stack pattern), so slabs and panels share this step.

Usage: build_multilayer_model(cfg, stack, ..., cls=ImplicitMultilayerModel)
"""
import numpy as np
from scipy.linalg import solve_banded

from greenhouse_model import SIGMA_SB
from multilayer import (MultilayerGreenhouseModel, gas_gap_conductance,
                        rib_conductance, inner_latent_conductance)


class ImplicitMultilayerModel(MultilayerGreenhouseModel):
    """MultilayerGreenhouseModel with a fully coupled implicit Mars step."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if self.earth is not None:
            raise ValueError('ImplicitMultilayerModel is for Mars; Earth already has an '
                             'implicit envelope step')

    def _setup_conduction_substeps(self, Fo_max=1.0, ignore_layers=None, max_substeps=10):
        # Sheets are lumped nodes inside the coupled solve, so they no longer set the
        # sub-step count. Only the pond and ground do.
        super()._setup_conduction_substeps(
            Fo_max=Fo_max, ignore_layers=('outside_air', 'inside_air', 'envelope'),
            max_substeps=max_substeps)

    def _energy_step(self, T, sol_frac, sol_number, T_amb, dt, sail):
        if sail is not None:
            raise NotImplementedError('solar sails not wired into multilayer model')
        a = self.audit
        env, N, ig = self.env_indices, self.stack.N, self.isurface_solid
        i0, nb = env[0], ig - env[0] + 1            # dense block: sheets .. pond surface
        rows = np.r_[np.asarray(env), ig]           # radiating nodes: sheets + ground

        E0 = self._stored_energy(T)
        I_trans, S = self._solar_split(sol_frac, sol_number)
        T = self.solar.step(T, I_trans)             # sheets pass it through (tau 1)
        a['solar'] += self._stored_energy(T) - E0 + dt*float(np.sum(S))

        cond = self.conduction
        h = cond.dt
        C = self.rho*self.cp*self.dx
        # tridiagonal part of the conduction matrix, scaled to W/m2K rows
        main = cond.A.diagonal(0)*C/h
        upper = cond.A.diagonal(1)*C[:-1]/h
        lower = cond.A.diagonal(-1)*C[1:]/h
        for _ in range(self.n_cond_sub):
            x0 = T[rows]
            src = np.concatenate([[self.ir_in], SIGMA_SB*x0**4])
            R0 = self.Qrad @ src                                # (N+1,) net IR absorbed
            J = self.Qrad[:, 1:]*(4.0*SIGMA_SB*x0**3)[None, :]  # dq/dT
            B = np.zeros((nb, nb))                              # block, local indices
            loc = rows - i0
            B[np.ix_(loc, loc)] -= J
            rhs_add = np.zeros(nb)
            rhs_add[loc] += R0 - J @ x0
            rhs_add[:N] += S
            for j, gp in enumerate(self.stack.gaps):
                g = gas_gap_conductance(x0[j], x0[j+1], gp.d, self._gap_p(gp),
                                        gas=self.planet.gap_gas, g=self.planet.gap_g) \
                    + rib_conductance(gp)
                B[j, j] += g; B[j+1, j+1] += g
                B[j, j+1] -= g; B[j+1, j] -= g
            h_lat = (inner_latent_conductance(T[ig], x0[N-1], self.water_activity)
                     if self.condense_inner else 0.0)
            if h_lat:
                B[N-1, N-1] += h_lat; B[nb-1, nb-1] += h_lat
                B[N-1, nb-1] -= h_lat; B[nb-1, N-1] -= h_lat

            bw = nb - 1
            ab = np.zeros((2*bw + 1, self.Nx))
            ab[bw] = main
            ab[bw - 1, 1:] = upper
            ab[bw + 1, :-1] = lower
            r, c = np.nonzero(B)
            ab[bw + r - c, i0 + c] += B[r, c]
            b = C/h*T
            b[0], b[-1] = T_amb, self.deep_reg_t     # Dirichlet rows are unscaled
            ab[bw, 0], ab[bw, -1] = 1.0, 1.0
            b[i0:i0 + nb] += rhs_add
            Tn = solve_banded((bw, bw), ab, b)

            # audit over this sub-step [J/m2]
            a['ir'] += h*float(np.sum(R0 + J @ (Tn[rows] - x0)))
            gtop = -lower[0]                      # row 1, coupling to Dirichlet node 0
            gbot = -upper[-1]                     # row Nx-2, coupling to Dirichlet node Nx-1
            a['boundary'] += h*(gtop*(T_amb - Tn[1]) + gbot*(self.deep_reg_t - Tn[-2]))
            if h_lat:
                self.q_latent_sum += h*h_lat*(Tn[ig] - Tn[env[-1]])
            T = Tn
        return T
