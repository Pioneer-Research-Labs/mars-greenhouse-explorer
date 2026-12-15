"""
MSC-016 energy audit: closes the energy budget of a finished run.

Stored change = sensible (rho cp dx (T - 273.15)) + latent of fusion in the pond.
External = solar absorbed + net IR + sensible exchange with outside air + latent
carried out + Dirichlet boundaries.  'refresh' (property updates) and the
phase-change bookkeeping are reported separately.
"""


def audit_report(m, E_sens0, L0, T_end):
    a = m.audit
    dE = m._stored_energy(T_end) - E_sens0
    dL = m.latent_stored() - L0
    external = a['solar'] + a['ir'] + a['sensible_gain'] + a['latent_gain'] + a['boundary']
    resid = dE + dL - external - a['refresh']
    through = abs(a['solar']) + abs(a['ir']) + abs(a['sensible_gain']) + abs(a['latent_gain']) + abs(a['boundary'])
    return dict(dE_sensible=dE, dE_latent=dL, external=external, residual=resid,
                residual_frac_of_throughput=resid/max(through, 1e-9), **a)
