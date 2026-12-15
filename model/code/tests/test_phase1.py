"""
MSC-016 Phase 1 tests (PHYSICS_CHANGES.md E1-E8).  Hand calculations are written out
in each test so they can be checked line by line.
"""
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq

SIGMA = 5.670374419e-8


# ---------------------------------------------------------------- E1 time base
def test_e1_earth_day_and_year():
    from earth_setup import earth_planet, build_earth_multilayer, EARTH_YEAR_DAYS
    from run_earth import yearly_stats
    import designs as D
    m = build_earth_multilayer(D.stack('example'), earth_planet('denver'))
    m.run(n_sols=2, dt=120.0, store_interval=3600.0)
    assert m.time_store.shape[0] == 2*24              # 1440 steps, one record per hour
    assert abs(m.time_store[-1] - (2 - 1/24)) < 1e-12  # last record at 47 h
    # a 3-year run ends at 1095 days; year 3 covers days 730-1094
    t = np.arange(0, 3*EARTH_YEAR_DAYS + 1, 1/72)     # runs store one extra day
    T = np.where((t >= 730) & (t < 1095), 20.0, -20.0)
    rows = yearly_stats(t, T)
    assert len(rows) == 3 and rows[2]['H'] == 1.0 and rows[1]['H'] == 0.0
    return 'day 86400 s, year 365 d'


# ---------------------------------------------------------------- E2 forcing
def test_e2_lookup_hours_and_half_hours():
    from earth_climate import EarthClimateLookup
    L = EarthClimateLookup('philly')
    df = pd.read_csv(L.meta and (__import__('earth_climate').DATA / 'philly_tmy.csv'))
    for h in (0, 17, 4000, 8759):
        day = (h + L.tz)/24.0                         # model day whose UTC hour is h
        q = L.query(day)
        assert abs(q['T_air'] - df.T_air_K[h]) < 1e-9
        assert abs(q['wind10'] - df.wind_10m[h]) < 1e-9
        q2 = L.query(day + 0.5/24)                   # irradiance sits at stamp + 0.5 h
        assert abs(q2['IR_down'] - df.IR_down[h]) < 1e-9
        q3 = L.query(day + 0.5/24)                   # half hour: between neighbours
        lo, hi = sorted((df.T_air_K[h], df.T_air_K[(h + 1) % 8760]))
        assert lo - 1e-9 <= q3['T_air'] <= hi + 1e-9
    return 'whole hours match, half hours between neighbours'


# ---------------------------------------------------------------- E3 sunlight
def test_e3_zenith_vs_pvlib():
    import pvlib
    from earth_climate import EarthClimateLookup
    worst = 0.0
    for site in ('denver', 'utqiagvik'):
        L = EarthClimateLookup(site)
        rng = np.random.default_rng(1)
        days = rng.uniform(0, 365, 300)
        t = pd.Timestamp('2001-01-01', tz='UTC') + pd.to_timedelta(L.utc_hours(days), unit='h')
        sp = pvlib.solarposition.get_solarposition(t, L.meta['lat'], L.meta['lon'], L.meta['elevation_m'])
        z_ref = sp['apparent_zenith'].values
        z = np.degrees(np.arccos(np.clip([L.cos_zenith(d) for d in days], -1, 1)))
        up = z_ref < 89.0             # sun up; below the horizon refraction is nonlinear and no beam is used
        worst = max(worst, np.abs(z - z_ref)[up].max())
    assert worst < 0.1, worst
    return f'max zenith error with sun up {worst:.4f} deg'


def test_e3_ghi_energy_and_night():
    from earth_climate import EarthClimateLookup, DATA
    out = []
    for site in ('denver', 'philly', 'beijing', 'utqiagvik'):
        L = EarthClimateLookup(site)
        df = pd.read_csv(DATA / f'{site}_tmy.csv')
        days = np.arange(0, 365, 120/86400)
        g = np.empty(days.size); cz = np.empty(days.size)
        for i, d in enumerate(days):
            q = L.query(d)
            g[i], cz[i] = q['GBH'] + q['DHI'], q['cosz']
        ratio = g.mean()/df.GHI.mean()
        assert abs(ratio - 1) < 0.03, (site, ratio)
        beam_night = [L.query(d)['GBH'] for d in days[cz <= 0][:2000]]
        assert max(beam_night) == 0.0
        out.append(f'{site} {ratio:.3f}')
    return 'annual GHI model/file: ' + ', '.join(out)


# ---------------------------------------------------------------- E5 gap gas
def _air_hand(T):
    """ISO 15099 Annex B linear fits for air, typed out independently of the code."""
    return 2.873e-3 + 7.760e-5*T, 3.723e-6 + 4.94e-8*T, 1002.737 + 1.2324e-2*T


def test_e5_air_gap_10_and_20_mm():
    from multilayer import gas_gap_conductance, G_EARTH
    T_up, T_lo, p = 278.15, 288.15, 101325.0
    Tm = 283.15
    k, mu, cp = _air_hand(Tm)
    rho = p*0.02897/(8.314462618*Tm)
    res = []
    for d in (0.010, 0.020):
        Ra = 9.81*(T_lo - T_up)/Tm*d**3/((mu/rho)*(k/(rho*cp)))
        Nu = 1 + 1.44*max(0, 1 - 1708/Ra) + max(0, (Ra/5830)**(1/3) - 1)
        h_hand = k/d*Nu                               # temperature jump negligible at 1 atm
        h = gas_gap_conductance(T_up, T_lo, d, p, gas='air', g=G_EARTH)
        assert abs(h/h_hand - 1) < 1e-3, (d, h, h_hand)
        res.append(f'{1e3*d:.0f} mm: Ra {Ra:.0f}, h {h:.3f} W/m2K')
    # 10 mm, 10 K: Ra ~ 1.1e3 < 1708, conduction only; 20 mm: Ra ~ 9e3, convecting
    return '; '.join(res)


# ---------------------------------------------------------------- E6 outer surface
def test_e6_single_sheet_steady_no_sun():
    """One IR-opaque sheet (eps 0.9 both faces) over water held at 10 C; air 0 C, sky IR
    250 W/m2, 10 m wind 3 m/s.  Hand balance on the sheet:
      h_out (T_a - T) + 0.9 (I - s T^4) + e_eff s (T_w^4 - T^4) + h_in (T_w - T) = 0
    with h_out = 4 + 4 V(2 m), V(2 m) = 3 ln(2/0.03)/ln(10/0.03), e_eff = 1/(1/0.9 + 1/0.98 - 1),
    h_in from Hollands for the 5 cm inside air layer."""
    from earth_setup import earth_planet, build_earth_multilayer
    from multilayer import make_stack, inside_convection
    pl = earth_planet('denver', inside_latent=False)
    st = make_stack(1, 'polycarbonate', sheet_thickness=0.001, eps_outer=0.9, eps_inner=0.9)
    m = build_earth_multilayer(st, pl)
    m.run(n_sols=120/86400, dt=120.0, store_interval=120.0)    # set up solvers
    T_a, I, Tw, P = 273.15, 250.0, 283.15, 101325.0
    m.clim = dict(T_air=T_a, P=P, e_vap=300.0, wind10=3.0, IR_down=I, GBH=0.0, DHI=0.0, cosz=-1.0)
    m.ir_in, m.p_surf = I, P
    T = m.T_final.copy()
    iw, i_s = m.isurface_solid, m.env_indices[0]
    m.rho[iw] *= 1e9                                   # water held at Tw inside the implicit solve
    for _ in range(3000):
        T[iw] = Tw
        T = m._energy_step_earth(T, 0.0, 0.0, T_a, 120.0)
    V2 = 3.0*math.log(2/0.03)/math.log(10/0.03)
    h_out = 4 + 4*V2
    e_eff = 1/(1/0.9 + 1/0.98 - 1)

    def bal(Ts):
        return (h_out*(T_a - Ts) + 0.9*(I - SIGMA*Ts**4) + e_eff*SIGMA*(Tw**4 - Ts**4)
                + inside_convection(Tw, Ts, P)*(Tw - Ts))
    Ts_hand = brentq(bal, 230, 300)
    assert abs(T[i_s] - Ts_hand) < 0.02, (T[i_s], Ts_hand)
    return f'sheet {T[i_s] - 273.15:.3f} C vs hand {Ts_hand - 273.15:.3f} C, h_out {h_out:.2f}'


# ---------------------------------------------------------------- E7 inside air
def test_e7_inside_convection_and_latent_hand_case():
    """Water 20 C under a sheet at 10 C, 5 cm air layer, 1 atm, sealed.
    Hand values (Tm 288.15 K): k 0.025234, mu 1.7958e-5, cp 1006.29, rho 1.22526,
    Ra 1.419e5, Nu 4.320 -> h_c 2.180 W/m2K.
    D = 2.178e-5 (288.15/273.15)^1.81 = 2.399e-5 m2/s, Le 0.8530, h_m 1.966e-3 m/s.
    p_w = 0.94 psat(20 C) = 2193.5 Pa, p_s = psat(10 C) = 1226.1 Pa;
    rho_v 0.016212 and 0.009382 kg/m3; J = h_m * 0.006830 = 1.343e-5 kg/m2/s; q = 33.6 W/m2."""
    from multilayer import inside_convection, latent_fluxes
    h = inside_convection(293.15, 283.15, 101325.0)
    assert abs(h - 2.180) < 0.005, h
    qw, qs, E, C = latent_fluxes(293.15, 283.15, h, 101325.0, 0.0, 0.0, 0.94, True, 2.50e6, 2.83e6)
    assert abs(qw - 33.6) < 0.2 and abs(qs - qw) < 1e-9 and abs(E - C) < 1e-15, (qw, qs)
    return f'h_c {h:.3f} W/m2K, latent {qw:.2f} W/m2'


def test_e7_exchange_split_limits():
    from multilayer import exchange_split
    h = 2.0
    assert exchange_split(h, 0.0) == (h, 0.0)
    g_b, g_o = exchange_split(h, 1e9)
    assert g_b < 1e-6 and abs(g_o - 2*h) < 1e-6
    return 'sealed limit and full-flush limit'


# ---------------------------------------------------------------- D2 vapour cap
def test_d2_vapour_cap_near_boiling():
    from multilayer import latent_fluxes
    qw, qs, E, C = latent_fluxes(375.0, 300.0, 3.0, 101325.0, 0.0, 0.0, 0.94, True, 2.5e6, 2.83e6)
    assert np.isfinite(qw) and qw > 0
    return f'water 102 C, sheet 27 C: latent {qw:.0f} W/m2 (finite)'


# ---------------------------------------------------------------- E10 frozen ground
def test_e10_one_node_melt_conserves_energy():
    """A frozen silt node raised 2 K above 0 C melts part of its ice; sensible + latent
    energy must not change.  Hand: C = rho cp dx, melt mass = C*2/L_f."""
    from earth_setup import earth_planet
    from frozen_ground import build_tundra_bare, L_F
    m = build_tundra_bare(earth_planet('utqiagvik', frozen_ground=True))
    m.run(n_sols=120/86400, dt=120.0, store_interval=120.0)
    T = m.T_final.copy()
    j = 40                                            # a silt node near 0.8 m
    i = m.ground_idx[j]
    m.g_fliq[:] = 0.0
    T[m.ground_idx] = 263.15
    T[i] = 273.15 + 2.0
    E0 = m._stored_energy(T) + m.latent_stored()
    C = m.rho[i]*m.cp[i]*m.dx[i]
    m.frozen_ground_step(T)
    E1 = m._stored_energy(T) + m.latent_stored()
    melted = m.g_fliq[j]*m.g_mw[j]
    assert abs(E1 - E0) < 1e-6*abs(C), (E0, E1)
    assert abs(melted - C*2.0/L_F) < 1e-9 and abs(T[i] - 273.15) < 1e-9
    return f'melted {melted:.4f} kg/m2, energy change {E1 - E0:.2e} J/m2'


# ---------------------------------------------------------------- E4 sky IR
def test_e4_sky_ir_ratio():
    """Plot IR_down / sigma T_air^4 against hour of year for each site; count hours
    outside 0.5-1.0 (PHYSICS_CHANGES.md E4)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from earth_climate import DATA
    from pathlib import Path
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    notes = []
    for ax, site in zip(axes, ('denver', 'philly', 'beijing', 'utqiagvik')):
        df = pd.read_csv(DATA / f'{site}_tmy.csv')
        r = df.IR_down/(SIGMA*df.T_air_K**4)
        ax.plot(df.hour_of_year, r, ',', alpha=0.5)
        ax.axhline(1.0, color='r', lw=0.8); ax.axhline(0.5, color='r', lw=0.8)
        ax.set_ylabel(site)
        hi, lo = int((r > 1).sum()), int((r < 0.5).sum())
        notes.append(f'{site}: {hi} h > 1, {lo} h < 0.5, max {r.max():.2f}')
        assert lo == 0
    axes[-1].set_xlabel('Hour of year (UTC)')
    fig.suptitle('Downward IR / sigma T_air^4 (PVGIS 5.3 TMY, ERA5)')
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parents[2] / 'outputs' / 'figs' / 'sky_ir_ratio.png', dpi=110)
    plt.close(fig)
    return '; '.join(notes)
