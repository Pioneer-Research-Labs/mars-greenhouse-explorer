"""
Webapp Phase 1: precompute runs (TASK.md Phase 1).

Every run: ml_v3.V3Model (W2, W4, W6, W8, W9 + W15: ground ice to 45.5 m;
W16-W17: MCD sunlight, air temperature, sky IR and ground temperature),
albedo 0.13 liquid / 0.20 frozen, Mars 40 N, sealed, dt 120 s, 4 Mars years.
Uncovered pond: ml_v3.MarsOpenPondV3. Older runners: run_grid_v2.py (W9, runs in
*_v2/ folders), run_grid_v1.py (runs_v1_prefix/).

Usage:
  python run_grid.py jobs [slab|panel|all]     write jobs.csv (the job list)
  python run_grid.py jobs materials            write jobs_materials.csv (Memo 1.2 sweeps)
  python run_grid.py run [KEY ...]             run jobs.csv (or the given keys),
                                               skipping finished runs
Env: ML_SOLS shortens runs (tests; output then goes to runs_test/),
     ML_WORKERS caps workers (default 86, never above 90 % of cores).

Output per run: runs/<key with : as _>.npz
  T_top_cK   int16, 20-minute top-water temperature, 0.01 K units, in C, clipped to
             +-327.67 C (trace_clipped True if so; sol_* stats are not clipped)
  t_sol      float32, sample times (sol)
  sol_mean, sol_min, sol_max   per-sol top-water temperature (C)
  sol_liq    per-sol mean liquid fraction of the top pond node
  sol_sun    per-sol mean sunlight reaching the pond (W/m2, all bounces)
  sol_heat   per-sol mean heat factor h (npp_rule.heat)
  latent_mean  mean vapour-link flux, pond to inner sheet (W/m2)
  open_pond only: T_top_cK and sol_liq follow the highest wet node; T_surface_cK is
  the surface node; dry_depth_mm the dry layer above the water; water_lost (kg/m2)
  key, tau, G, eps_out, dt, n_sols, wall_s, model
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'model' / 'code'))

from greenhouse_model import DEFAULT_CONFIG, SOL_PER_MARS_YEAR  # noqa: E402
from multilayer import build_multilayer_model, OpticsTable, steady_state  # noqa: E402
import ml_v2 as V  # noqa: E402
import ml_v3 as V3  # noqa: E402
import npp_rule  # noqa: E402
import webapp_designs as W  # noqa: E402
import products  # noqa: E402
import ml_open_mars as OP  # noqa: E402

DT = float(os.environ.get('ML_DT', 120.0))
STORE_S = 1200.0
LAT = 40.0
ALBEDO = dict(albedo_liq=0.13, albedo_ice=0.20)
MODEL = 'V3Model (ml_implicit W2 + ml_reflect W4/W6 + ml_brine W8 + ml_v2 W9 + ml_v3 W15-W17)'
N_SOLS_FULL = int(round(4*SOL_PER_MARS_YEAR)) + 1
TEST = 'ML_SOLS' in os.environ
N_SOLS = int(os.environ.get('ML_SOLS', N_SOLS_FULL))
OUT = Path(os.environ['ML_OUT']) if 'ML_OUT' in os.environ else HERE / ('runs_test' if TEST else 'runs')
JOBS = HERE / 'jobs.csv'
MAX_WORKERS = min(int(os.environ.get('ML_WORKERS', 86)), int(0.9*os.cpu_count()))

# ---- grid definitions (TASK.md Phase 1) --------------------------------------
SLAB_TAU = np.r_[0.05, 0.10, 0.15, np.round(np.arange(0.20, 1.001, 0.05), 2)]
SLAB_R = np.r_[np.geomspace(0.0005, 0.3, 13)[:-1], np.geomspace(0.3, 3.0, 25),
               np.geomspace(3.0, 30.0, 7)[1:]]          # tau/G, m2K/W
G_RANGE = (0.03, 100.0)
SLAB_EPS = (0.9, 0.1)
PANEL_T1 = np.round(np.arange(0.75, 0.9501, 0.01), 2)
PANEL_N = {0: range(1, 21), 1: range(1, 13)}             # low-e capped at 12 sheets

# Memo 1.2 materials table (p. 12): conductivity W/m/K, extinction alpha 1/m.
# Run as slabs at their real thickness: mat:<name>:<L mm>:<eps_out>.
MEMO_MATERIALS = {
    'silica_aerogel': (0.010, 20.0),          # Si monolith aerogel
    'silanized_cellulose_aerogel': (0.014, 7.5),
    'cellulose_aerogel': (0.020, 23.0),
    'topgal_slab': (0.026, 36.0),             # memo's slab fit of TopGal (product: see presets)
    'thermaglas_slab': (0.035, 17.0),         # memo's slab fit of Thermaglas
    # Pioneer cellulose aerogel (Devon, 2026-12-11; corrected 2026-12-17 after cleaning the
    # transparency data): sample about 10 mm thick, measured tau 0.61, G 1.16 W/m2K
    # (tau/G 0.52) -> k = G L = 0.0116 W/m/K, alpha = -ln(0.61)/0.010 = 49.4 /m. Was tau 0.68,
    # G 1.62 (runs kept in runs_materials_pioneer_v1/). Normal-incidence tau and film-free G
    # assumed (map convention).
    'pioneer_cellulose_aerogel': (1.16*0.010, -np.log(0.61)/0.010),   # corrected 2026-12-17 (W38); was 0.68, 1.62
}
MAT_L_MM = (5, 10, 15, 20, 25, 30, 35, 40, 50, 60)
# Polar bear fur, best case (Devon 2026-12-11; MSC-010 MATERIALS_SOURCES.md):
# 45 mm, tau 0.035, k 0.032 W/m/K, absorbed share of removed light 0.51, eps 0.9.
FUR_BEST = dict(tau=0.035, k=0.032, L=0.045, eps=0.9, sw_abs=0.51)
MAT_EPS = (0.9, 0.1)


def slab_jobs():
    rows = []
    for eps in SLAB_EPS:
        for tau in SLAB_TAU:
            for r in SLAB_R:
                G = tau/r
                if G_RANGE[0] <= G <= G_RANGE[1]:
                    rows.append(dict(key=f'slab:{tau:.2f}:{G:.5g}:{eps:g}', kind='slab'))
    return rows


def panel_jobs():
    return [dict(key=f'panel:{T1:.2f}:{N}:{lowe}', kind='panel')
            for lowe in (0, 1) for T1 in PANEL_T1 for N in PANEL_N[lowe]]


def material_jobs():
    return [dict(key=f'mat:{name}:{L}:{eps:g}', kind='material')
            for name in MEMO_MATERIALS for eps in MAT_EPS for L in MAT_L_MM]


def slab_params(key):
    """(tau, G, eps_out, L m) of a slab: or mat: key."""
    if key == 'fur:best':
        f = FUR_BEST
        return f['tau'], f['k']/f['L'], f['eps'], f['L']
    if key.startswith('mat:'):
        name, L_mm, eps = key.split(':')[1:]
        k, alpha = MEMO_MATERIALS[name]
        L = float(L_mm)/1000.0
        return float(np.exp(-alpha*L)), k/L, float(eps), L
    tau, G, eps = map(float, key.split(':')[1:])
    return tau, G, eps, W.SLAB_L


def fname(key):
    return OUT / (key.replace(':', '_') + '.npz')


def map_position(key, stack):
    """(tau, G, eps_out) of a design on the webapp map. Uncovered pond: no cover."""
    if key == 'open_pond':
        return 1.0, np.inf, np.nan
    if key.startswith(('slab:', 'mat:', 'fur:')):
        return slab_params(key)[:3]
    tau = stack.optics.T_normal if stack.optics is not None else OpticsTable(stack).T_normal
    return tau, float(steady_state(stack).G_eq), stack.sheets[0].eps_top


class _Recorder(V3.V3Model):
    """V3Model that also sums the sunlight reaching the pond per sol."""

    def _solar_split(self, sol_frac, sol_number):
        G, S = super()._solar_split(sol_frac, sol_number)
        k = int(sol_number - self.start_date)
        if k < len(self.sun_sum):
            self.sun_sum[k] += G
            self.sun_cnt[k] += 1
        return G, S


class _OpenRecorder(V3.MarsOpenPondV3):
    """Uncovered pond (W11) that sums the sunlight reaching the pond per sol (GHI)."""

    def _global_horizontal(self, sol_frac, sol_number):
        G = super()._global_horizontal(sol_frac, sol_number)
        k = int(sol_number - self.start_date)
        if k < len(self.sun_sum):
            self.sun_sum[k] += G
            self.sun_cnt[k] += 1
        return G


def run_one(key):
    t0 = time.time()
    if key == 'open_pond':
        m = V3.build_mars_open_pond_v3(LAT)
        m.__class__ = _OpenRecorder
        stack = None
    elif key.startswith(('slab:', 'mat:', 'fur:')):
        tau, G, eps, L = slab_params(key)
        sw = FUR_BEST['sw_abs'] if key.startswith('fur:') else None
        stack = V.angular_slab(W.slab_stack(tau, G, eps, L=L), tau, L, W.SLAB_LAYERS, sw_abs=sw)
        ang = True
    elif key.startswith('glazing:'):                    # glazing:<name> (products.GLAZING)
        stack, ang = products.build_glazing(key.split(':')[1]), True
    elif key.startswith('rhubarb:'):                    # rhubarb:<T1 per bract>[:<bracts>] (products.py)
        parts = key.split(':')
        layers = int(parts[2]) if len(parts) > 2 else 2
        stack, ang = products.build_rhubarb(float(parts[1]), layers=layers), True
    elif key.startswith('product:'):                    # product:<name>[:<walls>] (products.py)
        parts = key.split(':')
        stack = products.build(parts[1], walls=int(parts[2]) if len(parts) > 2 else None)[0]
        ang = True
    else:
        stack, ang = W.get(key)
    if stack is not None:
        m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=LAT, **V3.ground_cfg(LAT)), stack,
                                   angle_dependent=ang, cls=_Recorder, ground_hook=V3.deep_ice_hook,
                                   **ALBEDO)
    n_days = int(np.ceil(N_SOLS)) + 1
    m.sun_sum, m.sun_cnt = np.zeros(n_days), np.zeros(n_days)
    m.run(n_sols=N_SOLS, dt=DT, store_interval=STORE_S)
    i = m.iwater_nodes[0]
    t = m.time_store
    T = m.T_store[:, i] - 273.15
    liq = 1.0 - m.ice_frac_store[:, i]
    extra = {}
    if key == 'open_pond':                              # the pond may dry from the top (W11):
        iw = np.asarray(m.iwater_nodes)                 # follow the highest node still holding water
        wet = m.water_mass_store[:, iw] > 0.0
        j = iw[np.argmax(wet, axis=1)]
        r = np.arange(len(t))
        T = m.T_store[r, j] - 273.15
        liq = np.where(wet.any(axis=1), 1.0 - m.ice_frac_store[r, j], 0.0)
        extra = dict(T_surface_cK=np.round((m.T_store[:, i] - 273.15)*100).astype(np.int16),
                     dry_depth_mm=(np.cumsum(m.dx)[j - 1] - np.cumsum(m.dx)[i - 1]).astype(np.float32)*1e3)
    k = np.floor(t).astype(int)
    n = int(N_SOLS)                                     # whole sols only
    sel = k < n
    k, Ts, ls = k[sel], T[sel], liq[sel]
    cnt = np.bincount(k, minlength=n)
    sol_mean = np.bincount(k, Ts, minlength=n)/cnt
    sol_min = np.full(n, np.inf); np.minimum.at(sol_min, k, Ts)
    sol_max = np.full(n, -np.inf); np.maximum.at(sol_max, k, Ts)
    sol_liq = np.bincount(k, ls, minlength=n)/cnt
    sol_heat = np.bincount(k, npp_rule.heat(Ts), minlength=n)/cnt
    sol_sun = m.sun_sum[:n]/np.maximum(m.sun_cnt[:n], 1)
    tau, G, eps = map_position(key, stack)
    out = fname(key)
    tmp = out.with_suffix('.tmp.npz')
    clipped = bool((T >= 327.67).any() or (T <= -327.68).any())  # int16 cK range; such runs are far
    T_cK = np.round(np.clip(T, -327.68, 327.67)*100).astype(np.int16)  # outside the model's validity
    np.savez_compressed(tmp, T_top_cK=T_cK, trace_clipped=clipped, t_sol=t.astype(np.float32),
                        sol_mean=sol_mean, sol_min=sol_min, sol_max=sol_max, sol_liq=sol_liq,
                        sol_sun=sol_sun, sol_heat=sol_heat, key=key, tau=tau, G=G, eps_out=eps,
                        latent_mean=getattr(m, 'q_latent_sum', 0.0)/(N_SOLS*m.planet.day_sec),
                        water_lost=getattr(m, 'evap_kg', np.nan),
                        dt=DT, n_sols=N_SOLS, wall_s=time.time() - t0, model=MODEL, **extra)
    tmp.rename(out)
    return key, time.time() - t0


def main():
    cmd = sys.argv[1]
    if cmd == 'jobs':
        which = sys.argv[2] if len(sys.argv) > 2 else 'all'
        if which == 'materials':
            rows, out = material_jobs(), HERE/'jobs_materials.csv'
        else:
            rows, out = (slab_jobs() if which in ('slab', 'all') else []) + \
                        (panel_jobs() if which in ('panel', 'all') else []), JOBS
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f'{len(rows)} jobs -> {out}')
        return
    OUT.mkdir(exist_ok=True)
    keys = sys.argv[2:] or list(pd.read_csv(os.environ.get('ML_JOBS', JOBS)).key)
    todo = [k for k in keys if not fname(k).exists()]
    print(f'{len(keys)} jobs, {len(keys) - len(todo)} done, {len(todo)} to run, '
          f'{min(MAX_WORKERS, len(todo))} workers, {N_SOLS} sols each', flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=max(1, min(MAX_WORKERS, len(todo)))) as ex:
        futs = {ex.submit(run_one, k): k for k in todo}
        for f in as_completed(futs):
            done += 1
            try:
                key, wall = f.result()
                msg = f'ok {key} {wall/60:.1f} min'
            except Exception as e:                       # keep going; log the failure
                msg = f'FAILED {futs[f]}: {e!r}'
            el = (time.time() - t0)/3600
            eta = el/done*(len(todo) - done)
            print(f'[{done}/{len(todo)}] {el:.2f} h elapsed, ~{eta:.1f} h left  {msg}', flush=True)


if __name__ == '__main__':
    main()
