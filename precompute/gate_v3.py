"""
Gate for the v3 model (notes/DECISIONS.md W15-W17), then launch the full rerun if it passes.
Meant to run detached:  setsid nohup python gate_v3.py > logs/gate_v3.txt 2>&1 &

0. Steady state: model/code/gate_mars.py must pass unchanged (CLAUDE.md).
A. Runner wiring: run_grid.run_one (v3) for one Mars year must reproduce year 1 of
   the hand-wired v3 test runs (model/deep_ice_check/runs_mcd). Pass: every sol
   mean within 0.01 K.
B. Step size: v3 at dt 120 s vs 30 s, one Mars year. Pass: per-sol mean within
   0.3 K on every sol, year mean within 0.1 K, H within 2 points (as W9; ASSUMED).
C. Energy audit (audit.audit_report), 40 sols at 120 s. Pass: |residual| below
   1e-4 of the energy throughput (W9 cases were about 1e-5; ASSUMED).
D. Surprise checks. Every year-1 run in A is colder than its v2 run (less sun,
   colder air: a warmer run would be surprising). Uncovered pond runs a year and
   is colder than v2. All values finite.

If all pass: runs/, runs_materials/, runs_holdout/, runs_presets/ are moved to
*_v2/ and every job (jobs.csv, jobs_materials.csv, jobs_holdout.csv, the 19
presets) is run in one worker pool by run_grid.run_one into its usual folder.
Log: logs/rerun_v3.txt. Report: notes/gate_v3_report.md.
GATE_SOLS env: short plumbing test; never launches.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ROOT / 'model' / 'code'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))

Y = 668.6
TEST = 'GATE_SOLS' in os.environ
N_SOLS = int(os.environ.get('GATE_SOLS', int(Y) + 1))
REPORT = ROOT / 'notes' / ('gate_v3_report_TEST.md' if TEST else 'gate_v3_report.md')
GOUT = HERE / ('runs_gate_v3_test' if TEST else 'runs_gate_v3')
REF = ROOT / 'model' / 'deep_ice_check' / 'runs_mcd'
A_KEYS = ['mat:silica_aerogel:25:0.9', 'panel:0.90:2:0', 'panel:0.90:3:0', 'panel:0.90:8:0',
          'slab:0.50:0.63853:0.9']
B_KEYS = ['panel:0.90:2:0', 'slab:0.50:0.6:0.9', 'panel:0.90:8:0']
C_KEYS = ['slab:0.70:0.5:0.9', 'panel:0.90:8:0', 'panel:0.90:2:0']
PRESETS = ['ca12', 'fur:best', 'glazing:etfe1', 'glazing:glass1', 'glazing:glass2', 'glazing:pe1',
           'glazing:pe2', 'le20_4', 'open_pond', 'p20_8_088', 'p20_8_092', 'p5_12_092',
           'product:thermaglas_16_triple', 'product:topgal_20_x:5', 'product:topgal_20_x:6',
           'product:topgal_20_x:7', 'rhubarb:0.60', 'rhubarb:0.70', 'rhubarb:0.80']
SETS = [('jobs.csv', 'runs'), ('jobs_materials.csv', 'runs_materials'),
        ('jobs_holdout.csv', 'runs_holdout'), (None, 'runs_presets')]


def runner_job(args):
    """Year-1 run through run_grid.run_one into GOUT (A and D)."""
    key, n_sols = args
    import run_grid as R
    R.OUT, R.N_SOLS = GOUT, n_sols
    R.run_one(key)
    return key


def model_job(args):
    """(key, dt, n_sols, kind): kind 'step' -> per-sol means; 'audit' -> energy audit."""
    key, dt, n_sols, kind = args
    import run_grid as R
    import ml_v3 as V3
    import webapp_designs as W
    from multilayer import build_multilayer_model
    from greenhouse_model import DEFAULT_CONFIG
    from audit import audit_report
    if key.startswith('slab:'):
        tau, G, eps, L = R.slab_params(key)
        st, ang = R.V.angular_slab(W.slab_stack(tau, G, eps, L=L), tau, L, W.SLAB_LAYERS), True
    else:
        st, ang = W.get(key)
    m = build_multilayer_model(dict(DEFAULT_CONFIG, LATITUDE=R.LAT, **V3.ground_cfg(R.LAT)), st,
                               angle_dependent=ang, cls=V3.V3Model, ground_hook=V3.deep_ice_hook,
                               **R.ALBEDO)
    m.run(n_sols=n_sols, dt=dt, store_interval=1200.0)
    if kind == 'audit':
        a = audit_report(m, m.E_sens_start, m.L_start, m.T_final)
        through = abs(a['residual']/a['residual_frac_of_throughput']) if a['residual'] else 0.0
        return dict(key=key, kind=kind, residual=a['residual'], frac=a['residual_frac_of_throughput'],
                    through=through)
    i = m.iwater_nodes[0]
    t, T = m.time_store, m.T_store[:, i] - 273.15
    s = t < min(n_sols, Y)
    k = np.floor(t[s]).astype(int)
    Ty = T[s]
    return dict(key=key, kind=kind, dt=dt, sol_mean=(np.bincount(k, Ty)/np.bincount(k)).tolist(),
                mean=float(Ty.mean()), H=float(((Ty >= 4) & (Ty <= 40)).mean()))


def v2_file(key):
    d = HERE / ('runs_materials' if key.startswith('mat:') else
                'runs_presets' if key in PRESETS else 'runs')
    name = key.replace(':', '_')
    if key == 'fur:best':
        name = 'fur_best'
    return d / (name + '.npz')


def gate():
    lines = ['# Gate for the v3 model (W15-W17)', '',
             f'Run {time.strftime("%Y-%m-%d %H:%M")}, by `precompute/gate_v3.py`.', '']
    ok_all = True

    # 0. steady state
    p = subprocess.run([sys.executable, 'gate_mars.py'], cwd=CODE, capture_output=True, text=True)
    import pandas as pd
    q = pd.read_csv(ROOT / 'model' / 'outputs' / 'gate_mars_quick.csv')
    ok = p.returncode == 0 and bool(q.passed.all())
    ok_all &= ok
    lines += ['## 0. Steady state (`gate_mars.py`)', '',
              f'{int(q.passed.sum())} of {len(q)} checks pass. {"PASS" if ok else "FAIL"}', '']

    GOUT.mkdir(exist_ok=True)
    jobs_r = [(k, N_SOLS) for k in A_KEYS + ['open_pond']]
    jobs_m = [(k, dt, N_SOLS, 'step') for k in B_KEYS for dt in (120.0, 30.0)] + \
             [(k, 120.0, min(40, N_SOLS), 'audit') for k in C_KEYS]
    t0 = time.time()
    with ProcessPoolExecutor(len(jobs_r) + len(jobs_m)) as ex:
        fr = [ex.submit(runner_job, j) for j in jobs_r]
        fm = [ex.submit(model_job, j) for j in jobs_m]
        [f.result() for f in fr]
        res = [f.result() for f in fm]
    print(f'gate runs done in {(time.time() - t0)/60:.1f} min', flush=True)
    n = min(N_SOLS, int(Y))

    # A. runner wiring
    lines += ['## A. Runner vs hand-wired v3 test runs (year 1)', '',
              '| Design | Worst per-sol diff | Result |', '|---|---|---|']
    for k in A_KEYS:
        a = np.load(GOUT / (k.replace(':', '_') + '.npz'))['sol_mean'][:n]
        b = np.load(REF / (k.replace(':', '_') + '.npz'))['sol_mean'][:n]
        d = float(np.max(np.abs(a - b)))
        ok = d <= 0.01 and np.isfinite(a).all()
        ok_all &= ok
        lines.append(f'| {k} | {d:.4f} K | {"PASS" if ok else "FAIL"} |')

    # B. step size
    R = {(r['key'], r['dt']): r for r in res if r['kind'] == 'step'}
    lines += ['', '## B. Step size, 120 s vs 30 s (one year)', '',
              '| Design | Worst per-sol diff | Mean 120 s | Mean 30 s | H 120 s | H 30 s | Result |',
              '|---|---|---|---|---|---|---|']
    for k in B_KEYS:
        a, b = R[(k, 120.0)], R[(k, 30.0)]
        d = float(np.max(np.abs(np.array(a['sol_mean']) - np.array(b['sol_mean']))))
        ok = d <= 0.3 and abs(a['mean'] - b['mean']) <= 0.1 and abs(a['H'] - b['H']) <= 0.02
        ok_all &= ok
        lines.append(f"| {k} | {d:.3f} K | {a['mean']:.2f} °C | {b['mean']:.2f} °C | "
                     f"{100*a['H']:.1f} % | {100*b['H']:.1f} % | {'PASS' if ok else 'FAIL'} |")

    # C. energy audit
    lines += ['', '## C. Energy audit (40 sols, 120 s)', '',
              '| Design | Residual | Throughput | Fraction | Result |', '|---|---|---|---|---|']
    for r in (r for r in res if r['kind'] == 'audit'):
        ok = abs(r['frac']) < 1e-4
        ok_all &= ok
        lines.append(f"| {r['key']} | {r['residual']:.0f} J/m² | {r['through']/1e6:.1f} MJ/m² | "
                     f"{r['frac']:.1e} | {'PASS' if ok else 'FAIL'} |")

    # D. surprises: colder than v2, finite
    lines += ['', '## D. Year 1 against v2 (must be colder)', '',
              '| Design | v2 year 1 | v3 year 1 | Change | Result |', '|---|---|---|---|---|']
    for k in A_KEYS + ['open_pond']:
        a = np.load(GOUT / (k.replace(':', '_') + '.npz'))['sol_mean'][:n]
        b = np.load(v2_file(k))['sol_mean'][:n]
        ok = np.isfinite(a).all() and a.mean() < b.mean()
        ok_all &= ok
        lines.append(f'| {k} | {b.mean():.1f} °C | {a.mean():.1f} °C | {a.mean() - b.mean():+.1f} K | '
                     f'{"PASS" if ok else "FAIL"} |')
    return ok_all, lines


def launch():
    import pandas as pd
    for _, d in SETS:
        src, dst = HERE / d, HERE / (d + '_v2')
        if src.exists() and not dst.exists():
            src.rename(dst)
    jobs = []
    for csv, d in SETS:
        keys = PRESETS if csv is None else list(pd.read_csv(HERE / csv).key)
        jobs += [(k, d) for k in keys]
    log = open(HERE / 'logs' / 'rerun_v3.txt', 'w')
    p = subprocess.Popen([sys.executable, 'gate_v3.py', 'rerun'], cwd=HERE, stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return len(jobs), p.pid


def rerun_job(args):
    key, d = args
    import run_grid as R
    R.OUT = HERE / d
    R.OUT.mkdir(exist_ok=True)
    return R.run_one(key)


def rerun():
    """All four job sets in one pool (skips finished runs)."""
    import pandas as pd
    import run_grid as R
    jobs = []
    for csv, d in SETS:
        keys = PRESETS if csv is None else list(pd.read_csv(HERE / csv).key)
        jobs += [(k, d) for k in keys]
    todo = [(k, d) for k, d in jobs
            if not (HERE / d / ('fur_best.npz' if k == 'fur:best' else k.replace(':', '_') + '.npz')).exists()]
    workers = max(1, min(R.MAX_WORKERS, len(todo)))
    print(f'{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run, {workers} workers, '
          f'{R.N_SOLS} sols each, model {R.MODEL}', flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(rerun_job, j): j for j in todo}
        for f in as_completed(futs):
            done += 1
            try:
                key, wall = f.result()
                msg = f'ok {futs[f][1]}/{key} {wall/60:.1f} min'
            except Exception as e:                       # keep going; log the failure
                msg = f'FAILED {futs[f]}: {e!r}'
            el = (time.time() - t0)/3600
            print(f'[{done}/{len(todo)}] {el:.2f} h elapsed, ~{el/done*(len(todo) - done):.1f} h left  {msg}',
                  flush=True)
    print('rerun finished', flush=True)


def main():
    if sys.argv[1:] == ['rerun']:
        return rerun()
    ok_all, lines = gate()
    if ok_all and not TEST:
        n, pid = launch()
        lines += ['', f'**Overall: PASS. Rerun launched: {n} jobs, pid {pid}, log `precompute/logs/rerun_v3.txt`.**']
    else:
        lines += ['', f"**Overall: {'PASS (test, not launched)' if ok_all else 'FAIL. Rerun NOT launched; waiting for Devon.'}**"]
    REPORT.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
