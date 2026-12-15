"""
Webapp Phase 0 step 1: converged dt references at Mars 40 N, 3 Mars years.
Runs the snapshot model unchanged, only at a smaller time step.

  slab       Memo 1.2 slab in the base model (run_memo_slab.py)
  p20_8_088  sheet-resolved stack (run_hourly.py)

Usage: python run_dt_reference.py DT KEY [KEY ...]   (env ML_SOLS to shorten for tests)
Output: outputs/dt<DT>/gate_memo_slab_dt<DT>.npz, outputs/dt<DT>/hourly_<key>.npz
"""
import sys
from pathlib import Path

import ml_transient

if __name__ == '__main__':
    dt = float(sys.argv[1])
    out = Path(__file__).resolve().parent.parent / 'outputs' / f'dt{dt:g}'
    out.mkdir(exist_ok=True)
    ml_transient.DT = dt                 # run_hourly reads this at call time
    import run_hourly, run_memo_slab
    run_hourly.OUT = run_memo_slab.OUT = out
    run_memo_slab.DT = dt
    for key in sys.argv[2:]:
        if key == 'slab':
            run_memo_slab.main()
        else:
            run_hourly.run(key)
