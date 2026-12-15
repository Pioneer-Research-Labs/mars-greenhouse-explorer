"""
MSC-016 test runner (no pytest; dependencies are limited by CLAUDE.md).

Usage: python tests/run_tests.py [name-filter]
Runs every test_* function in tests/test_*.py and reports pass/fail.
"""
import importlib.util
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main():
    filt = sys.argv[1] if len(sys.argv) > 1 else ''
    n_pass = n_fail = 0
    for f in sorted(HERE.glob('test_*.py')):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith('test_') and filt in n):
            try:
                msg = getattr(mod, name)()
                n_pass += 1
                print(f'PASS {f.stem}.{name}' + (f'  ({msg})' if msg else ''))
            except Exception:
                n_fail += 1
                print(f'FAIL {f.stem}.{name}')
                traceback.print_exc()
    print(f'{n_pass} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
