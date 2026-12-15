"""Fetch Mars Climate Database v6.2 surface sunlight from the MCD web interface
(www-mars.lmd.jussieu.fr/mcd_python, LMD/OU/IAA/ESA/CNES), climatology scenario
(dust=1, average solar EUV), 10 m above the surface.

One request per (Ls, longitude, variable set): a latitude x local-time table of
  set 1 (raw/ls*_lon*.txt):
  fluxsurf_dn_sw  incident solar flux on a horizontal surface (W/m2)
  fluxtop_dn_sw   incident solar flux at the top of the atmosphere (W/m2)
  tauref          daily mean dust column visible optical depth
  fluxsurf_lw     thermal IR flux on the surface (W/m2)
  set 2 (raw/set2_ls*_lon*.txt, added 2026-12-13 for W17):
  t               air temperature, 10 m above the surface (K)
  tsurf           surface temperature (K)
  ps              surface pressure (Pa)
Ls 0..345 every 15 deg, longitude 0..315 every 45 deg (the web interface has no
zonal mean for text output; zonal means are taken here). Raw text kept in raw/.

Usage: python fetch_mcd.py         (skips files already in raw/)
       python fetch_mcd.py build   (writes mcd_zonal.npz from raw/)
"""
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
BASE = 'https://www-mars.lmd.jussieu.fr/mcd_python/'
LS = np.arange(0, 360, 15)
LON = np.arange(0, 360, 45)
SETS = {'': ['fluxsurf_dn_sw', 'fluxtop_dn_sw', 'tauref', 'fluxsurf_lw'],
        'set2_': ['t', 'tsurf', 'ps']}


def fetch(ls, lon, prefix=''):
    VARS = SETS[prefix]
    out = RAW / f'{prefix}ls{ls:03d}_lon{lon:03d}.txt'
    if out.exists() and out.stat().st_size > 1000:
        return out
    q = dict(datekeyhtml=1, ls=f'{ls}.', localtime='all', latitude='all', longitude=f'{lon}.',
             altitude='10.', zkey=3, isfixedlt='off', dust=1, hrkey=1, zonmean='off',
             diumean='off', averaging='off', dpi=80, islog='off', colorm='jet', proj='cyl',
             iswind='off', **{f'var{i+1}': v for i, v in enumerate(VARS)})
    data = urllib.parse.urlencode(q).encode()
    for attempt in range(4):
        try:
            html = urllib.request.urlopen(BASE + 'cgi-bin/mcdcgi.py', data=data, timeout=600).read().decode()
            m = re.search(r"txt/[0-9a-f]+\.txt", html)
            if not m:
                raise RuntimeError('no txt link in response')
            txt = urllib.request.urlopen(BASE + m.group(0), timeout=120).read().decode()
            if txt.count('Columns 2+') != len(VARS):
                raise RuntimeError('unexpected file contents')
            out.write_text(txt)
            return out
        except Exception as e:                      # noqa: BLE001
            print(f'  retry ls {ls} lon {lon}: {e}', flush=True)
            time.sleep(30*(attempt + 1))
    raise RuntimeError(f'failed ls {ls} lon {lon}')


def parse(path, VARS):
    """{var: (lat[nlat], lt[nlt], value[nlat, nlt])} from one raw file."""
    blocks = path.read_text().split('### Columns 2+ are ')[1:]
    res = {}
    for b, v in zip(blocks, VARS):
        lines = b.splitlines()
        lt = np.array(lines[[i for i, l in enumerate(lines) if l.startswith('----')][0]].split('||')[1].split(), float)
        rows = [l for l in lines if re.match(r'^[+-]\d{3} \|\|', l)]
        lat = np.array([float(r.split('||')[0]) for r in rows])
        val = np.array([r.split('||')[1].split() for r in rows], float)
        res[v] = (lat, lt, val)
    return res


def build():
    VARS = [v for vs in SETS.values() for v in vs]
    arr = {v: [] for v in VARS}
    for ls in LS:
        per_lon = {v: [] for v in VARS}
        for lon in LON:
            p = {}
            for prefix, vs in SETS.items():
                p.update(parse(RAW / f'{prefix}ls{ls:03d}_lon{lon:03d}.txt', vs))
            for v in VARS:
                lat, lt, val = p[v]
                per_lon[v].append(val)
        for v in VARS:
            arr[v].append(np.mean(per_lon[v], axis=0))
    np.savez_compressed(HERE / 'mcd_zonal.npz', ls=LS.astype(float), lat=lat, lt=lt, lon_used=LON.astype(float),
                        **{v: np.array(arr[v]) for v in VARS},
                        source='MCD v6.2 web interface, climatology ave solar, 10 m, zonal mean of 8 longitudes')
    print('wrote mcd_zonal.npz', {v: np.array(arr[v]).shape for v in VARS})


if __name__ == '__main__':
    if sys.argv[1:] == ['build']:
        build()
    else:
        RAW.mkdir(exist_ok=True)
        jobs = [(a, b, p) for p in SETS for a in LS for b in LON]
        n, t0 = len(jobs), time.time()
        for i, (ls, lon, prefix) in enumerate(jobs):
            fetch(int(ls), int(lon), prefix)
            print(f'[progress] {i+1}/{n}  {prefix or "set1_"}ls {ls} lon {lon}  {time.time()-t0:.0f} s', flush=True)
            time.sleep(1.0)
        build()
