"""
MSC-016: convert raw PVGIS 5.3 TMY downloads into model inputs.

Reads  data/earth/raw/pvgis_v5_3_tmy_<key>.json (saved unchanged)
Writes data/earth/<key>_tmy.csv, data/earth/<key>_sun.npz, data/earth/sites.json,
       outputs/figs/climate_<key>.png, outputs/climate_monthly.csv

Time conventions (notes/DECISIONS.md D8):
  * PVGIS time(UTC) stamps; T2m, RH, WS10m, SP are taken as instantaneous at the stamp.
  * G(h), Gb(n), Gd(h), IR(h) are hourly means centred at stamp + 0.5 h
    (PVGIS meta irradiance_time_offset = 0.5; confirmed by GHI-cos(zenith) correlation).
  * Gb(h) = G(h) - Gd(h) is the horizontal beam; the model takes only the incidence
    angle from the sun position, so each hour's energy is kept.
Usage: python prepare_weather.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'earth' / 'raw'
DATA = ROOT / 'data' / 'earth'
FIGS = ROOT / 'outputs' / 'figs'
SIGMA = 5.670374419e-8
DOWNLOADED = '2026-12-04'

# tz: local standard time offset from UTC [h]
SITES = {
    'denver':    dict(name='Denver, Colorado, USA', lat=39.74, lon=-104.99, tz=-7),
    'philly':    dict(name='Philadelphia, Pennsylvania, USA', lat=39.95, lon=-75.17, tz=-5),
    'beijing':   dict(name='Beijing, China', lat=39.90, lon=116.41, tz=8),
    'utqiagvik': dict(name='Utqiagvik (Barrow), Alaska, USA', lat=71.29, lon=-156.79, tz=-9),
}
IRR_OFFSET_H = 0.5


def e_sat_liq(T_K):
    """Saturation vapour pressure over water [Pa], same Magnus form as greenhouse_model._psat_liq."""
    return 610.94*np.exp(17.625*(T_K - 273.15)/(T_K - 30.11))


def convert(key, meta):
    js = json.load(open(RAW / f'pvgis_v5_3_tmy_{key}.json'))
    d = pd.DataFrame(js['outputs']['tmy_hourly'])
    assert len(d) == 8760
    T = d['T2m'].values + 273.15
    out = pd.DataFrame({
        'time_utc': d['time(UTC)'],
        'hour_of_year': np.arange(8760),
        'T_air_K': T,
        'P_Pa': d['SP'].values.astype(float),
        'RH_pct': d['RH'].values,
        'e_vap_Pa': d['RH'].values/100.0*e_sat_liq(T),
        'GHI': d['G(h)'].values,
        'DNI': d['Gb(n)'].values,
        'DHI': d['Gd(h)'].values,
        'GBH': (d['G(h)'] - d['Gd(h)']).clip(lower=0).values,
        'IR_down': d['IR(h)'].values,
        'wind_10m': d['WS10m'].values,
    })
    out.to_csv(DATA / f'{key}_tmy.csv', index=False)

    # Sun position on a 1-minute UTC grid of a nominal non-leap year (2001).
    t = pd.date_range('2001-01-01 00:00', periods=365*24*60, freq='min', tz='UTC') + pd.Timedelta(seconds=30)
    sp = pvlib.solarposition.get_solarposition(t, meta['lat'], meta['lon'], js['inputs']['location']['elevation'])
    cosz = np.cos(np.radians(sp['apparent_zenith'].values)).astype(np.float32)
    np.savez_compressed(DATA / f'{key}_sun.npz', cosz_minute_utc=cosz)

    info = dict(meta, key=key, elevation_m=js['inputs']['location']['elevation'],
                source='PVGIS 5.3 TMY API (https://re.jrc.ec.europa.eu/api/v5_3/tmy)',
                radiation_db=js['inputs']['meteo_data']['radiation_db'],
                meteo_db=js['inputs']['meteo_data']['meteo_db'],
                years=f"{js['inputs']['meteo_data']['year_min']}-{js['inputs']['meteo_data']['year_max']}",
                months_selected=js['outputs']['months_selected'],
                irradiance_time_offset_h=IRR_OFFSET_H, downloaded=DOWNLOADED,
                T_air_annual_mean_K=float(T.mean()))
    return out, info


def monthly(df):
    m = df['time_utc'].str[4:6].astype(int)
    g = df.assign(month=m, eps_sky=df.IR_down/(SIGMA*df.T_air_K**4)).groupby('month')
    return g[['T_air_K', 'GHI', 'IR_down', 'wind_10m', 'eps_sky', 'RH_pct']].mean()


def main():
    infos, rows = {}, []
    for key, meta in SITES.items():
        df, info = convert(key, meta)
        infos[key] = info
        mo = monthly(df)
        mo.insert(0, 'site', key)
        rows.append(mo.reset_index())
        fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
        for a, (col, lab) in zip(ax.flat, [('T_air_K', 'Air T [°C]'), ('GHI', 'GHI [W/m²]'),
                                          ('IR_down', 'Downward IR [W/m²]'), ('wind_10m', 'Wind 10 m [m/s]')]):
            y = mo[col] - (273.15 if col == 'T_air_K' else 0)
            a.plot(mo.index, y, 'o-')
            a.set_ylabel(lab); a.grid(alpha=0.3)
        for a in ax[1]:
            a.set_xlabel('Month'); a.set_xticks(range(1, 13))
        fig.suptitle(f"{meta['name']}: PVGIS 5.3 TMY ({info['radiation_db']}), monthly means")
        fig.tight_layout()
        fig.savefig(FIGS / f'climate_{key}.png', dpi=130)
        plt.close(fig)
        print(key, 'annual mean T %.1f C' % (info['T_air_annual_mean_K'] - 273.15))
    json.dump(infos, open(DATA / 'sites.json', 'w'), indent=1)
    pd.concat(rows).to_csv(ROOT / 'outputs' / 'climate_monthly.csv', index=False)


if __name__ == '__main__':
    main()
