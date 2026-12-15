"""
MSC-016 E2-E4: hourly Earth forcing for one site, repeated every 365-day year.

Model time is in days from 1 January 00:00 local standard time, so model days are
local days.  query(day) returns a dict:
  T_air [K], P [Pa], e_vap [Pa], wind10 [m/s], IR_down [W/m2],
  GBH, DHI [W/m2] (horizontal beam and diffuse), cosz (sun at this instant).
Instantaneous fields sit at the PVGIS stamps; irradiance fields sit at stamp + 0.5 h
(prepare_weather.py).  Values are linear in time between samples.  The beam is
zero whenever the sun is below the horizon.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / 'data' / 'earth'
HOURS = 8760
INST = ('T_air_K', 'P_Pa', 'e_vap_Pa', 'wind_10m')
IRR = ('GBH', 'DHI', 'IR_down')


class EarthClimateLookup:

    def __init__(self, site):
        self.site = site
        self.meta = json.load(open(DATA / 'sites.json'))[site]
        self.tz = float(self.meta['tz'])
        self.irr_offset = float(self.meta['irradiance_time_offset_h'])
        df = pd.read_csv(DATA / f'{site}_tmy.csv')
        assert len(df) == HOURS
        # append the first sample so interpolation wraps across the year end
        self._v = {c: np.append(df[c].values.astype(float), df[c].values[0]) for c in INST + IRR}
        self._cosz = np.load(DATA / f'{site}_sun.npz')['cosz_minute_utc'].astype(float)
        self.T_annual_mean = float(df['T_air_K'].mean())

    def _interp(self, col, h):
        x = (h - (self.irr_offset if col in IRR else 0.0)) % HOURS
        i = int(x)
        f = x - i
        a = self._v[col]
        return (1.0 - f)*a[i] + f*a[i + 1]

    def utc_hours(self, day):
        return day*24.0 - self.tz

    def cos_zenith(self, day):
        # table values sit at minute centres (m + 0.5 min); interpolate between them
        x = (self.utc_hours(day)*60.0 - 0.5) % (HOURS*60)
        m = int(x)
        f = x - m
        return (1.0 - f)*self._cosz[m] + f*self._cosz[(m + 1) % (HOURS*60)]

    def query(self, day):
        h = self.utc_hours(day)
        cz = self.cos_zenith(day)
        gbh = self._interp('GBH', h) if cz > 0.0 else 0.0
        return dict(T_air=self._interp('T_air_K', h), P=self._interp('P_Pa', h),
                    e_vap=self._interp('e_vap_Pa', h), wind10=self._interp('wind_10m', h),
                    IR_down=self._interp('IR_down', h), GBH=gbh, DHI=self._interp('DHI', h),
                    cosz=cz)
