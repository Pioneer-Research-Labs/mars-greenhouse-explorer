# Data sources

| File | Source | URL | Database, version | Downloaded |
|---|---|---|---|---|
| `raw/pvgis_v5_3_tmy_denver.json` | EU JRC PVGIS typical meteorological year, lat 39.74, lon −104.99 | https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat=39.74&lon=-104.99&outputformat=json | PVGIS 5.3; radiation PVGIS-ERA5, meteo ERA5, 2005–2023 | 2026-12-04 |
| `raw/pvgis_v5_3_tmy_philly.json` | same, lat 39.95, lon −75.17 | https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat=39.95&lon=-75.17&outputformat=json | same | 2026-12-04 |
| `raw/pvgis_v5_3_tmy_beijing.json` | same, lat 39.90, lon 116.41 | https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat=39.90&lon=116.41&outputformat=json | same | 2026-12-04 |
| `raw/pvgis_v5_3_tmy_utqiagvik.json` | same, lat 71.29, lon −156.79 | https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat=71.29&lon=-156.79&outputformat=json | same | 2026-12-04 |
| `<site>_tmy.csv` | converted from the raw file by `code/prepare_weather.py` | | | 2026-12-08 |
| `<site>_sun.npz` | sun position (pvlib 0.15.2 `solarposition.get_solarposition`, 1-minute UTC grid, 2001) | | | 2026-12-08 |
| `sites.json` | site metadata, written by `code/prepare_weather.py` | | | 2026-12-08 |
| `../mars/*.csv` | copies of the MSC-010 Mars GCM files | `MSC-010/` | as MSC-010 | 2026-12-04 |

## Reference data for validation (opened, values not stored as files)

| Item | Source | URL | Opened |
|---|---|---|---|
| NOAA 1991–2020 normals: Utqiaġvik (USW00027502) −10.2 °C; Denver Intl (USW00003017) 10.7 °C; Denver-Stapleton (USW00023062) 10.7 °C; Philadelphia (USW00013739) 13.5 °C | NCEI normals CSVs | https://www.ncei.noaa.gov/data/normals-monthly/1991-2020/access/ (and normals-annualseasonal) | 2026-12-08 |
| Beijing 54511 monthly normals (mean of monthly values 13.3 °C) | JMA | https://www.data.jma.go.jp/cpd/monitor/nrmlist/NrmMonth.php?stn=54511 | 2026-12-08 |
| CALM U1 Barrow end-of-season thaw depth, 1993–2026 | CALM North summary table | https://www2.gwu.edu/~calm/data/north_files/sheet001.htm | 2026-12-08 (year columns to confirm against the XLS) |
| Barrow 2 borehole temperatures | UAF Permafrost Lab | https://permafrost.gi.alaska.edu/site/br2 | 2026-12-08 |
| Glazing U-values and infiltration rates | ASAE EP406.4 JAN03, Tables 1–2, p. 700 | https://ceac.arizona.edu/sites/default/files/ASAE%20-.pdf | 2026-12-08 |
| Glazing R-values | UGA Extension B792, Table 1 | https://fieldreport.caes.uga.edu/publications/B792/greenhouses-heating-ventilation-and-cooling/ | 2026-12-08 |
