"""
Export the public repository (notes/DECISIONS.md W30) into <project>/repo/: the website in
docs/ (served by GitHub Pages) and the code and inputs needed to rerun the model and rebuild
the page. Whitelist only: no model runs (1.7 GB), no papers, no internal notes.

Usage: python export_repo.py        (then commit and push from repo/; publish.sh does both)
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / 'repo'
sys.path.insert(0, str(HERE))
import build_site  # noqa: E402

COPY = {  # source (relative to the project) -> glob patterns
    'model/code': ['*.py', 'tests/*.py'],
    'model/data/mars': ['*.csv'],
    'model/data/earth': ['sites.json', 'SOURCES.md'],             # read at import by earth_setup.py
    'model/data/mars_mcd': ['fetch_mcd.py', 'mcd_zonal.npz'],
    'DMM_freezing_results': ['per_unit_strength_curve.csv', 'key_temperatures.csv'],
    'precompute': ['run_grid.py', 'products.py', 'earth_bins.py', 'gate_v3.py',
                   'jobs.csv', 'jobs_materials.csv', 'jobs_holdout.csv'],
    'app': ['build_site.py', 'export_repo.py', 'make_favicon.py',
            'make_static_figure.py', 'publish.sh'],
    'app/mockup': ['index.html', 'build_data.py', 'photo_credits.json', 'img/bin*.jpg',
                   'favicon.svg', 'favicon-32.png', 'apple-touch-icon.png'],
    'app/figures': ['explorer_map.png', 'explorer_figure.png', 'explorer_figure_clean.png'],
}

README = """# Mars Greenhouse Explorer

An interactive figure and the model behind it: how warm salty, ice-rich regolith under a
greenhouse cover gets at 40°N on Mars, and how much of the year its water stays liquid, for covers
ranging from aerogels and stacks of plastic sheets to glass, polar bear fur and noble rhubarb.

**Live page:** https://pioneer-research-labs.github.io/mars-greenhouse-explorer/

Made by [Pioneer Labs](https://www.pioneer-labs.org/) for the post on warming Mars with biology.

![Map of covers and the internal temperature under silica aerogel](app/figures/explorer_figure.png)

## What the figure shows

Every cover is reduced to two numbers:

- **τ, light through:** the share of sunlight that passes straight through the cover.
- **G, heat loss:** how much heat leaks out through the cover, in W/m²K (watts per square
  metre per kelvin of temperature difference). Lower is better insulation.

The map colours each (τ, G) on one scale from pale blue through green to red:

- **Blue to green:** the share of the third simulated Mars year that the top of the regolith is
  liquid, full green from 60 % of the year. Liquid means at least half the water is liquid on the
  brine's freezing curve, which is −3.4 °C or warmer.
- **Green to red:** the share of the year above 45 °C, too warm for photosynthesis; full red at
  20 % of the year.
- **Striped:** the water reaches 100 °C at some point and would boil. The model no longer applies.

The temperature chart on the page uses the same colours against temperature. For each cover the
page also gives the longest liquid spell (sols in a row with liquid water, night included). The
detailed static image (`app/figures/explorer_figure.png`) marks where that reaches 100 sols with a
dashed line; `explorer_figure_clean.png` is the same figure with only axes and three labels. The
map covers G from 0.1 to 30 W/m²K; anything that insulates less sits in the "none" column.

Clicking the map interpolates between the four nearest model runs (bilinear in τ and log τ/G). On
20 check runs between grid points (24 run, 4 of them boil), the interpolated year-3 mean and
maximum were within 0.7 °C of a direct run. Preset markers are coloured by their own run. A stack of clear sheets traps
heat differently from a single solid layer with the same τ and G, so with "Clear plastic sheets"
ticked the region our 672 stacks cover is coloured from the stack runs themselves, and a click
picks the nearest stack. A slider sets the light each sheet lets through, with a mark at the
Fresnel limit for an uncoated sheet (92.5 %).

Each preset starts at a recommended setting, one for plain covers and one for low-e: among
settings that never boil and spend no more than 5 % of the year above 45 °C (10 % if nothing else
reaches 25 % liquid), the least cover (fewest layers, thinnest) within 5 points of the most liquid
water. Every preset, thickness, sheet count, bract and pane count shown is its own model run.

The "Similar Earth Environment" photo is the place whose climate is closest to the regolith's in
the third year: annual mean, warmest and coldest month (twelfths of the Mars year), compared with
weather-station normals (`precompute/earth_bins.py`, sources listed there). Covers that spend more
than 5 % of the year above 45 °C get a hot-spring photo instead, and covers that boil get Dallol.

## The model

A one-dimensional heat model of a sealed greenhouse over ice-rich regolith, stepped every 2 minutes for four
Mars years (2,675 sols):

- **Cover.** Either a solid slab (10 nodes; light by Beer-Lambert at the true sun angle, diffuse
  light at its hemispherical average) or a stack of sheets with gas gaps (Fresnel reflection,
  absorption and scattering per sheet, conduction, convection and radiation across each gap).
  Optional low-e coating (emissivity 0.10; its optics are assumed).
- **Inside.** Sealed air with water vapour; vapour evaporates from the surface and condenses on the
  underside of the cover, carrying heat.
- **Regolith and ground.** A top 0.5 m of regolith and water ice, 50/50 by volume, with ice-rich ground of
  the same mix below it to a fixed-temperature bottom at 45.5 m. The water is a brine (Pioneer's
  DMM medium at 80X) that freezes gradually along a curve computed with PHREEQC 3.8.6 and a
  perchlorate-extended FREZCHEM database (`DMM_freezing_results/`). Surface albedo 0.13 when liquid,
  0.20 when frozen; light the surface reflects can bounce back off the cover.
- **Climate.** Sunlight, air temperature 10 m above the surface and sky infrared come from the
  Mars Climate Database v6.2, climatology scenario, as zonal means at the site latitude, by season
  and hour. Sun angle and top-of-atmosphere sunlight come from the model's own orbit. Surface
  pressure comes from the NASA Ames FV3 Mars GCM. One repeating climate year. The ground starts at,
  and is held at the bottom to, the MCD annual-mean surface temperature.

**What it leaves out:** walls and edges (it is 1-D, so it represents covers tens of metres wide),
plants, dust or frost on the cover, and wavelength detail (sunlight is one broad band).

Under the design of Wordsworth et al. 2019 (25 mm silica aerogel, 40°N) this model gives a year-3
mean temperature of 12 °C at the top of the regolith. Their own model, run from their published code, gives about 15 °C
for the ground just under the cover. Ours includes things theirs leaves out (surface albedo, air under
the cover, the day and night cycle); theirs has ice-rich ground to 80 m.

## Repository layout

| Folder | What it holds |
|---|---|
| `docs/` | The website, served by GitHub Pages. Built; do not edit by hand. |
| `model/code/` | The model. `ml_v3.py` is the version used for the page; it builds on `ml_v2.py`, `ml_brine.py`, `ml_reflect.py`, `ml_implicit.py`, `multilayer.py` and `greenhouse_model.py`. |
| `model/data/mars/` | NASA Ames GCM tables by latitude (surface pressure is used). |
| `model/data/mars_mcd/` | `fetch_mcd.py` and its output `mcd_zonal.npz`, the Mars Climate Database extract. |
| `DMM_freezing_results/` | The brine freezing curve. |
| `precompute/` | `run_grid.py` runs the model for every cover on the page; job lists; `products.py` builds real products and glazing; `earth_bins.py` picks the Earth photo; `gate_v3.py` is the check run before the full grid. |
| `app/` | `mockup/index.html` is the page source; `mockup/build_data.py` turns model runs into the page data; `build_site.py`, `export_repo.py` and `publish.sh` build and publish; `make_static_figure.py` draws the images in `app/figures/`. |

Some scripts in `model/code/` come from earlier Earth greenhouse work and need Earth weather files
that are not included. They are not used for the Mars page.

## Running it

Python 3.10 or later:

```
pip install -r requirements.txt
cd precompute
ML_SOLS=30 python run_grid.py run mat:silica_aerogel:25:0.9
```

That runs a 30-sol test of 25 mm silica aerogel and writes `precompute/runs_test/`. Drop
`ML_SOLS` for the full four years (about 15 to 35 minutes per run). Cover keys:

| Key | Cover |
|---|---|
| `slab:<τ>:<G>:<ε>` | Generic slab; ε is the outer emissivity, 0.9 plain or 0.1 low-e |
| `mat:<material>:<thickness mm>:<ε>` | Aerogel slab from its conductivity and extinction (`run_grid.MEMO_MATERIALS`) |
| `panel:<T1>:<sheets>:<low-e 0/1>` | Stack of 200 µm sheets, T1 light through each, 20 mm gaps |
| `glazing:glass<n>` | Glass, n = 1 to 12 panes of 3 mm (`products.GLAZING`) |
| `rhubarb:0.70:<bracts>` | Noble rhubarb bracts |
| `fur:best`, `open_pond` | Polar bear fur; no cover (the key name is historical) |

The full set behind the page is 2,284 runs: 2,104 in the τ–G and sheet-stack grid, 120 aerogel
thicknesses, 36 presets (glass, rhubarb, fur, no cover) and 24 check runs between grid points
(about 18.5 hours on 86 cores for the grid). The job lists are `precompute/jobs*.csv`; the presets
are listed in `precompute/gate_v3.py` (`PRESETS`), plus `rhubarb:0.70:1` to `:8` and
`glazing:glass1` to `glass12`:

```
python run_grid.py run                                            # slab and panel grid -> runs/
ML_JOBS=jobs_materials.csv ML_OUT=runs_materials python run_grid.py run
ML_JOBS=jobs_holdout.csv ML_OUT=runs_holdout python run_grid.py run
ML_OUT=runs_presets python run_grid.py run open_pond fur:best glazing:glass2 rhubarb:0.70:1   # and the rest
```

`ML_WORKERS` caps the number of parallel runs. Then rebuild the page data and site:

```
cd ../app/mockup && python build_data.py
cd .. && python build_site.py ../docs
```

To try another site, change `LAT` in `precompute/run_grid.py`; the climate tables cover every
latitude. The model's raw runs are not in this repository (1.7 GB); `docs/data.json` and the
`docs/*.txt` trace files hold every run's year-3 summary and its temperature in 5-sol steps.

## Sources

- Mars Climate Database v6.2 (LMD, OU, IAA, ESA, CNES): www-mars.lmd.jussieu.fr. Forget et al.
  1999, J. Geophys. Res. 104, 24155–24176. Extract made with `fetch_mcd.py` from the MCD web
  interface; please cite the MCD if you use it.
- NASA Ames Mars Climate Modeling Center, FV3-based Mars GCM reference simulation (beta output
  release 1, 2023), data.nas.nasa.gov/mcmcref.
- Wordsworth, Kerber and Cockell 2019, Nature Astronomy 3, 898–903 (silica aerogel design).
- Feng et al. 2023, Communications Biology 6, 706 (noble rhubarb bracts).
- Leroy et al. 2024 (polar bear fur), www.mdpi.com/2673-7248/4/4/29.
- Abraham et al. 2023, Nature Energy 8, 381 (silanized cellulose aerogel).
- Silica aerogel properties: values compiled in Pioneer Labs' Memo 1.2. Pioneer cellulose
  aerogel: measured in our lab, about 10 mm: 61 % light through, 1.16 W/m²K.
- Photos: Wikimedia Commons, credited on the page (`app/mockup/photo_credits.json`).

`app/export_repo.py` and `app/publish.sh` are the maintainers' tools for copying the project into
this repository and publishing it; you do not need them to run the model.

## Licence

Code: MIT (see `LICENSE`). The photos keep their Wikimedia Commons licences, and the climate
data keep the terms of their sources.
"""

LICENSE = """MIT License

Copyright (c) 2026 Pioneer Labs

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

DMM_README = """# Brine freezing curve

How much of the pond water is still liquid at each temperature, for Pioneer's DMM medium. Computed
with PHREEQC 3.8.6 and a perchlorate-extended FREZCHEM database: equilibrium cooling in small steps,
ice and every salt in the database allowed to form, nitrate treated as chloride.

- `per_unit_strength_curve.csv`: liquid % per unit of medium strength X; the model uses 80X
  (`model/code/ml_brine.py`): first ice at −1.6 °C, half frozen at −3.4 °C, 95 % frozen at
  −21.8 °C.
- `key_temperatures.csv`: the same key temperatures for strengths 40X to 100X.
"""

REQUIREMENTS = "numpy\nscipy\npandas\nmatplotlib\npillow\n"
GITIGNORE = """__pycache__/
*.pyc
precompute/runs*/
precompute/logs/
model/outputs/
model/data/mars_mcd/raw/
app/site/
"""


def main():
    REPO.mkdir(exist_ok=True)
    if not (REPO / '.git').exists() and (HERE / 'site' / '.git').exists():
        shutil.move(str(HERE / 'site' / '.git'), str(REPO / '.git'))       # one-time move of the repo
    for q in REPO.iterdir():
        if q.name != '.git':
            shutil.rmtree(q) if q.is_dir() else q.unlink()
    n = 0
    for src, pats in COPY.items():
        for pat in pats:
            for f in sorted((ROOT / src).glob(pat)):
                dst = REPO / src / f.relative_to(ROOT / src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                n += 1
    build_site.main(REPO / 'docs')
    (REPO / 'README.md').write_text(README)
    (REPO / 'LICENSE').write_text(LICENSE)
    (REPO / 'DMM_freezing_results' / 'README.md').write_text(DMM_README)
    (REPO / 'requirements.txt').write_text(REQUIREMENTS)
    (REPO / '.gitignore').write_text(GITIGNORE)
    print(f'exported {n} files plus docs/ to {REPO}')


if __name__ == '__main__':
    main()
