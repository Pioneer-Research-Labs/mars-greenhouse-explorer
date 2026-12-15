"""
MSC-016: Earth planet settings and model builders.

earth_planet(site, **overrides) returns a Planet with every Earth switch on
(E1-E9; E10 only for the tundra builder).  Any switch can be overridden to
turn one item off for debugging.
"""
import json
from pathlib import Path

from greenhouse_model import MARS, DEFAULT_CONFIG, build_model_from_config
from multilayer import build_multilayer_model, G_EARTH

DATA = Path(__file__).resolve().parent.parent / 'data' / 'earth'
SITES = json.load(open(DATA / 'sites.json'))
EARTH_DAY_SEC = 86400.0
EARTH_YEAR_DAYS = 365.0


def earth_planet(site, **kw):
    base = dict(name=f'earth_{site}', day_sec=EARTH_DAY_SEC, year_days=EARTH_YEAR_DAYS, site=site,
                gap_gas='air', gap_g=G_EARTH, gap_p='ambient',
                wind_outer=True, inside_conv=True, inside_latent=True, ground_bc=True)
    base.update(kw)
    return MARS.with_(**base)


def earth_config(planet, **cfg_over):
    """DEFAULT_CONFIG with the site latitude and, under E9, deep and start T from the
    site's annual mean air temperature."""
    meta = SITES[planet.site]
    cfg = dict(DEFAULT_CONFIG, LATITUDE=meta['lat'], START_SOL=0)
    if planet.ground_bc:
        cfg['DEEP_REGOLITH_T'] = meta['T_air_annual_mean_K']
        cfg['INITIAL_TEMPERATURE'] = meta['T_air_annual_mean_K']
    cfg.update(cfg_over)
    return cfg


def build_earth_multilayer(stack, planet, angle_dependent=True, **cfg_over):
    return build_multilayer_model(earth_config(planet, **cfg_over), stack,
                                  angle_dependent=angle_dependent, planet=planet)


def build_earth_base(planet, **cfg_over):
    return build_model_from_config(earth_config(planet, **cfg_over), planet=planet)
