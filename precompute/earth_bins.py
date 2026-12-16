"""
Earth look-alike places for the webapp photo (notes/DECISIONS.md W13, W20, W27, W37).

Purpose: show a place on Earth with a roughly similar climate to the pond. Round 16 (W37,
Devon 2026-12-16: "find places with roughly similar climates"): match on climate, not liquid
share alone. The pond's year-3 temperatures are summarised like a climate record: annual mean,
mean of the warmest and of the coldest "month" (twelfths of the Mars year).

  1. boils (year-3 maximum 100 C or more)            -> Dallol (15)
  2. more than 5 % of year 3 above 45 C               -> hot springs by maximum (11-14);
                                                         these match the water, not the air
  3. never thaws (maximum below first ice, -1.7 C)    -> the Antarctic site with the nearest
                                                         annual mean (1-3)
  4. thaws, but liquid less than 10 % of year 3       -> Miers Valley (4)
  5. otherwise                                        -> the nearest climate among 5-10:
     distance = sqrt(d_mean^2 + (d_warmest^2 + d_coldest^2) / 2)

Station normals (daily mean air temperature) from Wikipedia climate tables, read 2026-12-16;
primary sources are cited on those pages. Earlier rules: earth_bins_npp.py (NPP),
earth_bins_round10.py and earth_bins_round13.py (liquid share and spell). Same photos.
"""
import math

WHERE = {
    1: 'Dome C, East Antarctic Plateau, Antarctica',
    2: 'Upper Wright Valley, McMurdo Dry Valleys, Antarctica',
    3: 'Lake Bonney, Taylor Valley, Antarctica',
    4: 'Miers Valley, McMurdo Dry Valleys, Antarctica',
    5: 'Ellesmere Island, Nunavut, Canada',
    6: 'Yukon Delta, Alaska, USA',
    7: 'Landmannalaugar, Iceland',
    8: 'Algonquin Park, Ontario, Canada',
    9: 'Sutschke-See, Brandenburg, Germany',
    10: 'Tegallalang, Bali, Indonesia',
    11: 'Ubari, Fezzan, Libya',
    12: 'Biscuit Basin, Yellowstone, Wyoming, USA',
    13: 'Grand Prismatic Spring, Yellowstone, Wyoming, USA',
    14: 'Crested Pool, Yellowstone, Wyoming, USA',
    15: 'Dallol, Afar, Ethiopia',
}
# bin -> (annual mean, warmest-month mean, coldest-month mean in C, station, source); None = not found
CLIMATE = {
    1: (-51.7, -30.4, -65.3, 'Concordia Station', 'https://en.wikipedia.org/wiki/Concordia_Station'),
    2: (-19.7, 1.4, -38.0, 'Vanda Station, Wright Valley', 'https://en.wikipedia.org/wiki/Vanda_Station'),
    3: (-17.3, None, None, 'Lake Bonney', 'https://en.wikipedia.org/wiki/McMurdo_Dry_Valleys'),
    4: (-16.5, None, None, 'Dry Valleys valley floor', 'https://en.wikipedia.org/wiki/McMurdo_Dry_Valleys'),
    5: (-18.1, 6.8, -36.8, 'Eureka, 1991-2020', 'https://en.wikipedia.org/wiki/Eureka,_Nunavut'),
    6: (-0.3, 13.5, -13.9, 'Bethel, 1991-2020', 'https://en.wikipedia.org/wiki/Bethel,_Alaska'),
    7: (-0.9, 7.3, -6.4, 'Hveravellir, central highlands, 1965-2004', 'https://en.wikipedia.org/wiki/Hveravellir'),
    8: (4.0, 18.8, -13.2, 'Algonquin Park (Lake Traverse)', 'https://en.wikipedia.org/wiki/Algonquin_Provincial_Park'),
    9: (10.0, 19.8, 0.8, 'Cottbus, 1991-2020 (check)', 'https://en.wikipedia.org/wiki/Cottbus'),
    10: (27.5, 28.1, 26.2, 'Denpasar, 1991-2020 (check)', 'https://en.wikipedia.org/wiki/Denpasar'),
}
BINS = {b: WHERE[b] for b in WHERE}                     # label per bin (the place)
FIRST_ICE = -1.7                                        # C, DMM brine


def earth_bin(mean, warm, cold, t_max, liquid, hot):
    """Bin from year-3 pond temperatures (C): annual mean, warmest- and coldest-month means,
    maximum; share of year 3 liquid and above 45 C (0-1)."""
    if t_max >= 100:
        return 15
    if hot > 0.05:
        return 14 if t_max >= 85 else 13 if t_max >= 70 else 12 if t_max >= 55 else 11
    if t_max < FIRST_ICE:
        return min((1, 2, 3), key=lambda b: abs(CLIMATE[b][0] - mean))
    if liquid < 0.10:
        return 4
    return min(range(5, 11), key=lambda b: math.sqrt((CLIMATE[b][0] - mean) ** 2 + ((CLIMATE[b][1] - warm) ** 2
                                                                                     + (CLIMATE[b][2] - cold) ** 2) / 2))
