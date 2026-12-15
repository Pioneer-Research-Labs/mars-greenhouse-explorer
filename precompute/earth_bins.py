"""
Earth look-alike bins for the webapp photo (notes/DECISIONS.md W13, W20, W27).

Purpose: vibes. Each cover gets one of 15 bins from its year-3 pond temperatures
and liquid water, ordered from lifeless and frozen, through increasingly wet and
green, to too hot. Hot bins go first (keyed by the year-3 maximum), then the
never-thawing ponds (keyed by the year-3 mean), then everything else by the share
of year 3 the pond is liquid (W21) and the longest liquid spell: without a 100-day
spell a cover gets at most the sparse bin 5. Bins 4-9 were keyed on NPP until
2026-12-14 (earth_bins_npp.py), then on liquid alone (earth_bins_round10.py).
Thresholds ASSUMED; same photos.
"""
BINS = {
    1: 'Never thaws, mean below -50 C',
    2: 'Never thaws, mean -50 to -30 C',
    3: 'Never thaws, mean -30 to -11 C',
    4: 'Brief thaw: liquid under 25 % of the year, or no 100-day spell',
    5: 'Liquid 25-45 % of the year, or no 100-day spell',
    6: 'Liquid 45-60 % of the year',
    7: 'Liquid 60-75 % of the year',
    8: 'Liquid 75-90 % of the year',
    9: 'Liquid 90 % of the year or more',
    10: 'Warm: mean 15 C or more, max below 45 C',
    11: 'Hot: max 45-55 C',
    12: 'Hot: max 55-70 C',
    13: 'Very hot: max 70-85 C',
    14: 'Very hot: max 85-100 C',
    15: 'Above 100 C (model not valid)',
}


def earth_bin(mean, t_max, liquid, spell):
    """Bin number from year-3 mean and max pond temperature (C), the share of year 3
    the pond is liquid (0-1) and the longest liquid spell (sols). Round 11 (W27): stricter
    liquid cut-offs, and covers without a 100-day spell get at most the sparse bin 5."""
    for lim, b in ((100, 15), (85, 14), (70, 13), (55, 12), (45, 11)):
        if t_max >= lim:
            return b
    if t_max < -1.7:                                # never thaws (first ice of the brine)
        return 1 if mean < -50 else (2 if mean < -30 else 3)
    if mean >= 15:
        return 10
    if spell < 100:
        return 4 if liquid < 0.45 and (liquid < 0.25 or spell < 30) else 5
    for lim, b in ((0.25, 4), (0.45, 5), (0.60, 6), (0.75, 7), (0.90, 8)):
        if liquid < lim:
            return b
    return 9
