# Brine freezing curve

How much of the pond water is still liquid at each temperature, for Pioneer's DMM medium. Computed
with PHREEQC 3.8.6 and a perchlorate-extended FREZCHEM database: equilibrium cooling in small steps,
ice and every salt in the database allowed to form, nitrate treated as chloride.

- `per_unit_strength_curve.csv`: liquid % per unit of medium strength X; the model uses 80X
  (`model/code/ml_brine.py`): first ice at −1.6 °C, half frozen at −3.4 °C, 95 % frozen at
  −21.8 °C.
- `key_temperatures.csv`: the same key temperatures for strengths 40X to 100X.
