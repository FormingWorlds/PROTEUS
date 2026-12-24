# Excerpt of the PALEOS water table

`paleos_water_excerpt.npz` holds 810 pressures (1 bar to 25 GPa) and 86 temperatures (240 to 900 K) of `paleos_water_eos_table_pt.dat`, PALEOS v2.0.0 (Attia et al. 2026, A&A 713, A225), [Zenodo 10.5281/zenodo.24929219](https://doi.org/10.5281/zenodo.24929219). The nodes are those of the table: none is interpolated or left out inside this range.

| Array | Content | Unit | Rounded to |
| --- | --- | --- | --- |
| `P`, `T` | axes | Pa, K | as in the table |
| `rho` | density, shape (P, T) | kg m-3 | 0.01 |
| `s` | specific entropy, shape (P, T) | J kg-1 K-1 | 0.1 |
| `phase` | index into `phase_names`, shape (P, T) | 1 | |
| `phase_names` | PALEOS phase names | | |

The table is a regridded AQUA equation of state (Haldemann et al. 2020, A&A 643, A105). `tests/outgas/test_slow_water_layer.py` compares the excerpt with the full table.
