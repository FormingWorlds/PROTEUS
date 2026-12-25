# `proteus.outgas.mass_factor`

The mass factor that ties the surface pressure to the gas mass in the outgassing step.

- `column_factor` gives the factor of the last AGNI column, or 1 for a flat layer.
- `update_mass_factor` takes the factor of the last column, or a share of its change, and moves the pressures of the row onto it. The gas masses stay. In the initialisation stage a new factor also clears the oxygen seed.
- `settle_mass_factor` repeats the outgassing and the AGNI column of a row until the factor of the pressures is within 0.4 % of the factor of the column, at most 5 times. It writes `atm_mass_passes` and `atm_mass_unsettled`.
- `gas_gravity` gives the gravity over the factor in use. The column `gravity` does not change.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor).

::: proteus.outgas.mass_factor
    options:
      show_source: true
      show_root_heading: true
