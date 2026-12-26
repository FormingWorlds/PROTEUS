# `proteus.outgas.mass_factor`

The mass factor that ties the surface pressure to the gas mass in the outgassing step.

- `column_factor` gives the factor of the last AGNI column, or 1 for a flat layer.
- `update_mass_factor` takes the factor of the last column, or a share of its change. It keeps the gas masses of the row and sets the pressures that belong to them at the present gravity and radius. In the initialisation stage a new factor also clears the oxygen seed.
- `settle_mass_factor` repeats the outgassing and the AGNI column of a row until the gas mass fits the column. It writes `atm_mass_passes` and `atm_mass_unsettled`.
- `gas_gravity` gives the gravity over the factor in use. The column `gravity` does not change.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor).

## How a row settles

A repeat starts when the gas mass of the row is more than 0.4 % off the mass of the shell. A new factor changes the pressure, and the column answers the new pressure: $\ln c$ moves a part of the way back. In runs of 5 planets with 13,000 to 320,000 bar under a flat layer, this part was 9 to 58 % of the change. Each repeat therefore takes only 0.77 of the change of $\ln c$. For any answer between 0 and 60 %, a repeat then leaves at most 23 % of the difference.

- A row makes at most 5 repeats, and 1 more when its last column gets the flag `atm_extended`. The step to the factor 1 of a flagged column is always whole.
- A flag that goes on in a repeat stays on until the end of the row.
- A repeat whose column does not converge is dropped: the row and the AGNI atmosphere go back to the last column that converged.
- `atm_mass_unsettled` is 1 when the row ends more than 0.5 % off. [When 5 repeats are enough](../../Explanations/gas_mass.md#the-gas-mass-fits-the-column-of-its-own-row) and what the mark means are on the page of the gas mass.

::: proteus.outgas.mass_factor
    options:
      show_source: true
      show_root_heading: true
