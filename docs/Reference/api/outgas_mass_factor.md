# `proteus.outgas.mass_factor`

The mass factor that ties the surface pressure to the gas mass in the outgassing step.

- `column_factor` gives the factor of the last AGNI column, or 1 for a flat layer.
- `update_mass_factor` takes the factor of the last column, or a share of its change. It keeps the gas masses of the row and sets the pressures that belong to them at the present gravity and radius. In the initialisation stage a new factor also clears the oxygen seed.
- `has_search` says whether a row has a gas and a converged column to search on, in a run with the mass of the shell.
- `find_mass_factor` finds the factor at which the last converged column holds the gas mass of the row.
- `settle_mass_factor` repeats the outgassing and the AGNI column of a row until the gas mass fits the column. It writes `atm_mass_passes` and `atm_mass_unsettled`.
- `gas_gravity` gives the gravity over the factor in use. The column `gravity` does not change.
- `warn_flat_layer` warns when a run with a flat layer has a column with more than 1.1 times its gas mass.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor).

## How a row settles

Before the AGNI solve, `find_mass_factor` looks for the factor $c$ at which the last converged column holds the gas mass of the row. The surface pressure is then the flat pressure over $c$, and $c$ must be the factor of the column at that pressure. The search starts at the factor in use, goes outward in steps of $\ln c$ that double from 0.05 up to 0.2, and finds the root in the first step that passes it. It gives up at a $c$ of about 0.001 and 1100. The outgassing runs again until the factor changes by less than 0.1 %, at most 8 times. `next_factor` chooses the factor of each solve: a secant step in $\ln c$, at most 3 times the last miss, and kept between the 2 nearest solves with too little and too much gas.

The search returns nothing without a column. It also returns nothing where the factor jumps, because the end of the shell moves to another level: such a jump is no solution. The row then goes back to its first outgassing solve. The same happens when the chemistry has no solution in a later outgassing solve. When the chemistry fails at the factor of the last column itself, in the first solve of a row, the row is solved at the factor in use before, without a search. In all these cases the log has a warning, and the repeats below follow. If the new AGNI column does not converge, `atm_mass_unsettled` is 1.

After the AGNI solve, a repeat starts when the gas mass of the row is more than 0.4 % off the mass of the shell. It searches again, now on the new column.

- A repeat without a search takes 0.77 of the change of $\ln c$. A new factor changes the pressure, and the column answers the new pressure: $\ln c$ moves a part of the way back. For any answer between 0 and 60 % of the change, such a repeat leaves at most 23 % of the difference.
- A row makes at most 5 repeats.
- A repeat is dropped when its first chemistry solve has no solution or its column does not converge: the row and the AGNI atmosphere go back to the state before the repeat.
- `atm_mass_unsettled` is 1 when the row ends more than 0.5 % off, and when the search failed in a row whose column does not converge. [What the mark means](../../Explanations/gas_mass.md#the-gas-mass-fits-the-column-of-its-own-row) is on the page of the gas mass.

::: proteus.outgas.mass_factor
    options:
      show_source: true
      show_root_heading: true
