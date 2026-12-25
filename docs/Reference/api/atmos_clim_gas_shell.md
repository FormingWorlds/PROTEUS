# `proteus.atmos_clim.gas_shell`

The gas mass of a hydrostatic shell over that of a flat layer, from an AGNI column.

- `shell_mass_factor` integrates a profile of pressure and density. It returns the mass factor $c$ and the relative change of $c$ for a relative change of the outer radius.
- `agni_mass_factor` reads a solved AGNI column. It returns $c$ and the flag for an extended atmosphere, or `None` when the row keeps the last values.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-mass-factor-follows-from-a-column).

The integral does not use the gravity and the layer masses that AGNI stores. Those hold the rotation of the planet, and AGNI keeps their gravity above a lower limit where a layer is not bound.

## How the integral is solved

- **Steps.** The integral goes in steps of 0.01 e-folds of pressure and stops at each level of the column too. The density follows a straight line in $\ln p$ between the levels. The layer masses in the AGNI output take 1 density for each layer, so with 50 levels they add up to about 2 % more.
- **Repeats.** The radius needs the gas mass and the gas mass needs the radius, so the code computes both 40 times in turn. A gas of 250,000 bar needs at most 26 repeats for a relative change below $10^{-7}$.
- **Top.** The gas goes on for 20 e-folds above the column at the temperature of its top. The end of the shell lies between 2 steps, where the radius is 4 scale heights or the Hill radius.

::: proteus.atmos_clim.gas_shell
    options:
      show_source: true
      show_root_heading: true
