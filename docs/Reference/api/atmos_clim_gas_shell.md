# `proteus.atmos_clim.gas_shell`

The gas mass of a hydrostatic shell over that of a flat layer, from an AGNI column.

- `shell_mass_factor` integrates a profile of pressure [Pa] and pressure over density $p/\rho$ [J kg$^{-1}$]. It returns the mass factor $c$ and the relative change of $c$ for a relative change of the outer radius.
- `agni_mass_factor` reads a solved AGNI column. It returns $c$ and the flag for an extended atmosphere, or `None` when the row keeps the last values.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-mass-factor-follows-from-a-column).

The integral does not use the gravity and the layer masses that AGNI stores. Those hold the rotation of the planet, and AGNI keeps their gravity above a lower limit where a layer is not bound.

## How the integral is solved

- **Steps.** The integral goes in steps of 0.01 e-folds of pressure and stops at each level of the column too. Between the levels, $p/\rho$ follows a straight line in $\ln p$. AGNI gives densities in the cells only: the ratio $p/(\rho T)$ goes from the cells to the edges, where the temperature of the edge gives $p/\rho$. The layer masses in the AGNI output take 1 density for each layer, so with 50 levels they add up to about 2 % more.
- **Repeats.** The radius needs the gas mass and the gas mass needs the radius, so the code computes both 40 times in turn. A gas of 250,000 bar needs at most 26 repeats for a relative change below $10^{-7}$.
- **Top.** The gas goes on for 20 e-folds above the column with the last $p/\rho$ of the column. The shell ends at the last place where the gas is bound and below the Hill radius. This place can lie between 2 steps.

## How the flag is set

The flag `atm_extended` compares the change of $\ln c$ for a change of $\ln r$ at the end of the shell with 2 limits ([Where the shell ends](../../Explanations/gas_mass.md#where-the-shell-ends)). It goes on above 0.01.

- **Off again.** Without the flag, the pressure of the next solve is lower, and the gas pulls less on itself. The code follows these pressures until they settle, and the flag goes off only if the change stays below 0.0025 at each of them.
- **Ocean.** With water condensed on the ground, the change is that of the $c$ for gas and water together.
- **Factor of a flagged column.** `atm_mass_factor` still holds the $c$ of the bound part. It is 1 without a bound level. It is also 1 when the gas would outweigh the planet by more than a factor 10, because its own pull then holds it far from the planet.

::: proteus.atmos_clim.gas_shell
    options:
      show_source: true
      show_root_heading: true
