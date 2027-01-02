# `proteus.atmos_clim.gas_shell`

The gas mass of a hydrostatic shell over that of a flat layer, from an AGNI column.

- `shell_mass_factor` integrates a profile of pressure [Pa] and pressure over density $p/\rho$ [J kg$^{-1}$]. It returns the mass factor $c$ and the relative change of $c$ for a relative change of the outer radius.
- `factor_with_ground_water` counts water on the ground as a flat layer below that shell.
- `agni_mass_factor` reads a solved AGNI column. It returns $c$ and the flag for an extended atmosphere, or `None` when the row keeps the last values.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-mass-factor-follows-from-a-column).

The integral does not use the gravity and the layer masses that AGNI stores. Those hold the rotation of the planet, and AGNI keeps their gravity above a lower limit where a layer is not bound.

## How the integral is solved

- **Steps.** The integral goes in steps of 0.01 e-folds of pressure and stops at each level of the column too. Between the levels, $p/\rho$ follows a straight line in $\ln p$. AGNI gives densities in the cells only: the ratio $p/(\rho T)$ goes from the cells to the edges, where the temperature of the edge gives $p/\rho$. The layer masses in the AGNI output take 1 density for each layer, so with 50 levels they add up to about 2 % more.
- **Repeats.** The radius needs the gas mass and the gas mass needs the radius, so the code computes both 40 times in turn. A gas of 250,000 bar needs at most 26 repeats for a relative change below $10^{-7}$.
- **Top.** The gas goes on for 20 e-folds above the column with the last $p/\rho$ of the column. The shell ends at the Hill radius or at the first sonic radius above the lowest level that the planet holds without the pull of the gas. This place can lie between 2 steps. The pressure left there counts as a flat layer.

## How the flag is set

The flag `atm_extended` is 1 when the gas mass of the shell grows by more than 0.01 of itself per e-fold of its outer radius ([Where the shell ends](../../Explanations/gas_mass.md#where-the-shell-ends)). It follows the column of its own row alone, and the factor does not depend on it.

- **Ocean.** With water condensed on the ground, the growth is that of gas and water together.
- **No shell.** Where no level lies below the sonic and the Hill radius, the factor is 1 and the flag is on.

::: proteus.atmos_clim.gas_shell
    options:
      show_source: true
      show_root_heading: true

# `proteus.atmos_clim.shell_profile`

The last converged AGNI column under another surface pressure, for the outgassing step.

- `store_shell_profile` keeps the pressure, temperature and $p/(\rho T)$ of a converged column. A rejected solve leaves the column before it, and a transparent column clears it.
- `factor_at_pressure` gives the mass factor of that column at another surface pressure. The ground keeps its temperature, and each level its share of the surface pressure. The ratio $p/(\rho T)$ belongs to the pressure and goes with 1 over the molar mass of the new gas. Below the ground of the column its logarithm goes on with the slope between the 2 lowest cells. The gas keeps its share of the surface pressure over an ocean, which is an approximation.
- `restore_shell_profile` reads the column of a resumed run from its snapshot.

::: proteus.atmos_clim.shell_profile
    options:
      show_source: true
      show_root_heading: true
