# Gas mass of an extended atmosphere

Source files: `src/proteus/atmos_clim/gas_shell.py` and `src/proteus/outgas/mass_factor.py`.

## What this page checks

An atmosphere is a shell around the planet, and at one surface pressure it can hold more gas than a flat layer. PROTEUS computes the ratio of the two masses, the mass factor $c$, from each AGNI column, and the outgassing step uses it ([Gas mass of an extended atmosphere](../../Explanations/gas_mass.md)). Validation means here that we run the code on cases where we know the gas mass from another calculation. The first case is a gas of one temperature, where the mass is an integral with a known form. The second case compares the gas mass of a real chemistry solve with a second integral, in steps of radius. If $c$ were wrong, the surface pressure of each run with a light, hot atmosphere would be wrong by the same factor, and with it the dissolved gas and the cooling time. Each case below gives the reason, the setup, the reference and the test details.

## A shell of one temperature holds the mass of the exact integral

**Why this check exists.** The mass factor needs the area, the gravity and the density at each height. If the code dropped one of them, or ended the shell at the wrong level, light and hot atmospheres would get the wrong surface pressure.

**What it tests.** The gas has one temperature, and its own pull is negligible. The only parameter is then $\lambda$, the radius of the ground in scale heights (the scale height is the height over which the pressure falls by a factor $e$). The test runs 14 values from $\lambda = 6$, hot hydrogen on an Earth, to 300. The factor must equal the exact integral. The flag for an atmosphere without a clear end must be on for $\lambda \le 14$ and off for $\lambda \ge 17$.

**How we know the right answer.** For one temperature the radius follows from the pressure in closed form: $R/r = 1 - x/\lambda$ after $x$ e-folds of pressure. So $c = \int (1 - x/\lambda)^{-4} e^{-x}\,\mathrm{d}x$, from the ground to the end of the shell, the level at which the radius is 4 scale heights. The test solves this integral with another method than the code.

**Why it matters.** The chemistry divides by $c$ to get the surface pressure. The flag decides whether it uses $c$ at all.

<figure markdown>
![Mass factor of a shell of one temperature against the ground radius in scale heights](../../assets/validation/atmos_clim_gas_shell_one_temperature.svg#only-light)
![Mass factor of a shell of one temperature against the ground radius in scale heights](../../assets/validation/atmos_clim_gas_shell_one_temperature_dark.svg#only-dark)
<figcaption>Mass factor of the code against the exact integral, the first order and a flat layer.</figcaption>
</figure>

**How to read the plot.** The x axis is $\lambda$, on a log scale: light, hot gas is on the left. The y axis is the mass factor $c$. The solid line is the exact integral. The dots and the open squares are the code, and the test asserts that they lie on the solid line; the tolerance is too small to see. The squares have the flag. The dashed line is the first order $1 + 4/\lambda$ and the dotted line is the flat layer; both are for context, and the test asserts that the code differs from the first order.

??? info "Test details"
    - Reference: the hydrostatic integral for a gas of one temperature, solved with adaptive quadrature.
    - Tolerance: relative $5 \times 10^{-5}$ on $c$; the flag must match for each value.
    - Test id: `tests/atmos_clim/test_gas_shell.py::test_shell_of_one_temperature_matches_the_exact_integral`
    - Command: `pytest tests/atmos_clim/test_gas_shell.py -m reference_pinned`

## A chemistry solve holds the gas mass of the shell

**Why this check exists.** The factor comes from one part of the code, and the chemistry in another part uses it, one step later. If the chemistry used the wrong gravity, or multiplied by $c$ where it must divide, its gas mass would not fit the atmosphere above its surface pressure.

**What it tests.** An Earth with a molten mantle at 3000 K and IW$-$2 (2 log units below the iron-wüstite oxygen buffer) gets 5 hydrogen budgets from $10^{21}$ to $4 \times 10^{22}$ kg. The real CALLIOPE solver finds the surface pressure and the gas mass. A column with an adiabat and 1000 K above it gives $c$ for the next step, as in a run, over 8 steps. The gas mass of the chemistry must then equal the mass of the shell above its own surface pressure. The same 5 budgets run with a flat layer for contrast.

**How we know the right answer.** The test computes the mass of the shell a second time, in steps of radius from the ground upwards, with the hydrostatic balance and the gas density. The code integrates over pressure instead. The two share the temperature profile and the gas constant, so an error in those does not show here.

**Why it matters.** The gas mass and the surface pressure of a row must describe the same atmosphere. With a flat layer, the gas mass of the chemistry is about a third below that of the shell above its surface pressure.

<figure markdown>
![Surface pressure and gas mass of the chemistry over the mass of the shell, against the hydrogen budget](../../assets/validation/outgas_mass_factor_calliope.svg#only-light)
![Surface pressure and gas mass of the chemistry over the mass of the shell, against the hydrogen budget](../../assets/validation/outgas_mass_factor_calliope_dark.svg#only-dark)
<figcaption>Surface pressure (top) and gas mass of the chemistry over the mass of the shell (bottom).</figcaption>
</figure>

**How to read the plot.** The x axis is the hydrogen budget in kg. The top panel shows the surface pressure in bar. The bottom panel shows the gas mass of the chemistry over the mass of the shell above that pressure. The solid line with circles uses the mass of the shell, and the dashed line with squares uses a flat layer. The test asserts the circles of the bottom panel at 1 and the squares below 0.7. In the top panel it asserts that the circles lie below the squares.

??? info "Test details"
    - Reference: hydrostatic balance and mass, integrated over radius from the ground to 1 Pa.
    - Tolerance: relative $10^{-4}$ on the gas mass.
    - Test id: `tests/outgas/test_mass_factor_smoke.py::test_chemistry_holds_the_gas_mass_of_the_shell`
    - Command: `pytest tests/outgas/test_mass_factor_smoke.py -m reference_pinned`
