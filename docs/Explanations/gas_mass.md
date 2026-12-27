# Gas mass of an extended atmosphere

This page answers one question: **how much gas lies above the ground at a given surface pressure, and how does PROTEUS use that mass?**

The short answer: an atmosphere is a shell around the planet, not a flat layer. At the same surface pressure, a light and hot shell holds more gas than a flat layer. PROTEUS computes the ratio of the two masses, the **mass factor** $c$, from each column of AGNI, the radiative-convective atmosphere module. With CALLIOPE or dummy outgassing, the outgassing step then uses the mass of the shell. For a fixed mass of gas in the atmosphere, the surface pressure is then that of a flat layer divided by $c$.

The most extended atmospheres are the exception. Their mass depends on where the shell ends, so the run keeps the flat mass and logs a warning ([Where the shell ends](#where-the-shell-ends)).

## Terms used on this page

- **Flat layer**: a gas layer with one area and one gravity at every height. Its mass is $4\pi R^2 p_s / g$, with the radius of the ground $R$ [m], the surface pressure $p_s$ [Pa] and the gravity at the ground $g$ [m s$^{-2}$].
- **Shell**: the gas between the ground and the top of the atmosphere, with the area and the gravity of each height.
- **Mass factor** $c$: the gas mass of the shell over that of a flat layer with the same surface pressure.
- **Scale height**: the height over which the pressure falls by a factor $e$ at a fixed temperature.
- **e-fold**: a change by a factor $e$.
- **Hill radius**: the distance from the planet at which the pull of the star takes over.

## Why a shell holds more gas than a flat layer

**Question.** Why is the flat mass wrong for some atmospheres?

**Short answer.** Each gas layer adds its weight over its own area to the pressure below it. High gas has a lower weight, because gravity falls with height, and a larger area. So more gas fits above the same surface pressure.

Two effects raise the mass, and one lowers it:

- The area of a shell at radius $r$ is $(r/R)^2$ times the area of the ground.
- The gravity of the planet at $r$ is $(R/r)^2$ times that at the ground.
- The gas below a level adds to its gravity. In a heavy, compact atmosphere this lowers the mass that the pressure can hold, and $c$ can fall below 1.

The size of the effect follows the number of scale heights per planet radius, $\lambda = g R \mu / (R_\mathrm{gas} T)$. Here $\mu$ is the mean molar mass [kg mol$^{-1}$], $T$ the temperature [K] and $R_\mathrm{gas}$ the gas constant. For a gas of one temperature, a small gas mass and a large $\lambda$, $c$ is about $1 + 4/\lambda$ and does not depend on the surface pressure. A heavy atmosphere pulls on itself, and then $c$ is lower.

Two examples on an Earth, each with one temperature: steam at 1500 K has $\lambda = 90$ and $c = 1.05$. Hydrogen at 1500 K has $\lambda = 10$ and an outer edge that sets its mass ([Where the shell ends](#where-the-shell-ends)).

## How the mass factor follows from a column

**Question.** How does PROTEUS compute $c$?

**Short answer.** It integrates the hydrostatic balance over the pressure of the AGNI column, with the temperature and density that AGNI found.

Take a layer at radius $r$ [m] over which the pressure falls by $\mathrm{d}p$ [Pa]. With $M$ the interior mass (`M_int`) [kg], $m$ the gas mass below the layer [kg] and $G$ the gravitational constant, the layer holds the gas mass $4\pi r^4\,\mathrm{d}p / (G(M+m))$. Divide by the flat mass and add up all layers, from the pressure $p_t$ at the top of the shell to $p_s$. This gives the first equation. The second gives the radius of each level from the gas density $\rho$ [kg m$^{-3}$]:

$$
c = \int_{p_t}^{p_s} \left(\frac{r}{R}\right)^4 \frac{M}{M+m}\,\frac{\mathrm{d}p}{p_s},
\qquad
\mathrm{d}\!\left(\frac{1}{r}\right) = \frac{p}{\rho}\,\frac{\mathrm{d}\ln p}{G\,(M+m)} .
$$

The ratio $p/\rho$ comes from AGNI, so a real gas keeps its real density. Above the top of the column, the calculation keeps the last value of $p/\rho$, as in a gas of one temperature. The rotation of the planet is left out of $c$; it would raise it. The [reference page](../Reference/api/atmos_clim_gas_shell.md#how-the-integral-is-solved) gives the numerical details.

**Oceans.** AGNI can condense part of the water on the ground. That water is a thin layer, so it counts as flat. Only the share of the pressure that the gas carries gets the factor.

## Where the shell ends

**Question.** Where does the atmosphere stop, and does the answer change the mass?

**Short answer.** The shell ends at its outermost bound level or at the Hill radius (`hill_radius`), whichever is lower. For most atmospheres almost no mass lies near that end. For a few it does, and then the mass depends on the choice.

A level is **bound** while its radius is at least 4 scale heights. Where the radius is fewer scale heights than that, each further e-fold of pressure adds more mass than the one before, as long as the gas adds little to the gravity: the volume grows faster than the density falls. A static atmosphere has no end there; the real gas flows away.

The shell ends at the outermost bound level, not at the first level that is not bound. A dense gas near the ground can fail the rule while the lighter gas above it is bound.

### The flag for an extended atmosphere

**Question.** Why can the surface pressure of a cooling atmosphere fall in one step?

**Short answer.** The run uses the flat mass while the mass of the shell depends too much on its outer radius. When the atmosphere is cool enough, the run goes over to the mass of the shell.

PROTEUS measures this dependence: the relative change of $c$ for a relative change of the outer radius.

- Above 0.01, the column gets the flag `atm_extended`, the run logs a warning, and the outgassing step takes the flat mass. A gas of one temperature gets the flag below $\lambda \approx 15$.
- The flag goes off only below 0.0025, a quarter of the limit, and only if it also stays below at the pressures that follow without the flag. For a gas of one temperature that is above $\lambda \approx 17$. With one limit for both directions, the flag could go on and off without end.
- So 2 runs with the same atmosphere can have a different flag: the run that had it before keeps it longer.
- In a run that never uses the mass of the shell (`spherical_mass = false`, atmodeller), the flag is on above 0.01 and off below.

The change of the factor is a step. For a gas of one temperature, $c$ is about 1.36 at $\lambda = 17$. When such an atmosphere cools and the flag goes off, the surface pressure falls by about a quarter at the same gas mass. In coupled runs of 3 planets it fell by 22 to 55 % in this step, the escaped gas included.

The [reference page](../Reference/api/atmos_clim_gas_shell.md#how-the-flag-is-set) gives the special cases: an ocean on the ground, a column without a bound level, and a gas heavier than the planet.

### What a flagged row can tell you

**Question.** How wrong is the flat mass in a row with the flag, and what else does the flag touch?

**Short answer.** In the strongest case the surface pressure is 3 to 4 times too high, but that atmosphere flows away within years to centuries. Its transit radius is then a limit of AGNI and not a property of the gas.

The strongest case is a hot ground under a light gas on a planet that holds it weakly: the radius of the ground is then fewer than 4 scale heights, no level is bound, and no static shell exists.

- **Surface pressure:** for the size of the error, take a shell that ends at 2 scale heights per radius, the sonic point of a wind with the temperature of that level. On 2 such planets this shell gives a start pressure 3.2 and 4.3 times lower than the flat layer.
- **Time:** on 3 such planets, the escape at the start removes the gas by a factor $e$ in 1.5 to 56 yr, while the melt needs more than $10^5$ yr under this gas to fall to 80 %. In 4 coupled runs of 2 of them, with and without Rayleigh scattering, the flag went off after 70 to 610 yr. Less than 1 % of the hydrogen was left.
- **Transit radius:** do not use `R_obs` and `rho_obs` of a flagged row. In the strongest case hydrostatic balance puts the level at the observed pressure at an infinite radius. AGNI prevents this with a limit: a level rises by at most 1 Earth radius above the one below it, and by far less outside the Hill radius. Both columns then follow from the limit.
- **Escape rate:** the flow starts at such a level too. Without the limit it would be 1.0 to 2.2 times faster at the start on these 3 planets.

The limit does not change the mass factor, which has its own radii.

## How the outgassing uses the mass factor

**Question.** What changes in a run?

**Short answer.** Wherever the outgassing step turns a pressure into a gas mass or back, it uses $g/c$ in place of $g$. This is the default, `outgas.spherical_mass = true`.

The mass and the pressure are then tied by

$$
M_\mathrm{gas} = c\,\frac{4\pi R^2 p_s}{g} .
$$

This holds in CALLIOPE, in the dummy outgassing, in the rock vapour step and for the atmosphere above a closed crust ([Volatiles held under a closed crust](lid_seal.md)). The column `gravity` does not change, and the gravity of the structure, of AGNI and of escape stays $g$.

Before each outgassing solve, PROTEUS keeps the gas masses of the row and sets the pressures that belong to them, with the present factor, gravity and radius. So an atmosphere that no solve updates, for example over a frozen mantle, also keeps its mass when $c$ or the planet changes.

A lower pressure also dissolves less gas in the melt. The pressure therefore falls by less than the factor $c$.

### The gas mass fits the column of its own row

**Question.** How can the outgassing use a column that AGNI solves later in the same step?

**Short answer.** It starts with the column of the row before. When the new column needs another factor, PROTEUS repeats the outgassing and the column in the same row.

[Outgassing runs before the atmosphere step](coupling_loop.md#execution-order-per-iteration). The planet cools, the atmosphere loses gas, or the flag goes off, and the new column has another $c$. When the gas mass of the row differs from the mass of the shell by more than 0.4 %, PROTEUS repeats both steps, up to 5 times. Each repeat takes a part of the change, because the column also answers the new pressure ([reference page](../Reference/api/outgas_mass_factor.md#how-a-row-settles)).

- Each repeat starts from the state before the outgassing of this row. So the escape from the atmosphere of a frozen mantle and the leak through a closed crust enter the row once, at the last pressure.
- If the column of a repeat does not converge, the row keeps the last column that did, and the repeats end.
- If a repeat puts the flag `atm_extended` on, the flag stays on until the end of the row, and the row takes the flat mass. This holds also when the column at the flat pressure would not need the flag.
- A row that is still more than 0.5 % off gets the mark `atm_mass_unsettled`, and the log has a warning.

**When 5 repeats are enough.** This depends on how fast $c$ changes with the pressure, $k = \mathrm{d}\ln c / \mathrm{d}\ln p_s$. At a fixed gas mass, a repeat leaves the share $0.23 - 0.77k$ of the difference. For $k = 0$ that is 23 %, and 5 repeats leave less than 0.1 %. When the first column of the row is a factor of 1.4 off, 5 repeats settle the row for $k$ from about -0.25 to 0.85. A smaller difference settles in a wider range.

**What the mark means.** In a row with `atm_mass_unsettled = 1`, the surface pressure and the column belong to 2 different gas masses. The outgassing still conserves every element, with the factor `atm_mass_factor_used`. The ratio of this factor to `atm_mass_factor` gives the size of the difference; for a flagged column, compare it with 1. The next row starts from the factor of the last column, so one marked row does little harm. The run does not stop at energy balance in a marked row, because its heat loss belongs to another pressure. When many rows in succession have the mark, do not use their surface pressure and temperature.

### The start of a run

No column exists at the start, so the start loop, which brings the structure and the gas of the planet into balance, uses $c = 1$. Row 0 then finds the factor of its column. When this factor changes the pressure by more than the tolerance of the start loop (`interior_struct.zalmoxis.equilibrate_tol`), the loop runs once more with it. The interior gets its start temperature on the new structure, and PROTEUS solves row 0 again from the start time of the run. So the structure and the melt start under the pressure of the gas that the planet has. When a giant impact falls in row 0, the run keeps its first start, and the log has a warning. The same holds when the first column of row 0, or the first repeat after it, does not converge: the gas then takes the factor in a later row, and that row goes on from the structure of the row before it. A run without the start loop (`interior_struct.zalmoxis.equilibrate_init = false`, or another structure module) does not do this.

### Partial pressures and oxygen at the start

**Initial partial pressures.** With `planet.volatile_mode = "gas_prs"`, the pressures are the input. The gas mass that belongs to them then grows with $c$, and with it the element budgets of the run.

**The oxygen budget at the start.** The start mode takes the oxygen budget from a solve at the offset `outgas.fO2_shift_IW` ([Start at a buffer offset and keep the oxygen](fo2_start.md)). That budget depends on the pressure. During the initialisation stage, PROTEUS makes the seed again each time $c$ changes. After that stage the budget stays. A seed at the reference temperature `planet.elements.O_seed_T` uses the $c$ of the start atmosphere, which is usually hotter and so more extended.

## When the flat mass stays

**Question.** When does a run take the flat mass?

**Short answer.** The factor that the outgassing takes is 1 in these cases:

- `outgas.spherical_mass = false` (the default is `true`);
- `outgas.module = "atmodeller"`: atmodeller has its own flat geometry, so its surface pressure is too high for light and hot gas;
- `atmos_clim.module` is not `"agni"`: JANUS and the dummy module give no factor;
- before the first AGNI column;
- a flagged column ([Where the shell ends](#where-the-shell-ends));
- a planet without an atmosphere.

If an AGNI solve fails, or if the column is transparent, the last factor stays.

**Resume of an older run.** A helpfile without the columns below comes from a run with the flat mass. The first outgassing solve after the resume still takes the factor 1. The first AGNI column can then change the pressure in the same step, and a warning says so. Set `outgas.spherical_mass = false` to go on with the flat mass.

## Read the factor in the output

**Question.** Which column gives the gas mass of a row?

**Short answer.** Use `atm_mass_factor_used` with `P_surf`: the gas mass is $M_\mathrm{gas} = 4\pi R^2 c\,p_s/g$, with this column as $c$. The column `atm_mass_factor` describes the shell that AGNI found.

The [output reference](../Reference/output.md#atmospheric-composition-from-outgassing) defines all 5 columns of this page. The 2 factors differ by at most 0.5 % when the run takes the mass of the shell and neither `atm_extended` nor `atm_mass_unsettled` is 1. In the cases of [When the flat mass stays](#when-the-flat-mass-stays) they can differ, because PROTEUS also writes `atm_mass_factor` in a run with `spherical_mass = false`. [Outgas a hydrogen-rich atmosphere](../Tutorials/gas_mass.md) shows both.

**Where this is checked.** [Gas mass of an extended atmosphere](../Validation/atmos_clim/gas_shell.md) compares $c$ with an exact integral, and the gas mass of a chemistry solve with an integral over radius.
