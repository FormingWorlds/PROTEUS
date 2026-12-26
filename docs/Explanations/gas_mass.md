# Gas mass of an extended atmosphere

This page answers one question: **how much gas lies above the ground at a given surface pressure, and how does PROTEUS use that mass?**

The short answer: an atmosphere is a shell around the planet, not a flat layer. At the same surface pressure, a light and hot shell holds more gas than a flat layer. PROTEUS computes the ratio of the two masses, the **mass factor** $c$, from each column of AGNI, the radiative-convective atmosphere module. With CALLIOPE or dummy outgassing, the outgassing step then uses the mass of the shell. For a fixed mass of gas in the atmosphere, the surface pressure falls by about $c$.

The most extended atmospheres are the exception. Their mass depends on where the shell ends, so the run keeps the flat mass and logs a warning ([Where the shell ends](#where-the-shell-ends)).

## Terms used on this page

- **Flat layer**: a gas layer with one area and one gravity at every height. Its mass is $4\pi R^2 p_s / g$, with the radius of the ground $R$, the surface pressure $p_s$ and the gravity at the ground $g$.
- **Shell**: the gas between the ground and the top of the atmosphere, with the area and the gravity of each height.
- **Mass factor** $c$: the gas mass of the shell over that of a flat layer with the same surface pressure.
- **Scale height**: the height over which the pressure falls by a factor $e$ at a fixed temperature.
- **e-fold**: a change by a factor $e$.
- **Hill radius**: the distance from the planet at which the pull of the star takes over.

## Why a shell holds more gas than a flat layer

**Question.** Why is the flat mass wrong for some atmospheres?

**Short answer.** The surface pressure is the weight of the gas over the area of the ground. High gas weighs less, because gravity falls with height, and it spreads over a larger area. So more gas fits above the same pressure.

Two effects raise the mass, and one lowers it:

- The area of a shell at radius $r$ is $(r/R)^2$ times the area of the ground.
- The gravity of the planet at $r$ is $(R/r)^2$ times that at the ground.
- The gas below a level adds to its gravity. In a heavy, compact atmosphere this lowers the mass that the pressure can hold, and $c$ can fall below 1.

The size of the effect follows the number of scale heights per planet radius, $\lambda = g R \mu / (R_\mathrm{gas} T)$. Here $\mu$ is the mean molar mass, $T$ the temperature and $R_\mathrm{gas}$ the gas constant. For a gas of one temperature and a small gas mass, $c$ is about $1 + 4/\lambda$. For a small gas mass, $c$ does not depend on the surface pressure. A heavy atmosphere pulls on itself, and then $c$ is lower.

Two examples on an Earth, each with one temperature: steam at 1500 K has $\lambda = 90$ and $c = 1.05$. Hydrogen at 1500 K has $\lambda = 10$ and an outer edge that sets its mass ([Where the shell ends](#where-the-shell-ends)).

## How the mass factor follows from a column

**Question.** How does PROTEUS compute $c$?

**Short answer.** It integrates the hydrostatic balance over the pressure of the AGNI column, with the temperature and density that AGNI found.

Take a pressure step $\mathrm{d}p$ at radius $r$. With $M$ the interior mass (`M_int`), $m$ the gas mass below the level and $G$ the gravitational constant, the step holds the gas mass $4\pi r^4\,\mathrm{d}p / (G(M+m))$. Divide by the flat mass and add up all steps of the shell. This gives the first equation. The second gives the radius of each level from the gas density $\rho$:

$$
c = \int \left(\frac{r}{R}\right)^4 \frac{M}{M+m}\,\frac{\mathrm{d}p}{p_s},
\qquad
\mathrm{d}\!\left(\frac{1}{r}\right) = \frac{p}{\rho}\,\frac{\mathrm{d}\ln p}{G\,(M+m)} .
$$

The ratio $p/\rho$ comes from AGNI, so a real gas keeps its real density. Above the top of the column, the gas goes on at the temperature of the top. So $c$ does not depend on the pressure at which the column ends. The rotation of the planet is left out of $c$; it would raise it. The [reference page](../Reference/api/atmos_clim_gas_shell.md#how-the-integral-is-solved) gives the numerical details.

**Oceans.** AGNI can condense part of the water on the ground. That water is a thin layer, so it counts as flat. Only the share of the pressure that the gas carries gets the factor.

## Where the shell ends

**Question.** Where does the atmosphere stop, and does the answer change the mass?

**Short answer.** The shell ends at its outermost bound level or at the Hill radius (`hill_radius`), whichever is lower. For most atmospheres almost no mass lies near that end. For a few it does, and then the mass depends on the choice.

A level is **bound** while its radius is at least 4 scale heights. Where the radius is fewer scale heights than that, each further e-fold of pressure adds more mass than the one before, as long as the gas adds little to the gravity: the volume grows faster than the density falls. A static atmosphere has no end there; the real gas flows away.

The shell ends at the outermost bound level, not at the first level that is not bound. A dense gas near the ground can fail the rule while the lighter gas above it is bound.

### The flag for an extended atmosphere

PROTEUS measures how much the choice matters: the relative change of $c$ for a relative change of the outer radius. The rules are:

- Above 0.01, the column gets the flag `atm_extended`, the run logs a warning, and the outgassing step keeps the flat mass. A gas of one temperature gets the flag below $\lambda \approx 15$.
- The flag goes off only below 0.0025, a quarter of the limit. For a gas of one temperature that is above $\lambda \approx 17$. The flag changes the pressure, and the pressure changes the pull of the gas on itself. The column must therefore stay below 0.0025 at each pressure that the next repeats and rows would get without the flag. With one limit for both directions, the flag could go on and off without end.
- So 2 runs with the same atmosphere can have a different flag: the run that had it before keeps it longer.
- In a run that never uses the mass of the shell (`spherical_mass = false`, atmodeller), the pressure does not follow the flag. The flag is then on above 0.01 and off below.
- With water condensed on the ground, the change is that of the $c$ for gas and water together.
- The column `atm_mass_factor` still records the $c$ of the bound part of a flagged column. It records 1 if no level is bound. It also records 1 if the gas would outweigh the planet by more than a factor 10, because its own pull then holds it far from the planet.

The factor in use does not go smoothly to 1. For a gas of one temperature it is about 1.36 at $\lambda = 17$. When such an atmosphere cools and the flag goes off, the surface pressure falls by about a quarter in one step, at the same gas mass.

## How the outgassing uses the mass factor

**Question.** What changes in a run?

**Short answer.** Wherever the outgassing step turns a pressure into a gas mass or back, it uses $g/c$ in place of $g$.

The mass and the pressure are then tied by

$$
M_\mathrm{gas} = c\,\frac{4\pi R^2 p_s}{g} .
$$

This holds in CALLIOPE, in the dummy outgassing, in the rock vapour step and for the atmosphere above a closed crust ([Volatiles held under a closed crust](lid_seal.md)). The column `gravity` does not change, and the gravity of the structure, of AGNI and of escape stays $g$.

At the start of each outgassing step, PROTEUS moves the pressures of the row onto the new factor and keeps every mass. So an atmosphere that no solve updates, for example over a frozen mantle, also follows $c$.

A lower pressure also dissolves less gas in the melt. The pressure can therefore fall by less than $c$.

### The gas mass fits the column of its own row

Outgassing runs before the atmosphere step ([coupling loop](coupling_loop.md#execution-order-per-iteration)), so it takes $c$ from the AGNI column of the row before. The new column can have another $c$: the planet cools, the atmosphere loses gas, or the flag goes off. When the 2 factors differ by more than 0.4 %, PROTEUS repeats the outgassing and the column in the same row. It stops as soon as they agree, and after 5 repeats at the latest.

A new factor changes the pressure, and the column answers the new pressure: $c$ moves a part of the way back. In runs of 5 planets with 13,000 to 320,000 bar under a flat layer, this part was 9 to 58 % of the change of $\ln c$. Each repeat therefore takes only 0.77 of the change. For any answer between 0 and 60 %, a repeat then leaves at most 23 % of the difference.

- A row that is still more than 0.5 % off gets the flag `atm_mass_unsettled`, and the log has a warning.
- If the column of a repeat does not converge, the row keeps the last column that did.
- Over a frozen mantle or under a closed crust, a repeat only moves the pressures and solves the column again. The gas that these steps move depends on the time step, so they run once per row.

### The start of a run

No column exists at the start, so the start loop, which brings the structure and the gas of the planet into balance, uses $c = 1$. Row 0 then finds the factor of its column. When this factor changes the pressure by more than the tolerance of the start loop (`interior_struct.zalmoxis.equilibrate_tol`), the loop runs once more with it. The interior gets its start temperature on the new structure, and PROTEUS solves row 0 again. So the structure and the melt start under the pressure of the gas that the planet has. A run without the start loop (`interior_struct.zalmoxis.equilibrate_init = false`, or another structure module) does not do this.

### Partial pressures and oxygen at the start

**Initial partial pressures.** With `planet.volatile_mode = "gas_prs"`, the pressures are the input. The gas mass that belongs to them then grows with $c$, and with it the element budgets of the run.

**The oxygen budget at the start.** The start mode takes the oxygen budget from a solve at the offset `outgas.fO2_shift_IW` ([Start at a buffer offset and keep the oxygen](fo2_start.md)). That budget depends on the pressure. During the initialisation stage, PROTEUS makes the seed again each time $c$ changes. After that stage the budget stays. A seed at the reference temperature `planet.elements.O_seed_T` uses the $c$ of the start atmosphere, which is usually hotter and so more extended.

## When the flat mass stays

The factor is 1, the flat layer, in these cases:

- `outgas.spherical_mass = false`;
- `outgas.module = "atmodeller"`: atmodeller has its own flat geometry, so its surface pressure is too high for light and hot gas;
- `atmos_clim.module` is not `"agni"`: JANUS and the dummy module give no factor;
- before the first AGNI column;
- a flagged column ([Where the shell ends](#where-the-shell-ends));
- a planet without an atmosphere.

If an AGNI solve fails, or if the column is transparent, the last factor stays.

**Resume of an older run.** A helpfile without the columns below comes from a run with the flat mass. The resumed run takes the shell mass from its second step on, so the pressure can change, and a warning says so. Set `outgas.spherical_mass = false` to go on with the flat mass.

## Read the factor in the output

The helpfile has 5 columns ([Output format](../Reference/output.md)):

- `atm_mass_factor_used`: the factor in the pressures of this row. Use this one to compare `P_surf` with `M_atm`.
- `atm_mass_factor`: the factor $c$ of the last converged AGNI column. It is 1 before the first column, and with JANUS or the dummy module. It is also written with `spherical_mass = false`.
- `atm_mass_passes`: the number of repeats in this row.
- `atm_mass_unsettled`: 1 when the gas mass of the row is more than 0.5 % off the shell of its column, otherwise 0.
- `atm_extended`: 1 for a column whose mass depends on where it ends ([Where the shell ends](#where-the-shell-ends)), otherwise 0.

When the run takes the shell mass, the 2 factors of a row agree within 0.5 %, unless `atm_mass_unsettled` or `atm_extended` is 1. In the cases of [When the flat mass stays](#when-the-flat-mass-stays), `atm_mass_factor_used` is 1. [Outgas a hydrogen-rich atmosphere](../Tutorials/gas_mass.md) shows both.

**Where this is checked.** [Gas mass of an extended atmosphere](../Validation/atmos_clim/gas_shell.md) compares $c$ with an exact integral, and the gas mass of a chemistry solve with an integral over radius.
