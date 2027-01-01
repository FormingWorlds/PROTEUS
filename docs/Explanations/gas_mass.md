# Gas mass of an extended atmosphere

This page answers one question: **how much gas lies above the ground at a given surface pressure, and how does PROTEUS use that mass?**

The short answer: an atmosphere is a shell around the planet, not a flat layer. At the same surface pressure, a light and hot shell holds more gas than a flat layer. PROTEUS computes the ratio of the two masses, the **mass factor** $c$, from each column of AGNI, the radiative-convective atmosphere module. With CALLIOPE or dummy outgassing, the outgassing step then uses the mass of the shell. For a fixed mass of gas in the atmosphere, the surface pressure is then that of a flat layer divided by $c$.

In the most extended atmospheres the mass depends on where the shell ends. The run then logs a warning and goes on with the mass of the shell ([Where the shell ends](#where-the-shell-ends)).

## Terms used on this page

- **Flat layer**: a gas layer with one area and one gravity at every height. Its mass is $4\pi R^2 p_s / g$, with the radius of the ground $R$ [m], the surface pressure $p_s$ [Pa] and the gravity at the ground $g$ [m s$^{-2}$].
- **Shell**: the gas between the ground and the top of the atmosphere, with the area and the gravity of each height.
- **Mass factor** $c$: the gas mass of the shell over that of a flat layer with the same surface pressure.
- **Scale height**: the height over which the pressure falls by a factor $e$ at a fixed temperature.
- **e-fold**: a change by a factor $e$.
- **Hill radius**: the distance from the planet at which the pull of the star takes over.
- **Sonic radius**: the distance from the planet at which an outflow of one temperature reaches the speed of sound, $r_s = G M / (2 p/\rho)$. There the radius is 2 scale heights. Gas farther out flows away.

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

Take a layer at radius $r$ [m] over which the pressure falls by $\mathrm{d}p$ [Pa]. With $M$ the interior mass (`M_int`) [kg], $m$ the gas mass below the layer [kg] and $G$ the gravitational constant, the layer holds the gas mass $4\pi r^4\,\mathrm{d}p / (G(M+m))$. Divide by the flat mass and add up all layers, from the pressure $p_t$ at the top of the shell to $p_s$. This gives the integral of the first equation. Its last term is the gas beyond the end of the shell, with $m_t$ the gas mass of the shell: the pressure $p_t$ that is left there counts as a flat layer on the ground, under the pull of the planet and the shell ([Where the shell ends](#where-the-shell-ends)). The second equation gives the radius of each level from the gas density $\rho$ [kg m$^{-3}$]:

$$
c = \int_{p_t}^{p_s} \left(\frac{r}{R}\right)^4 \frac{M}{M+m}\,\frac{\mathrm{d}p}{p_s}
+ \frac{p_t}{p_s}\,\frac{M}{M+m_t},
\qquad
\mathrm{d}\!\left(\frac{1}{r}\right) = \frac{p}{\rho}\,\frac{\mathrm{d}\ln p}{G\,(M+m)} .
$$

The ratio $p/\rho$ comes from AGNI, so a real gas keeps its real density. Above the top of the column, the calculation keeps the last value of $p/\rho$, as in a gas of one temperature. The rotation of the planet is left out of $c$; it would raise it. The [reference page](../Reference/api/atmos_clim_gas_shell.md#how-the-integral-is-solved) gives the numerical details.

**Oceans.** AGNI can condense part of the water on the ground. That water is a thin layer, so it counts as flat. Only the share of the pressure that the gas carries gets the factor.

## Where the shell ends

**Question.** Where does the atmosphere stop, and does the answer change the mass?

**Short answer.** The shell ends at the sonic radius or at the Hill radius (`hill_radius`), whichever is lower. For most atmospheres almost no mass lies near that end. For a few it does, and then the mass depends on the choice.

Hydrostatic balance holds as long as the gas does not flow. Beyond the sonic radius an atmosphere streams away, and beyond the Hill radius the star pulls on it.

- **The first sonic radius counts.** A static atmosphere of hot, light gas would get heavier and heavier beyond its sonic radius, until its own weight holds it again. That gas flows away in reality, so the shell does not go on there. The gas inside the shell adds to the pull of the planet, which moves the sonic radius outward. Where the gas is about as heavy as the planet, on ground with fewer than 3 scale heights per radius, this can move it far out in one step. Then $c$ jumps, and some gas masses fit no pressure.
- **Dense gas near the ground.** There $p/\rho$ is high because the gas is hard to compress, and it is no sound speed. The code looks for the sonic radius only above the lowest level that the planet holds.
- **Gas beyond the end.** It still presses on the ground. The pressure that is left at the end counts as a flat layer. When a planet is so hot that the sonic radius reaches the ground, $c$ therefore goes to 1 without a jump.

### The flag for an extended atmosphere

**Question.** When does the mass depend on where the shell ends?

**Short answer.** When much gas lies near the end. PROTEUS marks such a column with `atm_extended = 1` and logs a warning. The flag changes nothing else in the run.

PROTEUS measures how much the gas mass of the shell grows for a relative change of its outer radius. Above 0.01 the column gets the flag. A gas of one temperature gets it below $\lambda \approx 15$. Read the surface pressure of such a row with care: another choice for the end of the shell gives another pressure.

The [reference page](../Reference/api/atmos_clim_gas_shell.md#how-the-flag-is-set) gives the special cases: an ocean on the ground and a column without a shell.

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

**Short answer.** It takes the column of the row before and looks for the pressure at which this column holds the new gas mass. AGNI then starts close to the right pressure. When the new column still needs another factor, PROTEUS repeats the outgassing and the column in the same row.

[Outgassing runs before the atmosphere step](coupling_loop.md#execution-order-per-iteration). The planet cools and the atmosphere loses gas, so each row needs a new pressure.

**The search.** A new pressure also changes $c$. PROTEUS lays the last converged column under a trial pressure and computes $c$ there, without radiative transfer:

- The ground keeps its temperature. So each level keeps its temperature and its share of the surface pressure.
- The density of a gas at a given temperature depends on the pressure. PROTEUS keeps the ratio $p/(\rho T)$ of the column at each pressure. For an ideal gas this ratio is $R_\mathrm{gas}/\mu$.

On pairs of AGNI columns of one planet at pressures that differ by 6 to 60 %, this gives the $c$ of the second column from the first one within 0.2 %. Far below the old ground the density is less certain: 3.5 % at 6 times the pressure. The repeats correct this.

The search starts at the factor in use and goes outward until it passes a pressure at which the gas mass of the row fits. Most columns have one such pressure. Where the end of the shell jumps to another level there can be more, and the run stays at the one next to its last factor. The outgassing then runs again at this pressure, because a new pressure also changes how much gas the melt dissolves. PROTEUS repeats this until the factor changes by less than 0.1 %, up to 8 times, and logs a warning if it does not. Each repeat uses the solves before it to close in on the solution, because the factors can swing around it: a lower pressure can make the gas heavier, and a heavier gas has a smaller $c$.

**When the search fails.** Some gas masses fit no pressure of the column ([Where the shell ends](#where-the-shell-ends)), and the chemistry can have no solution at a pressure of the search. The row then goes back to its first outgassing solve, and the log has a warning. AGNI solves the new column at that pressure, and the repeats below follow. When the chemistry already fails in the first solve of a row, because the last column asks for another factor, PROTEUS solves it again with the factor in use before and makes no search. The run stops only when this solve fails too. While the chemistry keeps failing there, the gas can stay at the old factor for many rows, each with the mark below and a warning.

**The repeats.** The temperatures of the new column differ from those of the last one. When the gas mass of the row then differs from the mass of the shell by more than 0.4 %, PROTEUS repeats the outgassing, now with the new column, and the column, up to 5 times.

- Each repeat starts from the state before the outgassing of this row. So the escape from the atmosphere of a frozen mantle and the leak through a closed crust enter the row once, at the last pressure.
- If the first chemistry solve of a repeat has no solution or its column does not converge, the row keeps the gas and the column from before the repeat, and the repeats end.
- A row that is still more than 0.5 % off gets the mark `atm_mass_unsettled`, and the log has a warning.

**Without a search.** The first row of a run has no column yet, and so has the first row after a resume when no snapshot of the last converged column exists. In these cases a repeat takes a fixed part of the change of $c$ ([reference page](../Reference/api/outgas_mass_factor.md#how-a-row-settles)).

**What the mark means.** In a row with `atm_mass_unsettled = 1`, the surface pressure and the column belong to 2 different gas masses. The outgassing still conserves every element, with the factor `atm_mass_factor_used`. The ratio of this factor to `atm_mass_factor` gives the size of the difference, except in a row whose search failed and whose column did not converge: `atm_mass_factor` then keeps the value of the row before. The next row starts from the factor of the last column, so one marked row does little harm where $c$ changes smoothly. In a row whose own column did not converge (`atm_converged = -1`), the mark compares the gas with the last column that did. It is 1 when the search on that column failed or ended more than 0.5 % off, or when the chemistry failed at the factor of that column. Where there is no column to search on, for example before the first converged column or after a resume without its snapshot, a mark of 0 says nothing. The run does not stop at energy balance in a marked row, because its heat loss belongs to another pressure. A run in which every row has the mark ends at another stop criterion, for example the maximum time. When many rows in succession have the mark, do not use their surface pressure and temperature.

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
- a column so hot that the sonic radius lies in the ground;
- a planet without an atmosphere.

If an AGNI solve fails, or if the column is transparent, the last factor stays.

**Resume of an older run.** A helpfile without the columns below comes from a run with the flat mass. The first outgassing solve after the resume still takes the factor 1. The search then moves the pressure to the shell of the last column in the same step, and a warning says so. Set `outgas.spherical_mass = false` to go on with the flat mass.

## Read the factor in the output

**Question.** Which column gives the gas mass of a row?

**Short answer.** Use `atm_mass_factor_used` with `P_surf`: the gas mass is $M_\mathrm{gas} = 4\pi R^2 c\,p_s/g$, with this column as $c$. The column `atm_mass_factor` describes the shell that AGNI found.

The [output reference](../Reference/output.md#atmospheric-composition-from-outgassing) defines all 5 columns of this page. The 2 factors differ by at most 0.5 % when the run takes the mass of the shell and `atm_mass_unsettled` is 0. In the cases of [When the flat mass stays](#when-the-flat-mass-stays) they can differ, because PROTEUS also writes `atm_mass_factor` in a run with `spherical_mass = false`. Such a run logs a warning once when its column holds more than 1.1 times the gas mass of the element budget. [Outgas a hydrogen-rich atmosphere](../Tutorials/gas_mass.md) shows both.

**Where this is checked.** [Gas mass of an extended atmosphere](../Validation/atmos_clim/gas_shell.md) compares $c$ with an exact integral, and the gas mass of a chemistry solve with an integral over radius.
