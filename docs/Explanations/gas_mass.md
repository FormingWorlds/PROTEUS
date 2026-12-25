# Gas mass of an extended atmosphere

This page answers one question: **how much gas lies above the ground at a given surface pressure, and how does PROTEUS use that mass?**

The short answer: an atmosphere is a shell around the planet, not a flat layer. At the same surface pressure, a light and hot shell holds more gas than a flat layer. PROTEUS computes the ratio of the two masses, the **mass factor** $c$, from each AGNI column. The outgassing step then uses the mass of the shell, so the surface pressure of a given amount of gas falls by about $c$.

## Terms used on this page

- **Flat layer**: a gas layer with one area and one gravity at every height. Its mass is $4\pi R^2 p_s / g$.
- **Shell**: the gas between the ground and the top of the atmosphere, with the area and the gravity of each height.
- **Mass factor** $c$: the gas mass of the shell over that of a flat layer with the same surface pressure.
- **Scale height**: the height over which the pressure falls by a factor $e$ at a fixed temperature.
- **Hill radius**: the distance from the planet at which the pull of the star takes over.

## Why a shell holds more gas than a flat layer

**Question.** Why is the flat mass wrong for some atmospheres?

**Short answer.** The surface pressure is the weight of the gas over the area of the ground. High gas weighs less, because gravity falls with height, and it spreads over a larger area. So more gas fits above the same pressure.

Two effects raise the mass, and one lowers it:

- The area of a shell at radius $r$ is $(r/R)^2$ times the area of the ground, with $R$ the radius of the ground.
- The gravity at $r$ is $(R/r)^2$ times that at the ground.
- The gas below a level adds to its gravity. In a heavy, compact atmosphere this lowers the mass that the pressure can hold, and $c$ can fall below 1.

The size of the effect follows the number of scale heights per planet radius, $\lambda = g R \mu / (R_\mathrm{gas} T)$. Here $g$ is the gravity at the ground, $\mu$ the mean molar mass, $T$ the temperature and $R_\mathrm{gas}$ the gas constant. For a gas of one temperature and a small gas mass, $c$ is about $1 + 4/\lambda$. The effect does not depend on the surface pressure: a thin, hot and light gas has the same $c$ as a thick one.

Two examples on an Earth, each with one temperature: steam at 1500 K has $\lambda = 90$ and $c = 1.05$. Hydrogen at 1500 K has $\lambda = 10$ and an outer edge that sets its mass ([Where the shell ends](#where-the-shell-ends)).

## How the mass factor follows from a column

**Question.** How does PROTEUS compute $c$?

**Short answer.** It integrates the hydrostatic balance over the pressure of the AGNI column, with the temperature and density that AGNI found.

A pressure step $\mathrm{d}p$ at radius $r$ holds the gas mass $4\pi r^4\,\mathrm{d}p / (G(M+m))$. Divided by the flat mass, this gives

$$
c = \int \left(\frac{r}{R}\right)^4 \frac{M}{M+m}\,\frac{\mathrm{d}p}{p_s},
\qquad
\mathrm{d}\!\left(\frac{1}{r}\right) = \frac{p}{\rho}\,\frac{\mathrm{d}\ln p}{G\,(M+m)} .
$$

$M$ is the interior mass (`M_int`), $m$ the gas mass below the level, $p_s$ the surface pressure, $\rho$ the gas density and $G$ the gravitational constant. The ratio $p/\rho$ comes from AGNI, so a real gas keeps its real density. Above the top of the column, the gas goes on at the temperature of the top. So $c$ does not depend on the pressure at which the column ends.

The integral does not use the gravity and the layer masses that AGNI stores. Those hold the rotation of the planet, and AGNI keeps their gravity above a lower limit where a layer is not bound.

**Oceans.** AGNI can condense part of the water on the ground. That water is a thin layer, so it counts as flat. Only the share of the pressure that the gas carries gets the factor.

## Where the shell ends

**Question.** Where does the atmosphere stop, and does the answer change the mass?

**Short answer.** The shell ends at its outermost bound level or at the Hill radius (`hill_radius`), whichever is lower. For most atmospheres almost no mass lies there. For a few it does, and then the mass depends on the choice.

A level is **bound** while its radius is at least 4 scale heights. Above that, each further e-fold of pressure adds more mass than the one before, because the volume grows faster than the density falls. A static atmosphere has no end there; the real gas flows away. The outermost level counts, because a dense gas near the ground can have a large scale height under gas that is bound.

PROTEUS measures how much the choice matters: the relative change of $c$ for a relative change of the outer radius. If it is above 0.01, the column gets the flag `atm_extended` and the run logs a warning. A gas of one temperature gets the flag below $\lambda \approx 15$.

A flagged column keeps the flat mass in the outgassing step. The column `atm_mass_factor` still records the $c$ of the bound part. If no level is bound, it records 1.

## How the outgassing uses the mass factor

**Question.** What changes in a run?

**Short answer.** Wherever the outgassing step turns a pressure into a gas mass or back, it uses $g/c$ in place of $g$.

The mass and the pressure are then tied by

$$
M_\mathrm{gas} = c\,\frac{4\pi R^2 p_s}{g} .
$$

This holds in CALLIOPE, in the dummy outgassing, in the rock vapour step and for the atmosphere above a closed crust ([Volatiles held under a closed crust](lid_seal.md)). The column `gravity` does not change, and the gravity of the structure, of AGNI and of escape stays $g$.

The factor comes from the AGNI column of the row before, because outgassing runs before the atmosphere step ([coupling loop](coupling_loop.md#execution-order-per-iteration)). The pressure therefore follows $c$ one row late. The first row has no column and uses $c = 1$.

At the start of each outgassing step, PROTEUS moves the pressures of the row onto the new factor and keeps every mass. So an atmosphere that no solve updates, for example over a frozen mantle, also follows $c$.

A lower pressure also dissolves less gas in the melt. The pressure can therefore fall by less than $c$.

**The oxygen budget at the start.** The start mode sets the oxygen budget so that the run starts at `outgas.fO2_shift_IW` ([Start at a buffer offset and keep the oxygen](fo2_start.md)). That budget depends on the pressure. During the initialisation stage, PROTEUS makes the seed again each time $c$ changes. After that stage the budget stays.

## When the flat mass stays

The factor is 1, the flat layer, in these cases:

- `outgas.spherical_mass = false`;
- `outgas.module = "atmodeller"`: atmodeller has its own flat geometry, so its surface pressure is too high for light and hot gas;
- `atmos_clim.module` is not `"agni"`: JANUS and the dummy module give no factor;
- before the first AGNI column, and on a resume from a helpfile without the columns;
- a flagged column ([Where the shell ends](#where-the-shell-ends));
- a planet without an atmosphere.

If an AGNI solve fails, or if the column is transparent, the last factor stays. The rotation of the planet is left out of $c$; it would raise it.

## Read the factor in the output

The helpfile has 3 columns ([Output format](../Reference/output.md)):

- `atm_mass_factor`: the factor $c$ of the last converged AGNI column. It is also written with `spherical_mass = false`.
- `atm_extended`: 1 for a column whose mass depends on where it ends, otherwise 0.
- `atm_mass_factor_used`: the factor that the outgassing step of this row used.

In a settled run, `atm_mass_factor_used` of a row equals `atm_mass_factor` of the row before. [Outgas a hydrogen-rich atmosphere](../Tutorials/gas_mass.md) shows both.

**Where this is checked.** [Gas mass of an extended atmosphere](../Validation/atmos_clim/gas_shell.md) compares $c$ with an exact integral, and the gas mass of a chemistry solve with an integral over radius.
