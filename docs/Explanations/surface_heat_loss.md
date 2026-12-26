# Heat loss of the mantle during a step

The atmosphere is solved once per step, but the surface of the mantle can cool during the step. Which heat loss does the mantle then get?

**Short answer.** By default the mantle keeps the heat loss of the last atmosphere solve over the whole step. In a long step the surface can then cool past its balance, warm past it in the next step, and swing. With `interior_energetics.surface_flux_law = "follow"` the heat loss follows the temperature of the surface inside the step, along the slope that the AGNI column gives. The swing is then gone, and the atmosphere is still solved only once per step.

## Why does a held heat loss swing?

Think of the part of the mantle that cools with the surface as one layer. It has the heat capacity $C$ per surface area \[J m$^{-2}$ K$^{-1}$\]. Its heat loss rises by $\lambda$ \[W m$^{-2}$ K$^{-1}$\] when it is 1 K hotter. After a disturbance it returns to its balance in about the response time

$$\tau = \frac{C}{\lambda}.$$

A layer with $C$ = 10$^{11}$ J m$^{-2}$ K$^{-1}$, which is about 25 km of silicate melt, under an atmosphere with $\lambda$ = 10 W m$^{-2}$ K$^{-1}$ needs about 300 yr. A step of 4000 yr is 13 times longer.

With a held loss, a step of length $\Delta t$ multiplies the distance from the balance by $1 - \Delta t/\tau$:

- For a step shorter than $\tau$ the layer comes closer to its balance.
- For a step between 1 and 2 times $\tau$ it ends on the other side of the balance.
- For a longer step it ends on the other side and farther away than before. The swing grows until something else stops it.

In a run this shows as an `F_atm` that jumps up and down from row to row, a `T_surf` that does the same, and rows in which the mantle takes up heat (`F_int` below 0).

There is a second error, also without a swing. A mantle that cools far from its balance loses less and less heat. The held loss keeps the value of the start of the step, so the mantle cools too fast.

## The heat loss that follows the surface

With `"follow"`, Aragog uses at each moment $t$ of the step

$$F(t) = F_\mathrm{atm} + s\,\bigl(T(t) - T_\mathrm{ref}\bigr).$$

- $F_\mathrm{atm}$ is the net flux of the last atmosphere solve \[W m$^{-2}$\], the helpfile column `F_atm`.
- $s$ is the slope, `F_atm_slope` \[W m$^{-2}$ K$^{-1}$\].
- $T_\mathrm{ref}$ is the magma temperature of this solve, `F_atm_T_magma` \[K\].
- $T(t)$ is the temperature at the top of the mantle at the time $t$.

Weather models use the same idea. Their radiation code is too slow to run at every step, so Hogan & Bozzo (2015)[^cite-hoganbozzo2015] store the derivative of the radiation flux with the surface flux, and correct the flux at the steps in between.

With the right slope, a step multiplies the distance from the balance by $e^{-\Delta t/\tau}$. This is the exact law of the layer, so the layer comes close to its balance in 1 long step and does not pass it. The [Aragog documentation](https://proteus-framework.org/aragog/Explanations/surface_flux_slope.html) shows what a slope that is too small or too large does.

## Where does the slope come from?

The slope answers one question: how much does the net flux change when the magma is 1 K hotter and the gas stays the same?

AGNI finds the temperatures of the column with Newton's method. This method uses the matrix $J$ of the derivatives of all flux differences between the layers. PROTEUS computes this matrix again at the solution. The magma temperature is only in the last equation, which says that the net flux $F$ equals the flux through the conducting [surface layer](surface_layer.md):

$$F - G\,(T_\mathrm{magma} - T_\mathrm{surf}) = 0, \qquad G = \frac{k}{d},$$

with the conductivity $k$ \[W m$^{-1}$ K$^{-1}$\] and the thickness $d$ \[m\] of the layer. One linear equation then gives the slope,

$$s = G\,\bigl(1 - G\,(J^{-1})_{nn}\bigr),$$

where $(J^{-1})_{nn}$ is the last diagonal entry of the inverse matrix. The slope lies between 0 and $G$.

| Case | Slope |
|---|---|
| Atmosphere column with a solution | From the matrix, as above |
| Layer thickness from convection (`surface_d = "convection"`) | A larger loss makes this layer thinner, $F \propto (T_\mathrm{magma} - T_\mathrm{surf})^{4/3}$, so its conductance counts as $\frac{4}{3} G$ |
| No gas on the planet | $4 F_\mathrm{olr}/T_\mathrm{surf}$ in series with the layer: the black body, which is exact here |
| Column without a solution | The slope of the row before |

A slope from a black body is wrong under a thick atmosphere. A steam atmosphere at its radiation limit loses the same heat at each surface temperature, so its slope is near 0. A black body would hold back a part of the heat in each long step.

## What changes in the rows of a run?

- **`F_atm`** is still the flux of the atmosphere at the `T_magma` of the row.
- **`F_int`** is the mean heat loss over the step. The heat that left the mantle in the step is `F_int` times the area and the length of the step. Near the balance `F_atm` and `F_int` differ, because the loss changes during the step.
- **`F_atm_slope` and `F_atm_T_magma`** hold the line for the next step. Both are 0 with the held loss, and a resumed run reads them from the helpfile.
- **A rejected atmosphere solve** [takes the fluxes of the last good solve](coupling_loop.md#fluxes-from-a-column-that-cannot-set-the-energy-balance). It then also takes the slope and the reference temperature of that solve, so the 3 numbers always belong together.

PROTEUS checks the booked heat in each step. It sums the line above over the internal steps of the solver, with the temperatures that the solver reports, and compares the mean with `F_int`. A difference of more than 0.1 % of the change of the flux in the step stops the run.

### Which parts of the time step change?

- **The end of a step.** The flux of a real atmosphere is a curve, and the line is good only for a limited change. Aragog ends the step when the top of the mantle has changed by 100 K. For a black body at 2000 K the line then misses 0.5 % of the heat.
- **The next step.** The [adaptive method](coupling_loop.md#time-stepping) lengthens the step only when `F_atm` changes little. Near the balance `F_atm` is close to 0, and a harmless change of 0.1 K then looks large. With `"follow"` a change of `F_atm` that belongs to less than 1 K does not shorten the step.
- **The stop at energy balance** and the estimate of the time to solidification compare `F_int`, and not `F_atm`, with the heat sources.

## Limits

- **The gas stays the same inside a step.** A colder mantle holds other amounts of gas. The slope does not contain this answer. The atmosphere solve of the next row takes it into account.
- **A new structure of the planet** changes `F_atm` between 2 steps, and the line does not contain this either. The step after the new structure is short again. A step of 4000 yr that ends with a new structure still misses the short peak of the heat loss behind it. In a coupled run at 33 % melt this made 1 melt fraction 900 yr late, 0.4 % of the time since the start.
- **Escape heat** is not part of the slope.
- **A held loss in place of the line** needs steps shorter than the response time of the top layer. A thin molten layer on top of a mush answers in about 10 yr. In a run with such a layer, steps of 50 yr still swung and steps of 10 yr did not (`params.dt.maximum`).

`"follow"` needs these settings, and a config with others does not load:

- `interior_energetics.module = "aragog"` with `aragog.solver_method = "cvode"`, `surface_bc_mode = "flux"` and `aragog.lid_mush_base = false`,
- `aragog.core_bc` = `"quasi_steady"`, `"energy_balance"` or `"core_module"`,
- `atmos_clim.module = "agni"` with `surf_state = "skin"`, and `surface_d` a number or `"convection"`,
- `planet.prevent_warming = false`.

[^cite-hoganbozzo2015]: R. J. Hogan, A. Bozzo, *[Mitigating errors in surface temperature forecasts using approximate radiation updates](https://doi.org/10.1002/2015MS000455)*, Journal of Advances in Modeling Earth Systems, 7, 836-853, 2015.
