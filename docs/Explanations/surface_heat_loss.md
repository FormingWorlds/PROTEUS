# Heat loss of the mantle during a step

PROTEUS advances a planet in time steps. In each step the atmosphere model AGNI gives one heat loss for the planet. The interior model Aragog then cools the mantle. But the mantle cools during the step, so its heat loss should change too. Which heat loss does the mantle get inside a step? In long steps a wrong answer makes the temperatures swing from one step to the next.

**Short answer.** By default the mantle keeps the heat loss of the last atmosphere solve over the whole step, so it can swing in long steps. With `interior_energetics.surface_flux_law = "follow"` the heat loss follows the magma temperature inside the step, along a slope from the AGNI column. This removes the swing, and it needs no atmosphere solves inside the step.

The [tutorial](../Tutorials/surface_heat_loss_steps.md) shows both on the same planet.

This page uses 7 terms:

- **Magma temperature** $T_\mathrm{magma}$ [K]: the temperature at the top of the mantle.
- **Surface temperature** $T_\mathrm{surf}$ [K]: the temperature on top of the thin conducting [surface layer](surface_layer.md), which lies on the magma.
- **Heat loss** $F$ [W m$^{-2}$]: the heat that leaves the top of the mantle per square metre and second. AGNI finds it as the net flux of the atmosphere, in the column `F_atm`.
- **Held loss**: the choice `surface_flux_law = "held"`, which keeps one heat loss over the whole step.
- **Slope** $s$ [W m$^{-2}$ K$^{-1}$]: how much the heat loss rises when the magma is 1 K hotter.
- **Balance**: the state in which the mantle loses as much heat as it gets from tides and radioactive decay.
- **Row**: one line of the output table (the helpfile), written once per step.

## Why does a held heat loss swing?

Think of the part of the mantle that cools with the surface as one store of heat. It has the heat capacity $C$ per surface area [J m$^{-2}$ K$^{-1}$]. After a disturbance it returns to its balance in about the response time

$$\tau = \frac{C}{s}.$$

For example, take $C$ = 10$^{11}$ J m$^{-2}$ K$^{-1}$, which is about 25 km of silicate melt. Under an atmosphere with $s$ = 10 W m$^{-2}$ K$^{-1}$ it needs about 300 yr. A step of 4000 yr is 13 times longer.

With a held loss, a step of length $\Delta t$ multiplies the distance from the balance by $1 - \Delta t/\tau$:

- A step shorter than $\tau$ brings the mantle closer to its balance.
- A step between $\tau$ and $2\tau$ ends on the other side of the balance.
- A step longer than $2\tau$ ends on the other side and farther away than before. The swing grows until something else stops it.

In a run, `F_atm` and `T_surf` jump up and down from row to row. In some rows the mantle takes up heat (`F_int` below 0).

A held loss has a second error, also without a swing. A mantle that cools far from its balance loses less and less heat. The held loss keeps its first value, so the mantle cools too fast.

## The heat loss that follows the magma temperature

With `"follow"`, Aragog uses at each time $t$ inside the step

$$F(t) = F_\mathrm{atm} + s\,\bigl(T(t) - T_\mathrm{ref}\bigr).$$

- $F_\mathrm{atm}$ is the net flux of the atmosphere solve [W m$^{-2}$], the column `F_atm`.
- $s$ is the slope, the column `F_atm_slope`.
- $T_\mathrm{ref}$ is the magma temperature of that solve [K], the column `F_atm_T_magma`.
- $T(t)$ is the magma temperature at the time $t$.

With the right slope, a step multiplies the distance from the balance by $e^{-\Delta t/\tau}$. This is the exact law of the heat store. The mantle comes close to its balance in 1 long step and does not pass it. The [Aragog documentation](https://proteus-framework.org/aragog/Explanations/surface_flux_slope.html) shows what a slope that is too small or too large does.

`"follow"` needs Aragog with its CVODE solver, and AGNI. [Stabilising simulations](../How-to/stabilise_run.md#the-surface-temperature-swings-from-row-to-row) lists all the settings.

Weather models use the same idea, because their radiation code is too slow to run at every step. Hogan & Bozzo (2015)[^cite-hoganbozzo2015] keep how the thermal flux changes with the flux at the surface, and correct the flux at the steps in between.

## Where does the slope come from?

How much does the net flux change when the magma is 1 K hotter and the gas stays the same?

AGNI finds the temperatures of the atmosphere column, including $T_\mathrm{surf}$, with Newton's method. It has one equation for each temperature: a difference of fluxes that must be zero. The method uses the matrix $J$ of the derivatives of these differences with respect to the temperatures. PROTEUS computes $J$ again at the solution.

The magma temperature appears only in the last equation. It says that the net flux $F$ equals the flux through the surface layer:

$$F - G\,(T_\mathrm{magma} - T_\mathrm{surf}) = 0, \qquad G = \frac{k}{d}.$$

Here $k$ is the conductivity [W m$^{-1}$ K$^{-1}$] and $d$ the thickness [m] of the layer. $T_\mathrm{surf}$ rises by $G\,(J^{-1})_{nn}$ kelvin when the magma is 1 K hotter. $(J^{-1})_{nn}$ is the last diagonal entry of the inverse matrix. The slope is then

$$s = G\,\bigl(1 - G\,(J^{-1})_{nn}\bigr).$$

At a fixed layer thickness the slope lies between 0 and $G$. With a layer from convection and a constant viscosity of the melt it lies between 0 and $\frac{4}{3}G$. If a hotter planet radiates less, PROTEUS takes the slope 0. If the matrix says that the surface cools when the magma warms, the matrix is wrong and PROTEUS does not use it.

### Which slope does a row get?

| Case | Slope |
|---|---|
| Atmosphere column with a solution | From the matrix, as above |
| Layer thickness from convection (`surface_d = "convection"`) | $\frac{4}{3} G$ in place of $G$, see below |
| Transparent column (surface pressure below `atmos_clim.agni.psurf_thresh`, or no gas) | $4 F_\mathrm{olr}/T_\mathrm{surf}$ in series with the layer, where $F_\mathrm{olr}$ is the outgoing longwave flux: the black body, which is exact here |
| Column without a solution or without a usable matrix | The black body in series with the layer, with a warning in the log. The slope of an earlier row belongs to another temperature |

With `surface_d = "convection"`, a larger loss makes the layer thinner, with $F \propto (T_\mathrm{magma} - T_\mathrm{surf})^{4/3}$. Its conductance then counts as $\frac{4}{3} G$. Below a net flux of 100 W m$^{-2}$ the thickness [stays the same](surface_layer.md), and $G$ counts once.

Hot melt is also less viscous. With `melt_viscosity = "mgsio3"` the layer therefore gets thinner when the magma warms, at each flux. The thickness follows $d \propto (\eta/F)^{1/4}$, with $\eta$ the viscosity of the melt at the magma temperature and the surface pressure. This multiplies the slope by

$$1 - \frac{T_\mathrm{magma} - T_\mathrm{surf}}{4}\,\frac{\partial \ln \eta}{\partial T}.$$

The derivative is negative above 1400 K, so the factor is above 1 while the planet cools. Below 1400 K the viscosity is constant, so the factor is 1. For magma at 2000 K and a gravity of 10 m s$^{-2}$ it is 1.01 at a heat loss of 10$^3$ W m$^{-2}$, 1.5 at 10$^5$ W m$^{-2}$, and 1.9 for a bare surface without light from the star. PROTEUS sets the slope to 0 where the factor would be negative.

The first step after a row with the held loss also takes the black body. This slope is wrong under a thick atmosphere. A steam atmosphere at its radiation limit loses the same heat at each surface temperature, so its slope is near 0. A black body would hold back a part of the heat in each long step.

## What changes in the rows of a run?

- **`F_atm`** is still the flux of an atmosphere solve, at the magma temperature `F_atm_T_magma`. That is the `T_magma` of the row, unless the row carries an earlier solve.
- **`F_int`** is the mean heat loss over the step. The heat that left the mantle is `F_int` times the area and the length of the step. A row with `interior_converged` = -1 is the exception: it keeps the `F_int` of the row before, and no heat left the mantle. Near the balance `F_atm` and `F_int` differ, because the loss changes during the step.
- **`F_atm_slope` and `F_atm_T_magma`** define $F(t)$ for the next step. Both are 0 with the held loss. A resumed run reads them from the helpfile.
- **A row that [takes the fluxes of the last converged solve](coupling_loop.md#fluxes-from-a-column-that-cannot-set-the-energy-balance)** also takes its slope and reference temperature. The 3 numbers always belong together. The line $F(t)$ is good only near its reference temperature, so PROTEUS checks the distance before the step (see [below](#when-is-the-line-too-far-from-its-temperature)).

PROTEUS checks the heat of each step that follows the magma temperature. It sums $F(t)$ over the internal steps of the solver, with the temperatures that the solver reports. It compares this mean with `F_int`. The run stops with status 21 if they differ by more than 10$^{-6}$ of the largest flux in the step.

## Why can the heat loss stay near zero for a long time?

Suppose a planet suddenly absorbs more light than it radiates. Heat now flows into the mantle, and the top cell of the mantle becomes hotter than the magma below it. Hot magma on top does not sink, so the magma stops mixing. Conduction alone carries almost nothing. `F_int` goes to nearly 0.

The heat from deeper in the mantle still arrives at the bottom of the molten layer. It melts more rock there and warms the layer. When the layer is as hot as the top cell, it mixes again. The heat loss then rises until it equals the heat from below.

In a coupled run, 200 W m$^{-2}$ of extra light stopped the mixing in a molten layer of 80 km. The pause lasted 3600 yr. With `"follow"` the magma temperature moved by 0.3 K during the pause. With the held loss and steps of 10 yr it jumped by 60 K from row to row, and the mantle lost about 460 W m$^{-2}$ on average over 1500 yr instead of nearly nothing. So a swing is more than noise: it cools the planet too fast.

## Which parts of the time step change?

- **The end of a step.** The flux of a real atmosphere is a curve in temperature, so the straight line $F(t)$ holds only for a limited change. Aragog ends the step when the magma temperature has changed by 100 K. For a black body at 2000 K the line then misses 0.5 % of the heat. A change by $|F|/s$ takes the line to zero, with $F$ at the start of the step. If 0.3 $|F|/s$ is less than 100 K, the step ends after this smaller change, but a change of 5 K is always free. The smaller change counts near the balance with the star, where $F$ is small, and wherever the loss falls fast as the magma cools. For a grey surface over a layer from convection, and magma of 1350 to 2400 K, the magma is then at no moment of the step more than 1.4 K from where the curve would take it. A carried heat loss is less good: in its second step the difference reaches 6.5 K, with a median below 0.4 K. With `melt_viscosity = "mgsio3"` the slope is up to 8 times smaller just below 1400 K than above. A step from above therefore also ends 1 K below this temperature, and a carried line that is already past it gets steps of 5 K.
- **A step in which the atmosphere heats the mantle.** A row keeps a rise of the magma temperature only up to `tmagma_atol` + `tmagma_rtol` $\times\ T_\mathrm{magma}$, 60 K at 2000 K, and [cuts the rest](coupling_loop.md#steps-with-a-limited-rise-of-temperature). Aragog does not know of this cut. If it went on to 100 K, the mantle would hold the heat of 100 K and the row would show 60 K. So a step that starts with a gain of heat (negative $F$) also ends before this rise. Two cases are left. A step can always change the temperature by 5 K, so a smaller allowed rise is still cut. And a mantle that was already hotter than its row, for example after a cut row, stays hotter. Magma that warms through 1400 K with `melt_viscosity = "mgsio3"` has no limit at this temperature. There the line takes up too little heat: up to 22 % of the heat of this 1 step is missing with the default tolerances. The next atmosphere solve gives the right slope.
- **A step that passes this limit.** If the solver passes the limit without a stop, PROTEUS solves the step again with half its length. It makes up to 6 attempts in all, or up to 8 after a stiff failure, in which the solver used up its internal steps. If all attempts fail, this is a [skipped step](coupling_loop.md#steps-with-a-failed-solve): the row keeps the mantle of the row before, `interior_converged` is -1, and the time goes on. The third failed step in a row ends the run with status 21.
- **The next step.** The [adaptive method](coupling_loop.md#time-stepping) lengthens the step only when `F_atm` and the melt fraction change little. Near the balance `F_atm` is close to 0, and a harmless change of 0.1 K then looks large. With `"follow"`, a change of `F_atm` below $s$ times 1 K also counts as small.
- **The stop at energy balance** has 3 conditions, all built on the tolerance `atol + rtol * abs(F_int)` from `params.stop.radeqm`. First, `F_int`, and not `F_atm`, must match the heat sources within this tolerance. Second, `F_atm` must match them too. `F_int` belongs to the step that ends at the row, and after a giant impact the mantle is a different one. For `F_atm` the limit is the larger of the tolerance and $s$ times 1 K. A run can therefore stop with `F_atm` further from the sources than the tolerance. The magma is then still within 1 K of its balance. Third, the heat from the core, per area of the surface, must be within the tolerance. A mantle at rest would pass this heat on to `F_int`. If the core still gives heat while `F_int` equals the sources, the mantle is not at rest. This happens when the magma at the top [stops mixing](#why-can-the-heat-loss-stay-near-zero-for-a-long-time): in a coupled run the first 2 conditions held at 22 % melt while the core gave 23 W m$^{-2}$, and 5800 yr later the mantle lost 87 W m$^{-2}$ again.
- **The estimate of the time to the balance** reads `F_int` too.

## When is the line too far from its temperature?

A row can carry the heat loss of an earlier atmosphere solve while the magma cools on. In a run with the held loss, for example, the magma cooled from 2559 K to 914 K in one step, and the atmosphere solve at 914 K did not converge. The row then held the heat loss at 2559 K. The line of a black body through this point says at 914 K that the mantle takes up heat.

So PROTEUS uses the line only if $T_\mathrm{magma}$ is within 10 % of $T_\mathrm{ref}$ at the start of the step, and not farther from it than 0.4 $|F|/s$ or 5.5 K, whichever is more, with $F$ at $T_\mathrm{ref}$. The 5.5 K are a little more than the shortest step, so a row that keeps its heat loss over such a step can still use its line. For a black body 0.4 $|F|/s$ is the same as the 10 %, and up to there its line misses less than 9 % of its heat loss, at any temperature. A steeper line comes to zero closer to $T_\mathrm{ref}$, and there the second limit counts. Farther away the interior step is [skipped](coupling_loop.md#steps-with-a-failed-solve), and the atmosphere is solved again at the same magma temperature. The third failed step in a row ends the run.

With `"follow"` this skip needs a carried heat loss. PROTEUS does not carry the loss of a converged solve past these limits: a solve that did not converge then keeps [its own fluxes](coupling_loop.md#what-a-rejected-row-takes). An unusable column has no fluxes of its own, so its row still carries them, and the next interior step is skipped. A resume is the other case. If the atmosphere solve of a row failed in a run with the held loss, the row can hold an earlier heat loss, and it does not say at which temperature this was found. A run that is resumed from this row with `"follow"` skips its first interior step.

## Limits

- **The gas stays the same inside a step.** A colder mantle holds other amounts of gas, and escape makes the gas thinner. The slope does not contain this. The atmosphere solve of the next row takes it into account. In coupled runs of freezing planets, the line at the end of a step missed the next solved loss by about 1 % in the median and by up to 7.5 %. The mean loss of a step then misses about half of this. Near the balance with the star the loss itself is close to 0, and the error is a flux, not a percentage. On a planet there that lost its gas to space, the next solve gave up to 198 W m$^{-2}$ more than the line. Its magma was then 2.6 K warmer than the balance of the new gas, and it needed about 0.15 of the next step to get there.
- **A new structure of the planet** changes `F_atm` between 2 steps, and $F(t)$ does not contain this. The step after the new structure is short again. A step of 4000 yr that ends with a new structure still misses the short peak of the heat loss behind it. In a coupled run at 33 % melt, the mantle then reached the same melt fraction 900 yr later than with short steps, 0.4 % of the time since the start.
- **Escape heat** is not part of the slope.
- **The stop at energy balance** compares sums for the whole mantle. A mantle that only moves heat from its lower to its upper part, above a core that gives none, can still look at rest.
- **With the held loss**, steps must be shorter than the response time of the top of the mantle. See [Stabilising simulations](../How-to/stabilise_run.md#the-surface-temperature-swings-from-row-to-row).

**Where this is checked.** [The slope](../Validation/atmos_clim/flux_slope.md#sensitivity-of-the-heat-loss-to-the-magma-temperature) is compared with separate atmosphere solutions. [A coupled planet with long steps](../Validation/interior_energetics/surface_flux_law.md#a-coupled-planet-with-long-steps) is compared with the same planet with short steps.

[^cite-hoganbozzo2015]: R. J. Hogan, A. Bozzo, *[Mitigating errors in surface temperature forecasts using approximate radiation updates](https://doi.org/10.1002/2015MS000455)*, Journal of Advances in Modeling Earth Systems, 7, 836-853, 2015. [SciX](https://scixplorer.org/abs/2015JAMES...7..836H/abstract).
