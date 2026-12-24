# Validation: time step after a giant impact

## What this page checks

This page checks the length of the time steps that PROTEUS takes after a giant impact (`next_step` in `src/proteus/interior_energetics/timestep.py`).
PROTEUS computes the heat flux of the atmosphere once per row and keeps it over the whole next step of the interior.
An impact melts the outer mantle, and the hot surface then loses heat several hundred times faster than before the impact.
A step that is too long keeps this high flux for too long and takes too much heat out of the mantle.
Validation here means that we run the real step control on a case with a known answer, and compare the temperature with this answer.
If this part of the code is wrong, the magma ocean of an impact disappears in one step.

**Terms of this page.**

- Reservoir: a body with one temperature $T$ and a fixed heat capacity $C$, here a simple stand-in for the mantle.
- $F$: the heat flux through the surface of area $A$, in W m$^{-2}$.
- $\theta = T - T_\mathrm{b}$: the temperature above the base value $T_\mathrm{b}$ at which the flux is zero.
- $\tau$: the cooling time of the reservoir, in yr.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_timestep.py::test_the_cooling_after_an_impact_follows_the_closed_form` | Analytical solution of $C\,\mathrm{d}\theta/\mathrm{d}t = -A F_0 (\theta/\theta_0)^4$ | The steps of `next_step` for 100 kyr after an impact, with the flux of each row kept over the next step. The temperature differs from the closed form by less than 1 % at each row, and the error falls by a factor of 4 (tolerance 15 %) when the steps are 4 times smaller. | 2026-12-24 |

## Cooling after an impact against the closed form

**Why this check exists.** The step control compares each row with the rows before it. Across an impact, these rows describe a colder planet with a low flux, so they say nothing about the step that the hot planet needs.

**What it tests.** A reservoir takes the heat of an impact, $5.33 \times 10^{30}$ J, and warms from 1797 to 3713 K at a model time of 790 kyr. Its flux is $F = F_0 (\theta/\theta_0)^4$ with $F_0 = 1.32 \times 10^5$ W m$^{-2}$ and $T_\mathrm{b}$ = 1700 K. These are the heat, the temperatures and the flux of a PROTEUS run of a planet of 1 Earth mass hit by an impactor of 0.1 Earth masses. The test asks `next_step` for each step and keeps the flux over it, as the interior solver does.

**How we know the right answer.** The heat balance $C\,\mathrm{d}\theta/\mathrm{d}t = -A F_0 (\theta/\theta_0)^4$ has the solution $\theta = \theta_0 (1 + t/\tau)^{-1/3}$ with $\tau = C\theta_0/(3 F_0 A)$, here 774 yr.

**Why it matters.** The melt that an impact makes, and the time until the surface is solid again, set how much gas the mantle releases after the impact. With the steps of a control that does not know of the impact, the first step of 3200 yr removes more heat than the impact brought, and the temperature falls below its value before the impact.

![Temperature after an impact against the closed form](../../assets/validation/interior_energetics_timestep_impact.svg#only-light){ width="80%" }
![Temperature after an impact against the closed form](../../assets/validation/interior_energetics_timestep_impact_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time since the impact in yr, on a logarithmic scale, and the y-axis the temperature of the reservoir in K. The line is the closed form. The circles are rows of the run with the steps of `next_step`; only some rows are drawn. The squares are the rows of the same run when the step control gets no information on the impact. They lie at 940 K, below $T_\mathrm{b}$: the first step alone removes more heat than the reservoir holds above $T_\mathrm{b}$, and the flux is then zero. A pass means that the circles lie on the line.

??? info "Test details"
    - Reference: the closed form above.
    - Tolerance: 1 % in temperature at each row (measured 0.5 %). The errors at 1 and 1/4 of the step sizes have a ratio of 4, the ratio of a first-order method, with a tolerance of 15 %.
    - Test id: `tests/interior_energetics/test_timestep.py::test_the_cooling_after_an_impact_follows_the_closed_form`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_timestep.py --validation-plots`
