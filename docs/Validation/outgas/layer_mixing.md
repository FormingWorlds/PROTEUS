# Validation: `src/proteus/outgas/layer_mixing.py`

## What this page checks

This page checks how the layer trapping scheme (`outgas.trap_mode = "layers"` with `outgas.trap_mixing = true`) mixes the volatiles buried in the mush (`proteus.outgas.layer_mixing`). The mush is the part of the mantle where crystals touch and melt fills the pores between them. Convection stirs it, so the volatile content of neighbouring nodes evens out, and the mush exchanges volatiles with the magma ocean next to it. A node is one cell of the radial mesh of the Aragog interior solver.

Validation here means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The answers come from 2 analytical solutions of the diffusion equation and from the exact solution of a system of 2 equations. If this part of the code were wrong, a run would trap too much or too little water in its mantle, and the atmosphere would get the rest.

Each case below has the same layout: why the check exists, what it tests, how we know the right answer, why it matters, a plot, and a box "Test details". Symbols used on this page:

- $c$: the mass of a species at a node over the mass of the node \[1\];
- $\kappa$: the eddy diffusivity, which sets how fast convection mixes \[m$^2$ s$^{-1}$\];
- $L$: the thickness of the mush layer \[m\], and $z$ the height above its base over $L$ \[1\];
- $t_d$: the decay time, in which a profile fades to $1/e$ of its start \[s\].

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_layer_mixing.py::test_a_cosine_mode_decays_at_the_diffusion_rate` | Analytical solution of the diffusion equation | A closed mush layer with one diffusivity everywhere. | 2026-12-24 |
| `tests/outgas/test_layer_mixing.py::test_a_legendre_mode_decays_under_a_diffusivity_that_falls_with_height` | Analytical solution from Legendre's equation | A closed mush layer whose diffusivity varies with depth. | 2026-12-24 |
| `tests/outgas/test_layer_mixing.py::test_the_ocean_gives_what_the_mush_takes_within_the_step` | Exact solution of 2 linear equations | One mush node and an ocean of finite mass. | 2026-12-24 |

## A cosine profile fades at the diffusion rate

**Why this check exists.** A wrong face area, density or node distance would mix the mush too fast or too slow. The profile would then fade at the wrong rate, and the test fails.

**What it tests.** A mush layer 100 km thick, on 100 nodes, starts with a mass fraction that varies as $\cos(\pi z)$ about its mean. No volatiles pass its ends. The variation must fade as $e^{-t/t_d}$ with $t_d = L^2/(\pi^2\kappa)$, and the total mass must stay the same. The layer sits at a radius of $10^9$ m, so it is flat to 1 part in 10 000.

**How we know the right answer.** The cosine is an exact solution of the diffusion equation in a flat layer with closed ends (Crank 1975)[^cite-crank1975].

**Why it matters.** This rate decides whether the mush evens out within one coupling step or keeps the layering that drainage leaves.

![Amplitude of a cosine profile in a closed mush layer against the exponential decay](../../assets/validation/layer_mixing_cosine_mode.svg#only-light){ width="80%" }
![Amplitude of a cosine profile in a closed mush layer against the exponential decay](../../assets/validation/layer_mixing_cosine_mode_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot shows the amplitude of the variation over its start value against time in units of $t_d$. The line is the exponential. The circles are the layer mixing, and the test asserts all of them. A pass means that every circle lies on the line. The tolerance is too small to see.

**Known limit.** The diffusivity is the same everywhere, so this case cannot see a diffusivity taken at the wrong face. The next case can.

??? info "Test details"
    - Reference: the analytical decay $e^{-\kappa\pi^2 t/L^2}$ of the first cosine mode.
    - Tolerance: relative 2e-3; the backward-Euler error is $t/(2000\,t_d)$, 1e-3 at the last point. The total mass is kept to relative 1e-12.
    - Test id: `tests/outgas/test_layer_mixing.py::test_a_cosine_mode_decays_at_the_diffusion_rate`
    - Command: `pytest tests/outgas/test_layer_mixing.py::test_a_cosine_mode_decays_at_the_diffusion_rate --validation-plots`

## A Legendre profile fades under a diffusivity that varies with depth

**Why this check exists.** The solver gives one diffusivity per face between 2 nodes. If the code took the value of the next face instead, a run with a uniform diffusivity would not change, but a real mantle would mix wrongly. The test fails then.

**What it tests.** The same layer now has the diffusivity $\kappa = \kappa_0(1 - z^2)$, largest at its base and 0 at its top. It starts with a mass fraction that varies as $P_2(z) = (3z^2 - 1)/2$ about its mean. The profile must keep its shape and fade as $e^{-t/t_d}$ with $t_d = L^2/(6\kappa_0)$. The test also shifts the diffusivity by one face, up and down, and requires that both miss the exact profile.

**How we know the right answer.** Legendre's equation gives $\mathrm{d}/\mathrm{d}z\,[(1 - z^2)\,\mathrm{d}P_2/\mathrm{d}z] = -6P_2$ (Abramowitz & Stegun 1964, Eq. 8.1.1)[^cite-abramowitz1964]. So $P_2$ is an exact solution of the diffusion equation for this diffusivity.

**Why it matters.** In a mush the eddy diffusivity can change strongly with depth, so the place of each value matters.

![Legendre profile in a closed mush layer with a diffusivity that varies with depth, and its difference from the exact solution](../../assets/validation/layer_mixing_variable_diffusivity.svg#only-light){ width="95%" }
![Legendre profile in a closed mush layer with a diffusivity that varies with depth, and its difference from the exact solution](../../assets/validation/layer_mixing_variable_diffusivity_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the variation of the mass fraction against height at 3 times. Lines are exact, circles the layer mixing. The right panel shows the difference from the exact profile at $t_d$, and the shaded band is the tolerance. The solid line is the layer mixing. The dashed and dotted lines use a diffusivity shifted by one face. A pass means that the solid line stays in the band and that both shifted lines leave it.

??? info "Test details"
    - Reference: the analytical decay $P_2(z)\,e^{-6\kappa_0 t/L^2}$.
    - Tolerance: 1e-3 of the initial amplitude at every node, at 0.5, 1 and 2 $t_d$. Each shifted diffusivity must miss by more than 5e-3. The total mass is kept to relative 1e-12.
    - Test id: `tests/outgas/test_layer_mixing.py::test_a_legendre_mode_decays_under_a_diffusivity_that_falls_with_height`
    - Command: `pytest tests/outgas/test_layer_mixing.py::test_a_legendre_mode_decays_under_a_diffusivity_that_falls_with_height --validation-plots`

## The ocean loses what the mush takes up in the same step

**Why this check exists.** If the ocean kept its volatile content while the mush takes some of it up, the mush could take more than the ocean holds and give it back in the next step. The test fails then.

**What it tests.** One mush node lies under a liquid node. The liquid node belongs to an ocean whose melt has half the mass of the mush node. The step length runs from 0.01 to 10 000 relaxation times $m/G$. Here $m$ \[kg\] is the node mass and $G = 4\pi r^2\rho\kappa/\Delta r$ \[kg s$^{-1}$\] the conductance of the face between them, with $r$ its radius, $\rho$ the density and $\Delta r$ the distance of the node centres. The mass fractions of the mush and the ocean must equal the exact result of one implicit step.

**How we know the right answer.** One implicit step for one node and one ocean is a system of 2 linear equations. The test solves it by Cramer's rule and calculates $G$ from its definition. For a very long step, mass balance alone gives the shared mass fraction.

**Why it matters.** A real mush can hold more volatiles than the ocean. This case shows that the 2 then settle at one value and do not swing between steps.

![Mass fraction of one mush node and of the ocean after one mixing step against the step length](../../assets/validation/layer_mixing_shared_ocean.svg#only-light){ width="80%" }
![Mass fraction of one mush node and of the ocean after one mixing step against the step length](../../assets/validation/layer_mixing_shared_ocean_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot shows the mass fraction after one step, over the melt concentration $C$ of the ocean at the start, against the step length. Lines are the exact step; circles are the ocean at the liquid node and squares the mush node. A pass means that all marks lie on their lines. The dotted line, for context, is a mush under an ocean that never changes; it ends almost 2 times too high.

**Known limit.** The time step is implicit and first order. For a step of about one relaxation time it lags the continuous solution; the test compares it with the exact implicit step, not with the continuous one.

??? info "Test details"
    - Reference: Cramer's rule for the 2 equations of one backward-Euler step.
    - Tolerance: relative 1e-10 for both mass fractions; relative 1e-8 for the shared value after $10^9$ relaxation times. The total mass is kept to relative 1e-12.
    - Test id: `tests/outgas/test_layer_mixing.py::test_the_ocean_gives_what_the_mush_takes_within_the_step`
    - Command: `pytest tests/outgas/test_layer_mixing.py::test_the_ocean_gives_what_the_mush_takes_within_the_step --validation-plots`

[^cite-crank1975]: J. Crank, *The Mathematics of Diffusion*, 2nd edition, Oxford University Press, 1975.
[^cite-abramowitz1964]: M. Abramowitz, I. A. Stegun, *Handbook of Mathematical Functions*, National Bureau of Standards, 1964.
