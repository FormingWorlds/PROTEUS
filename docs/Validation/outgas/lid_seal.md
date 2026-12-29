# Validation: `src/proteus/outgas/lid_seal.py`

## What this page checks

This page checks the lid seal (`proteus.outgas.lid_seal`). It is the part of the model that holds the volatiles dissolved in the magma ocean once a crust closes over it. While the seal holds, the volatiles reach the atmosphere only by a slow leak. The leak stops at a floor: the mass that the melt holds in equilibrium with the atmosphere; with front trapping the floor also counts the solid formed since closure, as trapping buries it. [Volatiles held under a closed crust](../../Explanations/lid_seal.md) explains the model.

Validation here means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, the atmosphere gets the held volatiles too early, too late or in the wrong amount, or more than the melt would release, and the mass of an element is not conserved.

The tutorial cases here use rows of the [tutorial](../../Tutorials/lid_seal.md) runs, stored in `tests/data/lid_seal/`. Only the check of the spread over 6 starts uses older runs with PALEOS v1, `lowt_extension = true` and CALLIOPE 26.11.8.

Each case below has the same layout: why the check exists, what it tests, how we know the right answer, why it matters, and a box "Test details". Symbols used on this page:

- $\Phi$: the global melt fraction of the mantle \[1\];
- $M_\mathrm{mantle}$: the mantle mass \[kg\];
- $\tau$: the relaxation time of the leak, `outgas.lid_seal.tau_leak` \[yr\];
- $D_i$: the crystal/melt partition coefficient of species $i$ \[1\];
- $\Phi_c$: the global melt fraction at closure \[1\];
- $F_\mathrm{tl}$: the trapped melt fraction, the share of a newly frozen mass that stays as melt between the crystals \[1\];
- IW: the iron-wüstite oxygen buffer; the IW offset is the oxygen fugacity above it, in log10 units;
- $M$ and $M_\mathrm{eq}$: the held mass of a species and its floor \[kg\];
- $\Delta t$: the step length \[yr\];
- $\lambda_i = 1/\tau + k_i$: the leak rate of species $i$ \[yr$^{-1}$\], with $k_i$ the volcanic rate of the next cases.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_lid_seal_smoke.py::test_equilibrium_fractions_are_the_dissolved_fractions_of_a_solved_row` | Real CALLIOPE solve | The floor fractions against the dissolved fractions of solved rows. | 2026-12-28 |
| `tests/outgas/test_lid_seal.py::test_relaxation_matches_the_exponential_and_not_the_step_length` | Analytical solution of $dM/dt = -(M - M_\mathrm{eq})/\tau$ | The held mass at a constant floor against the exponential, for steps of 1, 10 and 100 kyr. | 2026-11-11 |
| `tests/outgas/test_lid_seal.py::test_volcanic_rate_closes_the_mass_balance_of_the_sealed_reservoir` | Schaefer & Sasselov (2015)[^cite-schaefer2015], Eq. 14 and Eq. 17; mass balance | The volcanic rate against its closed form over the global melt fraction. | 2026-11-12 |
| `tests/outgas/test_lid_seal_convergence.py::test_leak_step_converges_to_the_continuous_law` | Radau integration of the continuous law | The end state of 120 and 480 steps against the reference, for $\tau$ from 100 yr to 10 Myr. | 2026-12-26 |
| `tests/outgas/test_lid_seal.py::test_leak_relaxes_toward_the_floor_of_the_end_state` | Exact step at the floor of the end state | Held water and CO$_2$ after one step, with and without volcanism. | 2026-12-28 |
| `tests/outgas/test_lid_seal.py::test_with_front_trapping_the_floor_leaves_out_the_crystals_formed_before_closure` | Mass balance on the solid formed since closure | The floor under front trapping, with the solid formed since closure and after a remelt past closure. | 2026-12-28 |
| `tests/outgas/test_lid_seal.py::test_a_front_trapping_floor_counts_what_the_open_scheme_buries_over_the_same_steps` | Burial of the open front scheme (`trapped_mass`, Sim et al. (2024)[^cite-sim2024], Eq. 6) | The floor reservoir over held steps at a trapped melt fraction that changes per step. | 2026-11-12 |
| `tests/outgas/test_lid_seal.py::test_a_held_remelt_returns_the_youngest_crystals_with_their_trapped_melt` | Hand sums over the layers, youngest first | The crystals and trapped melt left after a held remelt. | 2026-11-12 |
| `tests/outgas/test_lid_seal.py::test_a_sealed_front_row_below_its_closing_melt_fraction_needs_its_crystals` | Definition of the crystal columns | The resume refusal of a sealed row without crystals, and its edges. | 2026-11-12 |
| `tests/outgas/test_lid_seal.py::test_a_short_tau_gives_the_equilibrium_partition` | Gas-melt equilibrium, solved independently | The end state of a step with $\tau$ = $10^{-3}\,\Delta t$. | 2026-12-28 |
| `tests/outgas/test_lid_seal.py::test_finite_tau_lies_between_the_frozen_and_the_open_atmosphere` | Open equilibrium and held state, solved in the test | Atmospheric water over a falling melt fraction. | 2026-11-11 |
| `tests/outgas/test_lid_seal_tutorial.py::test_the_closing_row_of_the_tutorial_sits_on_its_floor` | Dissolved masses of the closing solve | The closing row and first held steps of the stored tutorial run. | 2026-12-28 |
| `tests/outgas/test_lid_seal_tutorial.py::test_the_tutorial_atmosphere_lies_between_the_held_run_and_the_open_run` | Stored tutorial runs with and without the seal | The held span of the tutorial run replayed through the code, against the run, its floor and the 2 limits. | 2026-12-28 |
| `tests/outgas/test_lid_seal_tutorial.py::test_a_fast_leak_follows_the_estimate_for_a_frozen_gas` | Hydrogen balance and the square root law of Sossi et al. (2023)[^cite-sossi2023] | The replay with $\tau$ = 100 yr against the open run, on every held row. | 2026-12-28 |
| `tests/outgas/test_lid_seal_tutorial.py::test_the_seal_effect_of_the_tutorial_lies_in_one_band_over_round_off_starts` | Stored PALEOS v1 data | Spread over 6 pairs on the same mesh. This check reads the CSV only. | 2026-12-19 |

## The floor uses the dissolved fractions of the chemistry solve

**Why this check exists.** The floor of the leak must use the same solubility laws, pressures, temperature and oxygen buffer as the chemistry solve that filled the held reservoir. A wrong argument, for example the configured IW offset in place of the one the solve derived, moves the floor and lets a volatile leak too much or too little. The test fails then, because the N$_2$ and S$_2$ fractions move by more than 1 %.

**What it tests.** CALLIOPE solves 3 rows: at IW-2 and IW+2 (IW, the iron-wüstite buffer) with the 5 noble gases He, Ne, Ar, Kr and Xe on, and one with the IW offset derived from an oxygen budget (`from_O_budget`). One row has its magma temperature below `outgas.T_floor`. For each species, the floor fraction $X_{\mathrm{eq},i}$ of the seal, at the partial pressures of the row, must equal the dissolved mass of the solve over $\Phi M_\mathrm{mantle}$.

**How we know the right answer.** The solve computes its dissolved mass with the same laws; both sides must agree to round-off.

**Why it matters.** At closure the held mass is the dissolved mass of this solve, so the floor starts where the chemistry left off.

This case has no plot: it compares numbers that agree to round-off.

??? info "Test details"
    - Reference: the dissolved masses of the real CALLIOPE solve.
    - Tolerance: relative 1e-12 per species; H$_2$O, CO$_2$, CO, CH$_4$, N$_2$, S$_2$, He, Ne, Ar, Kr and Xe dissolve.
    - Test ids: `tests/outgas/test_lid_seal_smoke.py::test_equilibrium_fractions_are_the_dissolved_fractions_of_a_solved_row`, `tests/outgas/test_lid_seal_smoke.py::test_equilibrium_fractions_take_the_derived_fo2_under_from_o_budget`
    - Command: `pytest tests/outgas/test_lid_seal_smoke.py`

## At a constant floor the held mass relaxes as the exponential, for any step length

**Why this check exists.** Above its floor, the leak removes a fixed fraction of the distance to the floor per unit time. A step formula that is only first-order accurate, for example $M - (M - M_\mathrm{eq})\,\Delta t/\tau$, gives a result that depends on the step length. With 10 steps of 100 kyr and $\tau$ = 1 Myr, that formula misses the exact distance to the floor by 5.2 % after 1 Myr, and the test requires more than 5 %.

**What it tests.** The step of the leak runs at a constant floor $M_\mathrm{eq} = 0.4\,M_0$, with $M_0$ the held mass at the closure time $t_c$, the relaxation time $\tau$ = 1 Myr and no volcanism. It advances the held mass with steps of 1, 10 and 100 kyr up to 1 Myr. At every step the held mass must equal $M_\mathrm{eq} + (M_0 - M_\mathrm{eq})\,e^{-(t - t_c)/\tau}$, and the 1 kyr and 100 kyr steps must agree at the times of the 100 kyr steps. A second test runs the full leak step with solubility off, where every floor is 0, against $M_0\,e^{-(t - t_c)/\tau}$.

**How we know the right answer.** $dM/dt = -(M - M_\mathrm{eq})/\tau$ has the exact solution above. The code uses this solution over each step, so only round-off can remain.

**Why it matters.** The adaptive step of a PROTEUS run changes from step to step. Where the floor does not move, the held mass must not depend on that choice.

![Distance of the held mass to a constant floor against time since closure, for 3 step lengths, with the exponential](../../assets/validation/outgas_lid_seal_relaxation.svg#only-light){ width="80%" }
![Distance of the held mass to a constant floor against time since closure, for 3 step lengths, with the exponential](../../assets/validation/outgas_lid_seal_relaxation_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The upper panel shows the distance to the floor, $(M - M_\mathrm{eq})/(M_0 - M_\mathrm{eq})$, against the time since closure in units of $\tau$. The line is the exponential; the markers are the code for the 3 step lengths. The lower panel shows the relative error of the code, rounded to the tolerance 1e-12, because the round-off below it changes with the platform. A pass means that every marker lies on the line and every error is below 1e-12.

??? info "Test details"
    - Reference: analytical solution of $dM/dt = -(M - M_\mathrm{eq})/\tau$.
    - Tolerance: relative 1e-12 at every step, and between the 1 kyr and 100 kyr steps; the first-order step must be off by more than 5 %.
    - Test ids: `tests/outgas/test_lid_seal.py::test_relaxation_matches_the_exponential_and_not_the_step_length`, `tests/outgas/test_lid_seal.py::test_with_no_solubility_the_leak_decays_to_zero_whatever_the_step`
    - Commands: `pytest -m reference_pinned tests/outgas/test_lid_seal.py --validation-plots` for the plot, `pytest tests/outgas/test_lid_seal.py -k no_solubility` for the decay to zero

## The volcanic rate closes the mass balance of the held volatile

**Why this check exists.** The volcanic leak needs the mass fraction of a volatile in the melt below the crust. A code that divides by the melt fraction of only the cells that hold melt, and not by the global melt fraction, gives a melt concentration that is too small. With half the mantle solid and half at 40 % melt, that error halves the volcanic rate, and the test fails.

**What it tests.** The volcanic rate of species $i$ is $k_i (M_i - M_{\mathrm{eq},i})$, with $k_i = \chi_d \dot M_c / R_i$. Here $M_i$ is the held mass, $M_{\mathrm{eq},i}$ its floor, $\chi_d$ the degassing efficiency, $\dot M_c$ the melt mass that reaches the crust per year, and $R_i$ the reservoir of the held mass: the melt mass $M_\mathrm{melt}$ without trapping, and $M_\mathrm{melt} + D_i M_\mathrm{solid}$ with front trapping on a seal that closed on a molten mantle, with all solid formed since closure as crystals (trapped melt fraction 0). $D_i$ is the crystal/melt partition coefficient and $M_\mathrm{solid}$ the solid mass of the mantle. The test checks $k_i$ in 3 ways:

- the mass balance: the melt concentration times $R_i$ gives back $M_i$, without trapping for CO$_2$ and water alike, and with front trapping for water ($D$ = 0.0017);
- the 2-region mantle: at a global melt fraction $\Phi$ = 0.2 and $D$ = 0, the melt concentration is $M_i/(0.2\,M_\mathrm{mantle})$, and the local melt fraction 0.4 would give half of it;
- one state written out by hand from Eq. 14 of Schaefer & Sasselov (2015), with their melt production term replaced by $\dot M_c$.

It also checks the closed form $1/(D + \Phi(1 - D))$ of the scaled rate over $\Phi$ from 0.01 to 1 with front trapping on the same solid, for $D$ = 0, 0.01, 0.1 and 1; the curve for $D$ = 0 is also the rate without trapping.

**How we know the right answer.** The held volatile sits in the melt and, with front trapping at $D > 0$, also in the crystals formed since closure, in equilibrium with it. Mass balance then gives the melt concentration. The volcanic rate has the form of Eq. 14 and Eq. 17 of Schaefer & Sasselov (2015); replacing their melt production by $\dot M_c$, their degree of melting by $\Phi$, and their concentration by its excess over the solubility is an adaptation. The hand-written state checks the adapted formula, not a published value.

**Why it matters.** With `crust_rate > 0`, this rate sets how fast the held volatiles reach the atmosphere.

![Scaled volcanic rate against the global melt fraction for 4 partition coefficients](../../assets/validation/outgas_lid_seal_volcanic_rate.svg#only-light){ width="80%" }
![Scaled volcanic rate against the global melt fraction for 4 partition coefficients](../../assets/validation/outgas_lid_seal_volcanic_rate_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the global melt fraction $\Phi$, the y-axis the scaled volcanic rate $k_i M_\mathrm{mantle}/(\chi_d \dot M_c)$, both on log scales. Each line is the closed form $1/(D + \Phi(1 - D))$ for one partition coefficient $D$; the markers are the code. A pass means that every marker lies on its line. At $D$ = 1 the rate does not depend on $\Phi$, because the volatile is spread evenly over melt and crystals.

??? info "Test details"
    - Reference: Schaefer & Sasselov (2015), Eq. 14 and Eq. 17; mass balance of the held volatile.
    - Tolerance: relative 1e-14 for the mass balance and the 2-region case, 1e-12 for the hand-written state, 1e-13 for the closed form; the local melt fraction must be more than 40 % off.
    - Test id: `tests/outgas/test_lid_seal.py::test_volcanic_rate_closes_the_mass_balance_of_the_sealed_reservoir`
    - Command: `pytest -m reference_pinned tests/outgas/test_lid_seal.py --validation-plots`

## The leak stops at the floor of the end state

**Why this check exists.** The floor rises with the gas that the leak puts into the atmosphere. A step that takes the floor at its start leaks past the end state, and a step that ignores the floor drains the held mass to 0. In both cases the atmosphere gets more gas than the melt would release.

**What it tests.** Held water and CO$_2$ start above their floors and leak for one step of 1 kyr, with $\tau$ from 1 to 100 kyr, with and without volcanism, and with volcanism alone ($\tau$ infinite). The floor $M_{\mathrm{eq},i}$ is computed in the test from the atmosphere after the step, with the solubility laws written out. Each species must end at or above its floor, and its distance to it must be $e^{-\lambda_i \Delta t}$ times the distance it started at, with $\lambda_i = 1/\tau + k_i$. A species below its floor must not move.

**How we know the right answer.** For a constant floor the leak law has the exact solution of the previous cases; the step takes the floor of its end state.

**Why it matters.** This sets how much of each volatile a sealed planet releases.

This case has no plot: it checks one step against an identity.

??? info "Test details"
    - Reference: the exact step with the floor of the end state; the laws of Sossi et al. (2023)[^cite-sossi2023], with the absorption coefficient of Bondar et al. (2026)[^cite-bondar2026], and Dixon et al. (1995)[^cite-dixon1995] written in the test.
    - Tolerance: relative 1e-9 for the distance to the floor, 1e-12 for the mass moved; exact for a species below its floor.
    - Test ids: `tests/outgas/test_lid_seal.py::test_leak_relaxes_toward_the_floor_of_the_end_state`, `tests/outgas/test_lid_seal.py::test_sealed_mass_below_its_floor_does_not_leak`
    - Command: `pytest tests/outgas/test_lid_seal.py`

## The step converges to the continuous law

**Why this check exists.** Within a step the floor moves, because the melt fraction falls and because the leak fills the atmosphere, but the step takes the floor of its end state. The result is then first order in the step length. This check measures how large that error is, and that it falls with the step as a first-order method must.

**What it tests.** Held water, CO$_2$ and N$_2$ start at the melt equilibrium of a closing state, with escape off. The global melt fraction falls linearly from 0.19 to 0.135 over 43 kyr, a part of the range from 0.215 to 0.036 that the [tutorial](../../Tutorials/lid_seal.md) freezes through under its seal in 116 kyr. The leak step runs this path in 120 and in 480 equal steps, for $\tau$ from 100 yr to 10 Myr. Each atmospheric and held mass at the end is compared with the reference, as a fraction of the inventory of its species: the held mass plus the atmospheric mass. That error must be below $10^{-4}$. Where the step is short against the leak ($\lambda \Delta t < 0.1$), 4 times more steps must cut the largest error by at least 3.5 times.

**How we know the right answer.** A stiff ODE solver (Radau, relative tolerance $10^{-11}$) integrates the same law in continuous time. The test writes the solubility laws out itself, without the CALLIOPE classes.

**Why it matters.** The adaptive step of a PROTEUS run changes from step to step; in the held part of the tutorial run it is 81 to 381 yr, at most 7 % longer than the steps of the 120-step path (358 yr). The error of the step must stay small against the gas each species holds.

This case has no plot; the table gives its result. Each error is the largest over the 6 masses, as a fraction of the inventory of its species, except the last column. The error cut is the error of 120 steps over that of 480 steps; 4 is the first-order value.

| $\tau$ \[yr\] | 120 steps | 480 steps | Error cut | Largest per held or atmospheric mass, 120 steps |
|---|---|---|---|---|
| $10^2$ | $2.2\times10^{-5}$ | $9.2\times10^{-6}$ | 2.35 | $1.0\times10^{-3}$ |
| $10^3$ | $4.1\times10^{-5}$ | $1.1\times10^{-5}$ | 3.82 | $1.9\times10^{-3}$ |
| $10^4$ | $4.4\times10^{-5}$ | $1.1\times10^{-5}$ | 3.98 | $1.9\times10^{-3}$ |
| $10^5$ | $1.7\times10^{-5}$ | $4.3\times10^{-6}$ | 4.00 | $5.6\times10^{-4}$ |
| $10^6$ | $2.1\times10^{-6}$ | $5.3\times10^{-7}$ | 4.00 | $3.9\times10^{-4}$ |
| $10^7$ | $2.0\times10^{-6}$ | $5.1\times10^{-7}$ | 3.99 | $1.2\times10^{-3}$ |

Only the error over each atmospheric mass is asserted per mass (below $1.5\times10^{-3}$); the $1.9\times10^{-3}$ entries are the held CO$_2$ and N$_2$ (see the Known limit below).

The cut is asserted only where the step is short against the leak ($\lambda \Delta t < 0.1$), which is $\tau \ge 10^4$ yr. At $\tau$ = 100 yr and 1 kyr, $\lambda \Delta t$ is 3.6 and 0.36, so the cut in those 2 rows is shown for context and not tested.

**Known limit.** Per mass, the error can be larger than per inventory. At 120 steps of 358 yr it reaches $1.9\times10^{-3}$ of the held CO$_2$ and N$_2$, which sit at a floor that moves with the melt fraction. It reaches $1.2\times10^{-3}$ of the atmospheric water at $\tau$ = 10 Myr, because the first leaking step is resolved only to one step. As a fraction of the mass a species moved into the atmosphere, it reaches 0.9 % (CO$_2$ at $\tau$ = 10 Myr). The error over the inventory is at most $4.4\times10^{-5}$. The test asserts the error over the inventory, the error over each atmospheric mass (below $1.5\times10^{-3}$) and the cut; the errors per held mass are results of the same run.

??? info "Test details"
    - Reference: Radau integration of $dM_i/dt = -(1/\tau) \max(M_i - M_{\mathrm{eq},i}, 0)$ with the laws written in the test.
    - Tolerance: $10^{-4}$ of the species inventory and $1.5\times10^{-3}$ of each atmospheric mass; error cut of at least 3.5 times for 4 times more steps where $\lambda \Delta t < 0.1$.
    - Test id: `tests/outgas/test_lid_seal_convergence.py::test_leak_step_converges_to_the_continuous_law`
    - Command: `pytest tests/outgas/test_lid_seal_convergence.py`

## With front trapping the floor counts the solid formed since closure

**Why this check exists.** With `outgas.trap_mode = "front"`, the solid that froze before the seal closed keeps its own trapped volatiles, so it must not count in the floor. A floor that counted it would be too high, and the seal would let too little gas leak. A floor below the melt mass would let too much leak. The solid that has frozen since closure holds part of the held volatile, and the floor must count it with the trapped melt fraction of its own step.

**What it tests.** Here $X_\mathrm{eq}$ is the dissolved mass fraction of a species. In the first test, held water ($D$ = 0.0017) and CO$_2$ ($D$ = 0.05) leak for one step of 1 kyr with $\tau$ = 1 kyr and crust production on; $\Phi_c$ = 0.2. The tests require:

- with front trapping and $\Phi$ = 0.1, the test sets the solid formed since closure, $(\Phi_c - \Phi) M_\mathrm{mantle}$, to 4/5 crystals and 1/5 trapped melt, and each floor is $X_\mathrm{eq} M_\mathrm{mantle} (\Phi + (0.8 D + 0.2)(\Phi_c - \Phi))$;
- with front trapping and $\Phi$ = 0.3, after a remelt past $\Phi_c$, no such solid is left and the floor is $X_\mathrm{eq} M_\mathrm{mantle} \Phi$, the melt alone;
- without trapping, the floor is $X_\mathrm{eq} M_\mathrm{mantle} \Phi$, the melt alone, for any $D$;
- in these 3 cases the leak splits by the volcanic rate on the same reservoir as the floor. A separate test requires that rate, $\chi_d \dot M_c / (M_\mathrm{mantle} (\Phi + D (\Phi_c - \Phi)))$, at $\Phi$ = 0.001 with crystals alone, $\Phi_c$ = 0.19 and the water value $D$ = 0.0017, where it is 0.757 times the rate without trapping, $\chi_d \dot M_c / (\Phi M_\mathrm{mantle})$;
- held steps that freeze the mantle from $\Phi$ = 0.3 to 0.12 at $F_\mathrm{tl}$ = 0.02, 0.1 and 0.35 give the reservoir $M_\mathrm{melt} + \sum_k [(1 - F_{\mathrm{tl},k}) D + F_{\mathrm{tl},k}]\,\Delta M_k$, the mass that the open front scheme buries over the same steps at a unit melt concentration, for water ($D$ = 0.0017) and CO$_2$ ($D$ = 0); without trapping the same steps add no solid.

**How we know the right answer.** It follows from a mass balance on the solid. The solid older than closure keeps its own trapped volatiles and leaves the reservoir. The solid formed since closure stays in it as trapping buries it, by Eq. 6 of Sim et al. (2024): the crystals at $D$ times the melt concentration and the trapped melt at the melt concentration. The test compares the reservoir with `trapped_mass` of the trapping code at a unit melt concentration. The held mass sits in that reservoir, so its melt concentration, and with it the volcanic rate, uses the same reservoir.

**Why it matters.** It sets how much gas a sealed planet with front trapping releases. At closure the floor equals the held mass, so the held mass leaks as soon as the melt fraction falls.

This case checks closed forms over 1 to 3 steps. It has no plot or stored run. To try front trapping with PALEOS v2, copy `input/tutorials/tutorial_lid_seal.toml` and set `outgas.trap_mode = "front"`.

**Known limit.** The floor puts the held mass at one melt concentration over the melt and the solid formed since closure, while trapping on an open mantle fixes each layer at the concentration of its own step. The tests check the size of the reservoir, not the concentration of each layer.

??? info "Test details"
    - Reference: the closed forms above, from the mass balance on the solid; Sim et al. (2024), Eq. 6, through `trapped_mass`.
    - Tolerance: relative 1e-10 for the floors, 1e-12 for the leak split, 1e-14 for the buried sum and the volcanic rate.
    - Test ids: `tests/outgas/test_lid_seal.py::test_with_front_trapping_the_floor_leaves_out_the_crystals_formed_before_closure`, `tests/outgas/test_lid_seal.py::test_under_front_trapping_the_volcanic_rate_takes_the_floor_reservoir`, `tests/outgas/test_lid_seal.py::test_a_front_trapping_floor_counts_what_the_open_scheme_buries_over_the_same_steps`
    - Command: `pytest tests/outgas/test_lid_seal.py`

## The crystal columns of the seal start at zero and are checked on resume

**Why this check exists.** Under front trapping the seal keeps 2 masses: the crystals formed since closure (`seal_xtal_kg`) and the melt trapped in them (`seal_tl_kg`). If one seal left its masses behind, the next seal would count solid that never froze under it, and its floor would be too high. A resume fills a missing column with 0, so a sealed run could also restart with its solid dropped.

**What it tests.** The tests set up rows and steps and assert exact values:

- both masses are finite and not negative, on every held row and on resume;
- both are 0 after the seal opens and at a new closure, also when the old row still carries crystals;
- a closure at a melt fraction of 0, also with round-off below 0, holds and resumes;
- a held step takes its crystals only from a trapping step with a finite crystallised mass and a trapped melt fraction in \[0, 1\];
- a resumed sealed row with both masses at 0 is refused when its `Phi_global` is below `seal_phi_close` ($\Phi_c$), and when either of the 2 is not finite or missing; with crystals alone or trapped melt alone it resumes, and with `Phi_global` at or above `seal_phi_close` it resumes;
- a resumed sealed row needs a closing time `seal_t_close` above 0 yr, because a held remelt replays the rows from that time on.

**How we know the right answer.** No outside source exists for this case. Both masses count the solid formed since closure, so both are 0 at closure and at opening. A row below $\Phi_c$ has frozen solid since closure, so both masses at 0 cannot occur in a run, and the seal never closes at 0 yr, because it does not close in the initialisation stage. The tests assert these states exactly.

**Why it matters.** A wrong crystal mass moves the floor and the volcanic rate of every later held step under front trapping, so the atmosphere gets the wrong amount of gas.

**Known limit.** A resume fills a missing column with 0. A row whose `seal_phi_close` is 0 passes the refusal for a finite `Phi_global`, because a clipped `Phi_global` is never below 0; a test pins this.

This case has no plot: it checks exact states and refusals.

??? info "Test details"
    - Reference: none outside the code; the states follow from the definition of the 2 masses.
    - Tolerance: exact for the zeros and the refusals; relative 1e-15 for the reservoir after a closure, 1e-13 for the held water after one step.
    - Test ids: `tests/outgas/test_lid_seal.py::test_front_trapping_refuses_an_unreadable_crystal_mass`, `tests/outgas/test_lid_seal.py::test_a_front_trapping_closure_at_either_end_of_the_melt_fraction_holds_and_resumes`, `tests/outgas/test_lid_seal.py::test_opening_the_seal_zeroes_the_crystals_and_a_new_closure_starts_from_none`, `tests/outgas/test_lid_seal.py::test_a_sealed_front_row_below_its_closing_melt_fraction_needs_its_crystals`, `tests/outgas/test_lid_seal.py::test_a_sealed_front_row_resumes_only_with_a_closing_time_after_the_start`, `tests/outgas/test_lid_seal_properties.py::test_restore_refuses_a_sealed_row_without_its_crystal_masses`, `tests/outgas/test_lid_seal_properties.py::test_a_held_step_takes_its_crystals_only_from_a_readable_trapping_step`
    - Command: `pytest tests/outgas/test_lid_seal.py tests/outgas/test_lid_seal_properties.py`

## A remelt under the seal returns the youngest solid first

**Why this check exists.** A remelt while the seal holds must return the youngest solid first, with its own trapped melt. A reservoir that gives every layer the mean $F_\mathrm{tl}$ keeps the wrong trapped melt. A remelt past closure must leave no solid in the reservoir, and the solid of an earlier seal must not come back.

**What it tests.** The seal closes at $\Phi$ = 0.3, freezes to 0.2 at $F_\mathrm{tl}$ = 0.1 and to 0.1 at $F_\mathrm{tl}$ = 0.4, and remelts to 0.15. It keeps $0.12\,M_\mathrm{mantle}$ of crystals and $0.03\,M_\mathrm{mantle}$ of trapped melt, because half of the youngest layer returns; a share at the mean $F_\mathrm{tl}$ would keep $0.0375\,M_\mathrm{mantle}$ of trapped melt. A remelt past closure keeps none. With an earlier held episode before the last closure, a remelt past that closure also keeps none, and a remelt to 0.25 keeps the part of the last layer above it, $0.05\,M_\mathrm{mantle}$. A remelt with no row since the closing time stops the run and leaves both masses as they were. A property test requires the same as a stack of layers over any path of $\Phi$ and $F_\mathrm{tl}$.

**How we know the right answer.** Trapping remelts the youngest solid first, so a remelt removes the youngest layers with their own $F_\mathrm{tl}$. The layer sums are written out by hand in the test, and the property test builds its own stack of layers.

**Why it matters.** It sets the reservoir, and so the floor and the volcanic rate, after a held remelt.

This case has no plot: it checks hand sums over 3 steps.

??? info "Test details"
    - Reference: the layer sums above, from the mass balance on the solid.
    - Tolerance: relative 1e-13 for the remelt; for the property test relative 1e-12 or absolute 1e12 kg, whichever is larger.
    - Test ids: `tests/outgas/test_lid_seal.py::test_a_held_remelt_returns_the_youngest_crystals_with_their_trapped_melt`, `tests/outgas/test_lid_seal.py::test_a_held_remelt_reads_only_the_rows_since_the_last_closure`, `tests/outgas/test_lid_seal.py::test_a_held_remelt_without_its_closing_row_stops`, `tests/outgas/test_lid_seal_properties.py::test_the_front_reservoir_counts_the_solid_since_closure_as_trapping_buries_it`
    - Command: `pytest tests/outgas/test_lid_seal.py tests/outgas/test_lid_seal_properties.py`

## A short relaxation time gives the gas-melt equilibrium

**Why this check exists.** For $\tau$ much shorter than the step, the leak must end at the gas-melt equilibrium of the frozen species: each held mass equals its floor. A step that solved the species one at a time, without the coupling through the surface pressure and the mean molar mass, would miss it.

**What it tests.** Held water and CO$_2$ leak for one step with $\tau$ = $10^{-3}\,\Delta t$. The test finds the equilibrium on its own, with nested root finds on the 2 atmospheric masses, and compares the atmospheric and held masses.

**How we know the right answer.** At equilibrium each held mass equals its floor and the total of each species is unchanged; the test solves these 2 conditions independently of the code.

**Why it matters.** It is the fast limit of the leak: a crust that lets gas through at once.

This case has no plot: it checks one end state.

??? info "Test details"
    - Reference: the gas-melt equilibrium with frozen species, solved in the test.
    - Tolerance: relative 1e-9.
    - Test id: `tests/outgas/test_lid_seal.py::test_a_short_tau_gives_the_equilibrium_partition`
    - Command: `pytest tests/outgas/test_lid_seal.py`

## A finite relaxation time lies between the held and the open atmosphere

**Why this check exists.** With escape off and one dissolving species, the water in the atmosphere of a sealed run must lie between 2 limits: the seal that leaks nothing, and the open equilibrium of the melt. A leak that overshoots its floor, or one that runs the wrong way, leaves this band.

**What it tests.** Water starts at the melt equilibrium of a closing state and leaks with $\tau$ = 3 kyr while the global melt fraction falls from 0.3 to 0.15 in 15 steps. At every step the atmospheric water must be below the open equilibrium on the melt alone and at or above its value at closure. Once it leaks, it must stay above that value.

**How we know the right answer.** The open state is the equilibrium on the melt alone, which is also the floor without trapping; a finite $\tau$ lags behind it. The test computes the open state with its own root find.

**Why it matters.** This is the simple limit of a full run, and the band holds for this one-species state only: in a full run the held gas keeps its species and the open run does not, and the [case with $\tau$ = 100 yr](#a-fast-leak-follows-the-estimate-for-a-frozen-gas) ends with more water in the atmosphere than the open run.

This case has no plot: the [comparison of the tutorial atmospheres](#the-tutorial-atmosphere-lies-between-the-held-run-and-the-open-run) shows the band on a full run.

??? info "Test details"
    - Reference: the open equilibrium on the melt alone and the held state, both solved in the test.
    - Tolerance: a strict upper bound at every step; equal to the closing value until the first leak and strictly above it after.
    - Test id: `tests/outgas/test_lid_seal.py::test_finite_tau_lies_between_the_frozen_and_the_open_atmosphere`
    - Command: `pytest tests/outgas/test_lid_seal.py`

## The closing row of the tutorial sits on its floor

**Why this check exists.** Without trapping the floor has the reservoir of the chemistry solve, the melt. At closure each held species is the dissolved mass of the closing solve, so it must equal its floor. A floor on another reservoir would hold the gas back or let it leak at closure.

**What it tests.** The test takes the closing row of the tutorial run, stored in `tests/data/lid_seal/tutorial_closing_rows.csv`. The floor of water, CO$_2$, CO and CH$_4$ at that row must equal the held mass to a relative $10^{-15}$. The test then replays the next 13 rows with escape off; all 4 species must leak from the first held step.

**How we know the right answer.** The floor $X_\mathrm{eq} \Phi M_\mathrm{mantle}$ and the dissolved mass of the closing solve use the same solubility law at the same partial pressures and the same melt mass. When $\Phi$ falls, the floor falls below the held mass.

**Why it matters.** The held gas leaks as soon as the melt fraction falls, with no delay from a floor on another reservoir.

This case has no plot: it checks the floor at closure and the row of the first leak of each species.

??? info "Test details"
    - Reference: the dissolved masses of the closing solve, from stored rows of the tutorial run.
    - Tolerance: relative $10^{-15}$ at closure; exact row numbers of the first leak.
    - Test id: `tests/outgas/test_lid_seal_tutorial.py::test_the_closing_row_of_the_tutorial_sits_on_its_floor`
    - Command: `pytest tests/outgas/test_lid_seal_tutorial.py`

## The tutorial atmosphere lies between the held run and the open run

**Why this check exists.** The leak law must keep the floor on every row of a full PROTEUS run, with escape, all species and the adaptive step. A run that leaks past the floor, or code that no longer gives the numbers of that run, fails this check.

**What it tests.** The 3 stored runs are the tutorial with the seal and $\tau$ = 100 kyr, with the seal and $\tau$ infinite, and without the seal. Rows of these runs are stored in `tests/data/lid_seal/`. The test replays the held span of the run with $\tau$ = 100 kyr from its closing row through the escape and leak code, with the stored escape and melt fraction of each step. The replay must give the held water, its floor `H2O_kg_eq` and the atmospheric water of the run on every row; it compares water only, so the IW offset, which the water law does not take, is checked by `tests/outgas/test_lid_seal.py::test_the_floor_takes_the_closing_iw_offset_and_the_surface_pressure`, and the closing temperature of the CO$_2$ law by `tests/outgas/test_lid_seal.py::test_leak_relaxes_toward_the_floor_of_the_end_state`. On every held row where the held water fell, it must end at or above its floor. From the closing row on, the atmospheric water must lie at or above the run with $\tau$ infinite, and at the end at 10 times it or more. It must lie below the open run on every held step and end 1.17 % below it. This value pins this run only.

**How we know the right answer.** The stored run is the reference for the replay. The floor check follows from the law. The run with $\tau$ infinite leaks nothing, so a run that leaks lies at or above it. The open run is no bound: the held gas keeps the species of the closing row and the open run does not. With $\tau$ = 100 kyr the held water ends 0.68 % above its floor. The [next case](#a-fast-leak-follows-the-estimate-for-a-frozen-gas) runs the same path with $\tau$ = 100 yr. There the held water follows its floor, and the atmosphere ends 0.28 % above the open run. So on this path the longer leak time is enough to turn the difference from 0.28 % above to 1.17 % below the open run.

A separate check gives the spread over 6 older pairs of runs with PALEOS v1, on a mesh with a 3000 m cell at the core boundary. It includes 5 starts with changes of about $2.5 \times 10^{-9}$ K or less in the initial superheat. In each of the 6 pairs in `tests/data/lid_seal/tutorial_ensemble.csv`, the atmosphere holds 1.730 % more water at 140 kyr with the seal than without it; the sign is opposite to that of the tutorial runs above, which use PALEOS v2 and other solubility laws. Across the starts the closure times span 2.5 yr. The range in atmospheric water as a fraction of the mean is 0.00072 % with the seal and 0.00096 % without it.

**Known limit.** The held gas keeps its species, while the open run solves the equilibrium again at each step with the oxygen that remains. The stored water columns cannot test how the gas composition changes ([Limits of the leak](../../Explanations/lid_seal.md#limits-of-the-leak)).

**Why it matters.** The stored runs show how much water this planet releases through a closed crust.

![Water in the atmosphere of the 3 tutorial runs against time, and the distance of the held water to its floor](../../assets/validation/outgas_lid_seal_tutorial_water.svg#only-light){ width="80%" }
![Water in the atmosphere of the 3 tutorial runs against time, and the distance of the held water to its floor](../../assets/validation/outgas_lid_seal_tutorial_water_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The upper panel shows the water in the atmosphere, in units of $10^{15}$ kg, against time in kyr for the open run, the seal with $\tau$ = 100 kyr, and the seal with $\tau$ infinite. The first 2 curves differ by less than 1.17 %, so they lie on each other. The seal closes at 24 kyr. The lower panel shows, for the seal with $\tau$ = 100 kyr, how far the held water lies above its floor, as a fraction of the held water. Below the dotted zero line the held water is below its floor and does not leak. A pass means that the seal curve lies between the curve with $\tau$ infinite and the open curve, and the lower curve is at or above zero on every row where the held water fell.

??? info "Test details"
    - Reference: stored tutorial runs with the seal ($\tau$ = 100 kyr and infinite) and without it, with the PALEOS v2 tables and the laws of CALLIOPE 26.12.28; for the spread, runs with PALEOS v1 and CALLIOPE 26.11.8.
    - Tolerance: relative 1e-12 for the replay and for the floor; inequalities on every row; the atmospheric water at the end at least 10 times that of the run with $\tau$ infinite; the difference from the open run at the end ($-$1.165 %) within 0.005 percentage points.
    - Stored data: `tests/data/lid_seal/tutorial_ensemble.csv`. The seal effect must lie within 0.0005 percentage points of 1.730 %. The ranges in atmospheric water must match the values above within 0.00005 percentage points and the range in closure time within 0.05 yr.
    - Test ids: `tests/outgas/test_lid_seal_tutorial.py::test_the_tutorial_atmosphere_lies_between_the_held_run_and_the_open_run`, `tests/outgas/test_lid_seal_tutorial.py::test_the_seal_effect_of_the_tutorial_lies_in_one_band_over_round_off_starts`
    - Command: `pytest tests/outgas/test_lid_seal_tutorial.py`. Add `--validation-plots` to make the plot.

## A fast leak follows the estimate for a frozen gas

**Why this check exists.** A wrong solubility law moves the held water and its floor together, so a comparison of these 2 masses cannot see it. The water in the atmosphere can.

**What it tests.** The test replays the held span of the tutorial again, with $\tau$ = 100 yr. The held water must stay within $10^{-5}$ of its floor. The water in the atmosphere must cross the open run once and end 0.28 % above it. On every row this difference must equal the estimate below within 0.005 percentage points. A second test repeats the replay with a planted fault, a water law that is 0.01 % too high. The held water still agrees with its floor, but the atmosphere must miss the estimate by more than 0.005 percentage points on every row.

**How we know the right answer.** The open run solves the gas chemistry again at each step. As the magma cools, the reaction CO + H$_2$O $\rightleftharpoons$ CO$_2$ + H$_2$ moves to the right: its equilibrium constant in the chemistry solve rises from 0.46 at closure (1353 K) to 1.91 at 140 kyr (827 K), while the ratio of CO to CO$_2$ stays near 0.52. So the open run turns a part of its water into H$_2$, which does not dissolve in the melt of this model. The sealed gas keeps the species of the closing row. We calculate how much more water this leaves in the sealed atmosphere.

Let $w$ and $d$ be the water in the atmosphere and in the melt \[mol\], $h$ the H$_2$ bound in the other gases of the atmosphere \[mol\] (CH$_4$ counts twice), and $\mu$ the mean molar mass of the atmosphere \[kg mol$^{-1}$\]. The index s is the sealed run and o the open run. Two relations give the estimate:

- both runs hold the same hydrogen, $w + d + h$;
- the dissolved water follows the square root law of Sossi et al. (2023)[^cite-sossi2023] at the same melt mass. The surface pressure is the mass of the atmosphere times gravity per area, so the partial pressure of water is proportional to $w \mu$, and $d \propto (w \mu)^{1/2}$.

To first order in the difference between the runs:

$$
\frac{w_\mathrm{s}}{w_\mathrm{o}} - 1 = \frac{h_\mathrm{o} - h_\mathrm{s} - \frac{1}{2} d_\mathrm{o} \ln(\mu_\mathrm{s}/\mu_\mathrm{o})}{w_\mathrm{o} + \frac{1}{2} d_\mathrm{o}}
$$

The formula has no fitted number. At 140 kyr it gives 0.275 %, and the replay gives 0.278 %. The largest miss on any row is 0.0027 percentage points. A third test compares the formula with the exact solution of the 2 relations for a small set of chosen amounts. It checks how the error falls as the 2 runs come closer, and that a change of any one input makes the formula wrong.

**Known limit.** The estimate takes $h_\mathrm{o}$ and $\mu_\mathrm{o}$ from the stored open run, so it does not test the chemistry that sets them. CALLIOPE gives 1500 to 3000 K as the range of its 2 equilibrium fits, so the constants above are extrapolated on the whole held span. The tolerance holds for this stored path only.

**Why it matters.** When the leak is fast, the model must release the amount of water that the solubility law allows, and no more.

![Difference of the atmospheric water between the fast leak and the open run against time, with its estimate, and the distance between the two](../../assets/validation/outgas_lid_seal_fast_leak.svg#only-light){ width="80%" }
![Difference of the atmospheric water between the fast leak and the open run against time, with its estimate, and the distance between the two](../../assets/validation/outgas_lid_seal_fast_leak_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The upper panel shows how much more water the atmosphere holds under the seal with $\tau$ = 100 yr than in the open run, in %, against time in kyr. The dashed line is the estimate; the 2 lines lie on each other. The lower panel shows the replay minus the estimate in percentage points. The dotted lines are the tolerance. A pass means that the solid line stays between them. The dash-dotted line is the replay with the planted fault, which stays outside.

??? info "Test details"
    - Reference: the estimate above, with the square root law of Sossi et al. (2023)[^cite-sossi2023], and the stored open run of the tutorial.
    - Tolerance: 0.005 percentage points on every row, and for the end value of 0.278 %; relative $10^{-5}$ for the held water against its floor. The estimate leaves out 3 terms. Their largest sizes on the stored path are 0.0031 percentage points for the unequal hydrogen that escape takes from the 2 runs, 0.0003 for the delay of the held water behind its floor, and 0.0002 for the second order of the formula.
    - Planted fault: the miss is 0.0172 to 0.0201 percentage points (relative tolerance 0.1 %), and the held water stays within $1.5 \times 10^{-6}$ of its floor.
    - Exact balance: at half the difference between the runs the error is 4 times smaller, within 1 %. Each changed input gives more than 10 times the error of the estimate. On the closing row the hydrogen of the other gases equals the stored H$_2$ within 0.1 %; CH$_4$ adds only a fraction of $2 \times 10^{-10}$.
    - Test ids: `tests/outgas/test_lid_seal_tutorial.py::test_a_fast_leak_follows_the_estimate_for_a_frozen_gas`, `tests/outgas/test_lid_seal_tutorial.py::test_a_water_law_that_is_slightly_too_high_misses_the_estimate_on_every_row`, `tests/outgas/test_lid_seal_tutorial.py::test_the_frozen_gas_estimate_is_the_first_order_of_the_exact_balance`
    - Command: `pytest tests/outgas/test_lid_seal_tutorial.py`. Add `--validation-plots` to make the plot.

## Invariants checked alongside

The tests in `tests/outgas/test_lid_seal.py` and the code itself also check, without a published reference:

- closing and opening the seal moves every species, element and mole column between the melt and the held reservoir without loss, and a row that cannot be read is refused before any mass moves;
- with the defaults (`tau_leak` infinite, `crust_rate = 0`) no floor is computed and every column stays the same to the last bit, with solubility on or off;
- after every step that leaks, the code checks that each species ends at or above its floor, at $e^{-\lambda_i \Delta t}$ of its starting distance; a step that ignores the floor or leaks too little stops the run;
- a negative or non-finite floor, a leak that is not finite, a closing temperature that is not finite and above 0 K, a non-finite IW offset, and sweeps over the species that do not settle stop the run with an error;
- the code scans each step for a second solution. For each species with held mass and a leak rate, it samples the step residual (a trial leak minus the leak that the step law gives at the end state of that trial) at 17 leaks over the bracket, with the other species at their final leaks:
    - a residual that changes sign more than once stops the run with an error; 3 made-up floors pin this: 3 roots, a narrow fold, and roots beyond the bracket that must not stop it;
    - a species that takes no leak in the step must keep its residual above 0 at every sample after a leak of 0, so a second solution next to a leak of 0 also stops the run (a made-up floor that falls stops it, a flat one does not);
    - a CO$_2$ leak above $83.15\,T/23$ bar, where the CO$_2$ law of Dixon et al. (1995) falls with pressure, still has one solution and finishes;
    - roots closer together than one sample spacing, and several solutions of the coupled species, pass the scan; in the tests only a made-up floor gives a second solution;
- a sealed row resumes only with a finite closing temperature above 0 K and, under front trapping, crystal and trapped melt masses (`seal_xtal_kg`, `seal_tl_kg`) that are finite and not negative, and not both 0 below the closing melt fraction or with a melt fraction that is not finite, and a closing time above 0 yr;
- in one step the 2 leak parts of each element sum to the drop of its held mass and to the rise of its atmospheric mass; each species splits its leak in the ratio of its 2 rates;
- in one step no more melt than the melt mass reaches the crust, and below `phi_solid` none does;
- after a leak, the surface pressure is $M_\mathrm{atm}\,g/(4\pi R^2)$ and the mixing ratios follow the moles;
- the seal opens only when the top cell holds `phi_open` or more melt, when the crust is thinner than `delta_open`, or on a giant-impact step; a held step runs no chemistry solve;
- the crust thickness on the mesh reaches the lower face of the top run of solid cells;
- on every held row the melt columns are 0 and the held masses, crystal masses and trapped melt masses are finite and not negative (an error stops the run otherwise);
- the per-element closure includes the held mass, and the held mass blocks the desiccation check.

[^cite-sim2024]: S. J. Sim, M. M. Hirschmann, S. Hier-Majumder, *[Volatile and Trace Element Storage in a Crystallizing Martian Magma Ocean](https://doi.org/10.1029/2024je008346)*, Journal of Geophysical Research: Planets, 129, e2024JE008346, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908346S/abstract).
[^cite-schaefer2015]: L. Schaefer, D. Sasselov, *[The persistence of oceans on Earth-like planets: insights from the deep-water cycle](https://doi.org/10.1088/0004-637X/801/1/40)*, The Astrophysical Journal, 801, 40, 2015. [SciX](https://scixplorer.org/abs/2015ApJ...801...40S/abstract).
[^cite-sossi2023]: P. A. Sossi, P. M. E. Tollan, J. Badro, D. J. Bower, *[Solubility of water in peridotite liquids and the prevalence of steam atmospheres on rocky planets](https://doi.org/10.1016/j.epsl.2022.117894)*, Earth and Planetary Science Letters, 601, 117894, 2023. [SciX](https://scixplorer.org/abs/2023E%26PSL.60117894S/abstract).
[^cite-bondar2026]: D. Bondar, A. C. Withers, D. Di Genova, A. Zandonà, H. Bureau, H. Khodja, A. Kurnosov, H. Fei, T. Katsura, *[Compositional dependence of molar absorptivities for infrared absorption bands of H2O in rhyolitic to peridotitic glasses](https://doi.org/10.1016/j.chemgeo.2026.123668)*, Chemical Geology, 722, 123668, 2026.
[^cite-dixon1995]: J. E. Dixon, E. M. Stolper, J. R. Holloway, *[An experimental study of water and carbon dioxide solubilities in mid-ocean ridge basaltic liquids. Part I: Calibration and solubility models](https://doi.org/10.1093/oxfordjournals.petrology.a037267)*, Journal of Petrology, 36, 1607-1631, 1995. [SciX](https://scixplorer.org/abs/1995JPet...36.1607D/abstract).
