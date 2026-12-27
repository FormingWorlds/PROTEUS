# Validation: oxygen from sulfur and nitrogen in the melt

## What this page checks

This page checks the oxygen that sulfur and nitrogen take from the silicate when they dissolve in a magma ocean, and that the silicate takes back later. It follows this oxygen through the steps of a run: the start, freezing, trapped melt, loss of gas to space and melting. [Oxygen from sulfur and nitrogen in the melt](../../Explanations/melt_oxygen.md) explains the model. The code is `src/proteus/outgas/melt_oxygen.py`.

Validation means that a test runs the code on a case where another source gives the right answer, and checks the result against a stated tolerance. If this part of the code is wrong, a planet rich in sulfur or nitrogen gets the wrong oxygen fugacity as it freezes, and so the wrong gas.

The sources here are a balance that can be solved by hand, a separate count of the atoms and a separate search for the oxygen fugacity. The count takes the masses of the species, the pressures, the temperature and the IW offset of an output row. It has its own atomic weights, and it reads none of the oxygen columns of the code.

CALLIOPE checks [1 O per sulfide S](https://proteus-framework.org/CALLIOPE/Validation/melt_oxygen.html#1-oxygen-per-sulfur) and [1.5 O per nitride N](https://proteus-framework.org/CALLIOPE/Validation/melt_oxygen.html#15-oxygen-per-nitrogen) against laboratory measurements.

Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A plot and a guide to it follow, and a box gives the reference, the tolerance and the command.

**Terms used on this page.**

- **Sulfide** is sulfur in the melt as the ion S$^{2-}$, **nitride** is nitrogen as N$^{3-}$.
- **Oxygen from the silicate** is the oxygen that sulfide and nitride have set free, `O_kg_from_silicate` \[kg\].
- The **oxygen budget** is the oxygen of the volatiles less the oxygen from the silicate. A closed planet conserves it.
- The **IW offset** is the oxygen fugacity (fO$_2$) in log$_{10}$ units (dex) from the iron-wüstite buffer. IW$-$3 is 3 units below it.
- **ppmw** means parts per million by weight, here of the mantle.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_melt_oxygen_validation.py::test_a_frozen_mantle_took_back_the_o_of_its_sulfur_and_nitrogen` | Closed form: with no melt left, the gas lacks 1 O per S and 1.5 O per nitride N of the start | 6 molten starts that freeze in 1 step | 2026-12-27 |
| `tests/outgas/test_melt_oxygen_validation.py::test_the_offset_of_a_freezing_planet_is_that_of_a_separate_search` | Solves at a set offset without the terms, a separate atom count and a root search of the test | 4 planets from molten to 1 % melt, 3 settings | 2026-12-27 |
| `tests/outgas/test_melt_oxygen_planets.py::test_40_planets_have_the_offsets_of_the_separate_search` | Stored offsets of the same separate search | 40 planets at 6 melt fractions, 3 settings | 2026-12-27 |
| `tests/integration/test_integration_melt_oxygen.py::test_a_coupled_run_keeps_the_oxygen_of_its_silicate` | A separate atom count; escape as the only loss | 3 coupled runs of 1 planet, every row | 2026-12-27 |
| `tests/outgas/test_melt_oxygen_validation.py::test_the_oxygen_of_a_run_with_trapped_melt_and_escape_is_all_there` | A separate atom count and a ledger of the trapped nitride | 2 planets that freeze, trap melt, lose gas and melt again | 2026-12-27 |
| `tests/outgas/test_melt_oxygen_validation.py::test_a_planet_that_melts_again_has_the_offset_of_its_start` | The start state itself | 2 planets, with and without trapped melt | 2026-12-27 |

All cases run the real CALLIOPE. The first 3 cases and the last 2 call the steps of the main loop in their order, on a path of melt fraction and temperature that the test sets. The coupled case runs the main loop itself.

## The gas once the mantle is solid

**Why this check exists.** When a mantle freezes, the silicate must take back the oxygen that it gave up, all of it and no more. A wrong number of O per S or per N, a wrong sign or a mass used as a number of atoms leaves the wrong oxygen in the gas.

**What it tests.** A molten planet of 1 Earth mass freezes in 1 step at 2173 K. Then all sulfur and nitrogen are in the gas. The oxygen of that gas must be the oxygen of the volatiles at the start, less 1 O per S and 1.5 O per nitride N of the melt at the start. The 6 starts have IW$-$3 to IW+1, 50 to 1000 ppmw of S and 2 to 75 ppmw of N.

**How we know the right answer.** It follows from counting atoms by hand. No equilibrium of the gas and no solver is needed for it.

**Why it matters.** This oxygen decides whether the first atmosphere of a solid planet is H$_2$ and CO or H$_2$O and CO$_2$.

<figure markdown>
![Oxygen that the gas lacks against the oxygen for the sulfur and nitrogen of the melt, and the error of each start](../../assets/validation/outgas_melt_oxygen_freeze.svg#only-light){ width="100%" }
![Oxygen that the gas lacks against the oxygen for the sulfur and nitrogen of the melt, and the error of each start](../../assets/validation/outgas_melt_oxygen_freeze_dark.svg#only-dark){ width="100%" }
<figcaption>Oxygen that the gas of a frozen planet lacks, against the count by hand, for 6 starts.</figcaption>
</figure>

**How to read the plot.** Left: the horizontal axis is the oxygen for the S and the nitride N of the melt at the start, counted by hand, in 10$^{22}$ mol. The vertical axis is what the gas lacks at the end, in the same unit. The points must lie on the dashed line. The dotted line is what a code without the terms gives. Right: the relative error of each start, which must stay below the dashed limit. An error below $10^{-10}$ is drawn at $10^{-10}$, because it is round-off.

| Start | IW offset | S \[ppmw\] | N \[ppmw\] | O from the silicate / O of the volatiles | IW offset of the gas at the end |
|---|---|---|---|---|---|
| 1 | IW+0 | 200 | 2 | 0.079 | IW+1.86 |
| 2 | IW$-$2 | 200 | 2 | 0.089 | IW+1.34 |
| 3 | IW$-$3 | 200 | 20 | 0.113 | IW+0.54 |
| 4 | IW$-$3 | 50 | 40 | 0.033 | IW+0.67 |
| 5 | IW+1 | 1000 | 2 | 0.389 | IW+1.18 |
| 6 | IW$-$1 | 750 | 75 | 0.305 | IW+1.24 |

??? info "Test details"
    - Reference: mass balance, solved by hand; the nitride of the start from the first term of Dasgupta et al. (2022)[^cite-dasgupta2022], Eq. 10.
    - Tolerance: relative $10^{-6}$ on the oxygen of the gas; relative $3 \times 10^{-5}$ between that oxygen and the count from the masses of the species, because CALLIOPE rounds the molar mass of H$_2$O by $1.6 \times 10^{-5}$.
    - Test id: `tests/outgas/test_melt_oxygen_validation.py::test_a_frozen_mantle_took_back_the_o_of_its_sulfur_and_nitrogen`
    - Command: `pytest tests/outgas/test_melt_oxygen_validation.py -k frozen_mantle`

## 4 planets on their way to 1 % melt

**Why this check exists.** Between the molten start and the solid end, the fO$_2$ must follow from the budget at each melt fraction. A budget that closes at the end can still give the wrong fO$_2$ on the way, for example if a solve counts the oxygen from the silicate twice.

**What it tests.** 4 planets freeze from molten to 1 % melt on a given path of temperature, once with each setting of `outgas.calliope.melt_oxygen`. At 50, 10 and 1 % melt the IW offset must be that of a separate search. The planets are rich in sulfur (2600 ppmw S), rich in nitrogen and very reduced (9600 ppmw N from IW$-$4.8), rich in both (3200 ppmw S and 6300 ppmw N), and poor in oxygen (7900 ppmw S with 190 ppmw of H and 43 ppmw of C).

**How we know the right answer.** The search uses solves at a set IW offset without the terms. For such a solve the oxygen is an output and not an input. The test counts the atoms of gas and melt, takes off 1 O per S and 1.5 O per nitride N, and moves the offset until the count is that of the start.

**Why it matters.** The fO$_2$ sets the gas at every step of a run, and the gas sets how fast the planet cools.

<figure markdown>
![IW offset of 4 planets against the melt fraction with the 3 settings, from the code and from the separate search](../../assets/validation/outgas_melt_oxygen_planets.svg#only-light){ width="100%" }
![IW offset of 4 planets against the melt fraction with the 3 settings, from the code and from the separate search](../../assets/validation/outgas_melt_oxygen_planets_dark.svg#only-dark){ width="100%" }
<figcaption>IW offset of 4 planets that freeze, from the code and from the separate search.</figcaption>
</figure>

**How to read the plot.** Each panel is 1 planet. The horizontal axis is the melt fraction on a logarithmic scale, and the planet freezes from left to right. The vertical axis is the IW offset in dex. The lines are the code with the 3 settings. The open squares are the separate search, and each must lie on the line of its colour. The planet with 9600 ppmw N changes little with `"sulfide"` alone. On the planet with 2600 ppmw S the 2 lower lines lie on each other, because it has little nitrogen.

??? info "Test details"
    - Reference: a root search by the test on solves with `planet.fO2_source = "user_constant"` and `melt_oxygen = "none"`.
    - Tolerance: 0.001 dex between code and search; the 2 differ by less than $7 \times 10^{-5}$ dex, because CALLIOPE rounds the molar masses of its species. The end offsets of `"none"` and `"sulfide_nitride"` must differ by more than 100 times the tolerance.
    - Test id: `tests/outgas/test_melt_oxygen_validation.py::test_the_offset_of_a_freezing_planet_is_that_of_a_separate_search`
    - Command: `pytest tests/outgas/test_melt_oxygen_validation.py -k separate_search`

## 40 planets against a separate search

**Why this check exists.** 4 planets can pass by luck. A wrong number of O per N does not show on a planet without much nitrogen, for example.

**What it tests.** 40 planets of 0.7 to 10 Earth masses, with 10 to 40 000 ppmw of H, 10 to 10 000 ppmw of C, S and N each and starts from IW$-$6 to IW+6, freeze to 1 % melt with each setting. The IW offset at 6 melt fractions must be the stored result of the separate search of the case above. The sign of the change must also be right: a planet that lost sulfide and nitride from its melt since the start is more reduced with the terms.

**How we know the right answer.** As above. The planets are a Latin hypercube draw with a fixed seed over the ranges above, rounded to 2 digits. The search ran once for all 720 states, and its results are stored in `tests/data/outgas/melt_oxygen_planets.json`. The case above repeats it for 4 planets on every run of the tests.

**Why it matters.** The ranges hold very different planets, from hydrogen-rich to dry and from reduced to oxidised, so this case shows for which of them the oxygen matters.

<figure markdown>
![Shift in oxygen fugacity of 40 planets at 50, 10, 5 and 1 percent melt against the share of the oxygen from the silicate](../../assets/validation/outgas_melt_oxygen_map.avif#only-light){ width="100%" }
![Shift in oxygen fugacity of 40 planets at 50, 10, 5 and 1 percent melt against the share of the oxygen from the silicate](../../assets/validation/outgas_melt_oxygen_map_dark.avif#only-dark){ width="100%" }
<figcaption>How much more reduced 40 planets become through the oxygen from the silicate, at 4 melt fractions.</figcaption>
</figure>

**How to read the plot.** Each point is 1 planet. The horizontal axis is the oxygen from the silicate over the oxygen of the volatiles at the start; the 5 planets below $10^{-4}$ are drawn at $10^{-4}$. The vertical axis is by how many dex the planet is more reduced with `"sulfide_nitride"` than with `"none"`, linear within $\pm$0.01 dex and logarithmic outside. A hollow point has an [overfull melt](../../Explanations/melt_oxygen.md#overfull). The planets on the right change by up to 8 dex. The test asserts the offsets behind the points, not the cloud.

**Known limit.** Code and search use the same solubility laws, so an error in a law shows in neither. The gas of the heaviest atmosphere reaches 785 000 bar, far above the pressures of the nitrogen data.

??? info "Test details"
    - Reference: stored offsets of the separate search, 720 states.
    - Tolerance: 0.001 dex; the largest difference is $7 \times 10^{-5}$ dex, from the rounded molar masses of CALLIOPE.
    - Test id: `tests/outgas/test_melt_oxygen_planets.py::test_40_planets_have_the_offsets_of_the_separate_search`
    - Command: `pytest tests/outgas/test_melt_oxygen_planets.py -m reference_pinned` (about 2 minutes)

## A coupled run keeps the oxygen of its silicate

**Why this check exists.** The cases above call the steps one by one. In a run, the main loop can change a mass between 2 steps, or write a row from the wrong step. The oxygen then leaks a little at every row.

**What it tests.** The planet of the [tutorial](../../Tutorials/melt_oxygen.md) freezes to 1 % melt in a run of PROTEUS with CALLIOPE and dummy modules for the interior, the atmosphere, the star and the escape. Every row of the output must hold 3 things:

- the oxygen from the silicate is that of the separate atom count;
- the oxygen budget falls by the escaped oxygen and by nothing else;
- the mass of the planet is the rock plus the volatiles, with the oxygen from the silicate counted once.

At 3 rows a solve at the IW offset of the run, without the terms, must hold the same oxygen.

**How we know the right answer.** From the separate atom count, and from the escape rate times the length of each step.

**Why it matters.** It is the check nearest to a real run. The same planet gives the example of the [explanation](../../Explanations/melt_oxygen.md#worked-example).

<figure markdown>
![Oxygen fugacity and gas pressures of a planet that freezes from molten to 1 percent melt](../../assets/validation/outgas_melt_oxygen_run.svg#only-light){ width="100%" }
![Oxygen fugacity and gas pressures of a planet that freezes from molten to 1 percent melt](../../assets/validation/outgas_melt_oxygen_run_dark.svg#only-dark){ width="100%" }
<figcaption>The coupled run: IW offset with each setting, and 3 gases with and without the terms.</figcaption>
</figure>

**How to read the plot.** The horizontal axis is the melt fraction of the mantle on a logarithmic scale, and the mantle freezes from left to right. Left: the IW offset in dex with each setting. The test asserts that the run without the terms ends more than 1 dex above the others. Right: the partial pressures of 3 gases in bar, without the terms (dashed) and with both (solid), for context.

??? info "Test details"
    - Reference: the atom count of `tests/outgas/_silicate_atoms.py`; the escape ledger of the run.
    - Tolerance: relative $10^{-9}$ on the oxygen from the silicate; $10^{-12}$ of the oxygen of the volatiles on the budget; relative $10^{-12}$ on the planet mass; $10^{-3}$ of the oxygen of the volatiles for the solves at the set offset, 10 times `outgas.solver_rtol`.
    - Test id: `tests/integration/test_integration_melt_oxygen.py::test_a_coupled_run_keeps_the_oxygen_of_its_silicate`
    - Command: `pytest tests/integration/test_integration_melt_oxygen.py -m reference_pinned`

## The oxygen of a run with trapped melt and escape

**Why this check exists.** Trapped melt takes sulfide and nitride out of the reach of the gas. If their oxygen stays behind, or if only the sulfur is followed, the budget of the remaining melt is wrong from then on. The error returns when the mantle melts again.

**What it tests.** 2 planets freeze to 1 % melt with `outgas.trap_mode = "front"`, lose 8 % of their gas in each of 15 steps, and melt again to 50 %. At each step the oxygen from the silicate, for the melt and for the trapped melt, must be that of the separate count. The oxygen budget must change by the escaped oxygen alone. No mass may be below 0.

A second test leaves out the escape and melts the planets fully at the temperature of the start. The planet is then the start again, so the IW offset, the oxygen and the nitride must be those of the start, whatever was trapped on the way.

**How we know the right answer.** The test keeps a ledger of its own for the trapped nitride. Each layer has the nitride share of the melt from which it froze, and the layer that froze last melts first. For the second test the start is the reference.

**Why it matters.** With trapping, most of this oxygen can sit in the solid mantle: up to 66 % of it for the planet of the plot.

<figure markdown>
![Oxygen of a planet that freezes with trapped melt, loses gas and melts again](../../assets/validation/outgas_melt_oxygen_path.svg#only-light){ width="100%" }
![Oxygen of a planet that freezes with trapped melt, loses gas and melts again](../../assets/validation/outgas_melt_oxygen_path_dark.svg#only-dark){ width="100%" }
<figcaption>The oxygen of a planet by place as it freezes, loses gas and melts again, and the error of the sum.</figcaption>
</figure>

**How to read the plot.** This is the planet rich in both sulfur and nitrogen, with escape; each step on the horizontal axis is 1 melt fraction. The upper vertical axis is an amount of oxygen in 10$^{23}$ mol. Above 0 is the oxygen of the gas, the melt and the trapped melt; the oxygen lost to space is too thin to see, at most 0.2 % of the oxygen from the silicate. Below 0 is the oxygen from the silicate, for the melt and for the trapped melt. The black line is the sum of all parts, and it must be flat. The lower panel is the relative error of the sum (no unit, drawn at $10^{-14}$ where it is smaller), which must stay below the dashed line, the limit of the test.

??? info "Test details"
    - Reference: the atom count and the ledger of `tests/outgas/_silicate_atoms.py`; the start state.
    - Tolerance: relative $10^{-9}$ on each part and on the budget; for the planet that melts again, $10^{-6}$ dex on the offset, which moved by more than 1 dex on the way, and relative $10^{-5}$ on the oxygen, the oxygen from the silicate, the nitride and the dissolved S$_2$.
    - Test ids: `tests/outgas/test_melt_oxygen_validation.py::test_the_oxygen_of_a_run_with_trapped_melt_and_escape_is_all_there` and `tests/outgas/test_melt_oxygen_validation.py::test_a_planet_that_melts_again_has_the_offset_of_its_start`
    - Command: `pytest tests/outgas/test_melt_oxygen_validation.py -k "trapped_melt or melts_again"`

## Which faults these tests find { #faults }

A test is worth something only if it fails when the code is wrong. Each fault below was put into the code, 1 at a time, and the 11 tests of `tests/outgas/test_melt_oxygen_validation.py` ran. Without a fault all 11 pass.

| Fault in the code | Tests that fail |
|---|---|
| the oxygen from the silicate has the wrong sign | 11 of 11 |
| masses used as numbers of atoms | 11 of 11 |
| the sulfide is left out | 11 of 11 |
| the oxygen is counted twice | 11 of 11 |
| all dissolved N counted as nitride | 11 of 11 |
| both terms are left out | 11 of 11 |
| 1 O per N in place of 1.5 | 10 of 11 |
| the nitride is left out | 10 of 11 |
| trapped melt loses its oxygen | 4 of 11 |
| trapped nitride has 1 O per N | 4 of 11 |
| trapped nitride has no oxygen | 4 of 11 |

The planet rich in sulfur does not see the 2 faults with 10 of 11, because nearly none of its 76 ppmw of N is nitride. The faults of the trapped melt show only in the 2 tests with trapped melt, for 2 planets each.

[^cite-dasgupta2022]: R. Dasgupta, E. Falksen, A. Pal, C. Sun, *[The fate of nitrogen during parent body partial melting and accretion of the inner Solar System bodies at reducing conditions](https://doi.org/10.1016/j.gca.2022.09.012)*, Geochimica et Cosmochimica Acta, 336, 291-307, 2022. [SciX](https://scixplorer.org/abs/2022GeCoA.336..291D/abstract).
