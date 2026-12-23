# Validation: hydrogen dissolved in the melt

## What this page checks

This page checks what PROTEUS does with the hydrogen gas (H$_2$) that the magma ocean dissolves. The setting `outgas.calliope.solubility_H2` names the law, and the outgassing module CALLIOPE solves it together with the gas chemistry. [Hydrogen dissolved in the melt](../../Explanations/outgas.md#hydrogen-dissolved-in-the-melt) explains the model.

Validation here means that a test runs the code on a case with a known right answer and checks that the result is inside a stated tolerance. If this part of the code were wrong, a run would lose or gain hydrogen, or it would use another law than its config names. The surface pressure and the oxygen fugacity (fO$_2$) of a hydrogen-rich planet would then be wrong.

The laws themselves are compared with laboratory data and simulations on the CALLIOPE page [H$_2$ in the melt](https://proteus-framework.org/CALLIOPE/Validation/h2_melt.html). This page checks the coupling: the budgets, the setting and the structure. Each case explains why the check exists, what it tests, how we know the right answer and why it matters. A plot and a guide to its symbols precede the "Test details" box.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_h2_law_validation.py::test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes` | Mass balance; the published laws | 2 planets with 3 laws, from 4000 K to 1700 K | 2026-12-24 |

## The melt holds the H$_2$ of the law and every budget closes { #budgets-close }

**Why this check exists.** The config names the law, but CALLIOPE computes the dissolved mass. If the name did not reach CALLIOPE, all H$_2$ would stay in the gas and the run would look normal. If the wrapper dropped the dissolved H$_2$ from a budget, the planet would lose hydrogen.

**What it tests.** An Earth-mass planet cools from 4000 K to 1700 K in 8 states. The mantle is fully molten down to 2200 K and then freezes to a melt fraction of 0.1. The test solves the path with each of the 3 settings of the law, for 1 Earth ocean of H and for 5000 ppmw (parts per million by weight of the mantle) of H. The first solve makes the oxygen budget, and the later solves keep it. In each of the 48 states:

- the gas and the melt together must hold the whole budget of H, C, N, S and O;
- the dissolved H$_2$ must be the content of the law, at the H$_2$ pressure, the total pressure and the temperature of that state, times the melt mass.

The test also checks the sign of 2 effects of `"basalt_gilmore26"`. The gas must be more oxidised than without H$_2$ in the melt above 2173 K, where the oxygen budget is made, and more reduced below. At 4000 K the hydrogen-rich planet must lose more than half of its surface pressure.

**How we know the right answer.** The budgets follow from mass balance alone. The contents are the laws of Chaudhari et al. (2025)[^cite-chaudhari2025], 0.0515 ppmw per bar, and Gilmore & Stixrude (2026)[^cite-gilmore2026] as CALLIOPE evaluates them. The sign of the fO$_2$ change follows from the oxygen balance: H$_2$ that dissolves takes no O with it, so the O that is left oxidises the gas.

**Why it matters.** The gas mass sets the surface pressure, the greenhouse effect and the mass that escape can remove. The fO$_2$ sets the ratio of H$_2$O to H$_2$ and of CO$_2$ to CO.

<figure markdown>
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 5000 ppmw of H with 3 laws](../../assets/validation/outgas_h2_melt_h_rich.svg#only-light)
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 5000 ppmw of H with 3 laws](../../assets/validation/outgas_h2_melt_h_rich_dark.svg#only-dark)
<figcaption>Hydrogen-rich planet, 5000 ppmw of H, with each of the 3 settings of the law.</figcaption>
</figure>

<figure markdown>
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 1 Earth ocean of H with 3 laws](../../assets/validation/outgas_h2_melt_one_ocean.svg#only-light)
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 1 Earth ocean of H with 3 laws](../../assets/validation/outgas_h2_melt_one_ocean_dark.svg#only-dark)
<figcaption>Planet with 1 Earth ocean of H, with each of the 3 settings of the law.</figcaption>
</figure>

**How to read the plot.** The x axis is the magma temperature; the planet cools from left to right. The left panel is the share of all H that is in dissolved H$_2$. The middle panel is the fO$_2$ offset from the iron-wüstite buffer (IW), and the right panel is the surface pressure. The squares are `"none"`, the circles are `"basalt_chaudhari25"` (basalt) and the triangles are `"basalt_gilmore26"` (basalt + DFT, a simulation method). In the middle panel the test asserts that the triangles lie above the squares at every state but the last 3, and below them there. The budget errors are below 1 part in 10$^9$, too small to draw.

??? info "Test details"
    - Reference: mass balance of H, C, N, S and O; `calliope.solubility.SolubilityH2` at the pressures of the same row; the sign of the oxygen balance.
    - Tolerance: 10$^{-9}$ of each element budget; 10$^{-9}$ on the dissolved H$_2$; the O budget of all states equal within 10$^{-12}$. The root tolerance of the solve is 10$^{-10}$.
    - Test id: `tests/outgas/test_h2_law_validation.py::test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes`
    - Command: `pytest tests/outgas/test_h2_law_validation.py -m reference_pinned`

[^cite-chaudhari2025]: A. Chaudhari, M. Masotta, S. Shcheka, H. Keppler, *[The solubility of molecular hydrogen in silicate melts and the origin of hydrogen in the interiors of terrestrial planets](https://doi.org/10.1007/s00410-025-02272-y)*, Contributions to Mineralogy and Petrology, 180, 84, 2025.
[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026.
