---
title: PROTEUS
hide: 
  - toc
  - navigation
---

<div class="proteus-index proteus-index-img">

<h1 align="center" markdown="0"><a href="https://proteus-framework.org"><img src="assets/proteus-lockup-light-transparent.png#only-light" alt="PROTEUS" width="70%"/><img src="assets/proteus-lockup-dark-transparent.png#only-dark" alt="PROTEUS" width="70%"/></a></h1>

<p align="center">
  <a href="https://github.com/FormingWorlds/PROTEUS/actions/workflows/coverage-baseline.yml" target="_blank" rel="noopener">
    <img src="badges/unit.svg" alt="Unit tests status">
  </a>
  <a href="https://github.com/FormingWorlds/PROTEUS/actions/workflows/ci-nightly.yml" target="_blank" rel="noopener">
    <img src="badges/integration.svg" alt="Integration tests status">
  </a>
  <a href="https://proteus-framework.org/PROTEUS/" target="_blank" rel="noopener">
    <img src="badges/docs.svg" alt="Documentation build status">
  </a>
  <a href="https://app.codecov.io/gh/FormingWorlds/PROTEUS/tree/main" target="_blank" rel="noopener">
    <img src="badges/codecov.svg" alt="Code coverage">
  </a>
  <br/>
  <a href="https://opensource.org/licenses/Apache-2.0" target="_blank" rel="noopener">
    <img src="badges/license.svg" alt="License: Apache 2.0">
  </a>
  <a href="https://proteus-framework.org" target="_blank" rel="noopener">
    <img src="badges/website.svg" alt="Website: proteus-framework.org">
  </a>
</p>

</div>

<div class="proteus-index" markdown=1>

**PROTEUS** is a modular Python framework that simulates the coupled evolution
of rocky planet atmospheres and interiors. It connects interior thermal
evolution, volatile outgassing, atmospheric radiative transfer, atmospheric
escape, and stellar evolution into a self-consistent time-stepping loop,
tracking the planet from a molten magma ocean to a solidified surface over
billions of years.

</div>

<div align="center" class="proteus-index proteus-index-img">
  <object type="image/svg+xml" data="assets/proteus_modules_schematic.svg" class="mod-diagram mod-diagram--light" aria-label="PROTEUS module schematic (light mode)">PROTEUS module schematic (light mode)</object>
  <object type="image/svg+xml" data="assets/proteus_modules_schematic_darkmode.svg" class="mod-diagram mod-diagram--dark" aria-label="PROTEUS module schematic (dark mode)">PROTEUS module schematic (dark mode)</object>
</div>

<div class="proteus-index" markdown=1>
<p style="text-align: center;"><strong>Schematic of PROTEUS components and corresponding modules.</strong></p>

## Key features

- **Modular architecture**: each physical domain (interior, atmosphere,
  escape, outgassing, stellar, orbit) has multiple interchangeable backends
  with a common interface
- **Coupled evolution**: modules exchange boundary conditions through a
  shared data bus at each timestep, enforcing mass and energy conservation
  across the full planet system
- **Adaptive time-stepping**: the simulation automatically adjusts its
  timestep to resolve rapid transitions (magma ocean solidification, escape
  episodes) while stepping efficiently through quasi-steady phases
- **Parameter studies**: built-in support for Cartesian parameter grid sweeps
  and asynchronous Bayesian optimization for inverse problems
- **Synthetic observations**: forward models for transit and eclipse spectra
  from the simulated atmospheric state

## Get started

<div class="grid cards" markdown>

-   :material-download: **Install PROTEUS**

    Set up the framework and its physics modules with the guided
    installer.

    [Installation guide](How-to/installation.md){ .md-button .md-button--primary }

-   :material-school: **New to PROTEUS?**

    Start with the quick-start tutorial using all-dummy backends (runs in under a minute).

    [Quick start tutorial](Tutorials/quick_start_dummy.md){ .md-button .md-button--primary }

-   :material-earth: **Ready for science?**

    Follow the Earth analogue tutorial for a full production run with real
    physics modules. 

    [Earth analogue tutorial](Tutorials/earth_analogue.md){ .md-button .md-button--primary}

</div>

Need the full picture? See the [get started guide](getting_started.md).

## Citation and credit

For PROTEUS, cite the [Journal of Open Source Software (JOSS) paper](https://joss.theoj.org/papers/10.21105/joss.09917) by Lichtenberg et al. (2026)[^cite-lichtenberg2026] and include an [acknowledgement](Community/CONTRIBUTING.md#how-to-cite-proteus). For each module you used, cite the papers its authors recommend (see the [bibliography](Reference/bibliography.md)). State your PROTEUS version (`proteus --version`). If [Zenodo](https://doi.org/10.5281/zenodo.21358380) lists that version, cite its DOI. The link opens the latest archived release.

## License

PROTEUS is released under the [Apache 2.0 license](https://github.com/FormingWorlds/PROTEUS/blob/main/LICENSE.txt).

!!! info "Licenses across the PROTEUS framework"
    Different components within the PROTEUS framework carry different licenses. Please find information about the use of licenses within the PROTEUS framework on the website's [license page](https://proteus-framework.org/license/).

</div>

[^cite-lichtenberg2026]: T. Lichtenberg, H. Nicholls, M. Attia, L. Soucasse, P. Bos, M. Sastre, D. J. Bower, R. Calder, L. Cesario, E. Decocq, M. R. van Dijk, M. Farhat, M. Hammond, L. Janssen, T. Kimura, I. Kisvárdai, Y. Miguel, I. Panagiotou, F. C. Pascal, R. T. Pierrehumbert, E. Postolec, B. Riegler, S. Seager, O. Shorttle, S. Smeets, H. Spreeuw, K. Stuitje, S.-M. Tsai, A. G. Ulses, *[PROTEUS: simulating the coupled interior-atmosphere evolution of rocky planets through deep time](https://doi.org/10.21105/joss.09917)*, Journal of Open Source Software, 11(128), 9917, 2026.
