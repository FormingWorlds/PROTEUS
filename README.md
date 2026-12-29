<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/FormingWorlds/PROTEUS/main/docs/assets/proteus-lockup-dark-transparent.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/FormingWorlds/PROTEUS/main/docs/assets/proteus-lockup-light-transparent.png">
    <img alt="PROTEUS framework lockup: the wordmark with the phase glyph as the O" src="https://raw.githubusercontent.com/FormingWorlds/PROTEUS/main/docs/assets/proteus-lockup-light.png" width="480">
  </picture>
</div>

<p align="center">
  <a href="https://github.com/FormingWorlds/PROTEUS/actions/workflows/coverage-baseline.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/FormingWorlds/PROTEUS/coverage-baseline.yml?branch=main&label=Unit%20Tests">
  </a>
  <a href="https://github.com/FormingWorlds/PROTEUS/actions/workflows/ci-nightly.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/FormingWorlds/PROTEUS/ci-nightly.yml?branch=main&label=Integration%20Tests">
  </a>
  <a href="https://proteus-framework.org/PROTEUS/">
    <img src="https://img.shields.io/github/actions/workflow/status/FormingWorlds/PROTEUS/docs.yaml?branch=main&label=Docs">
  </a>
  <a href="https://app.codecov.io/gh/FormingWorlds/PROTEUS/tree/main">
    <img src="https://codecov.io/gh/FormingWorlds/PROTEUS/branch/main/graph/badge.svg">
  </a>
  <br/>
  <a href="https://opensource.org/licenses/Apache-2.0">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg">
  </a>
  <a href="https://proteus-framework.org">
    <img src="https://img.shields.io/website?url=https%3A%2F%2Fproteus-framework.org&label=Website&up_message=proteus-framework.org&down_message=proteus-framework.org" />
  </a>
</p>

<p align="center"><strong>Simulate the coupled interior-atmosphere evolution of rocky planets and exoplanets through deep time.</strong></p>

PROTEUS (/ˈproʊtiəs/, PROH-tee-əs) is a modular Python framework that follows a rocky planet from a molten magma ocean to a solid surface. It couples the interior, the atmosphere, the star and the orbit of the planet in one time-stepping loop.

## Get started

Follow the [installation guide](https://proteus-framework.org/PROTEUS/How-to/installation.html), then run the [quick start](https://proteus-framework.org/PROTEUS/Tutorials/quick_start_dummy.html): a run with dummy modules that takes less than a minute. The [Earth analogue tutorial](https://proteus-framework.org/PROTEUS/Tutorials/earth_analogue.html) is a full run with Aragog, Zalmoxis, CALLIOPE and AGNI.

## Documentation

Full documentation: **[proteus-framework.org/PROTEUS](https://proteus-framework.org/PROTEUS/)**

- [Model description](https://proteus-framework.org/PROTEUS/Explanations/model.html)
- [Installation guide](https://proteus-framework.org/PROTEUS/How-to/installation.html)
- [Usage guide](https://proteus-framework.org/PROTEUS/How-to/usage.html)
- [Contributing guide](https://proteus-framework.org/PROTEUS/Community/CONTRIBUTING.html)

## Community and citation

Ask questions on the [discussions page](https://github.com/orgs/FormingWorlds/discussions) or [contact the developers](https://proteus-framework.org/PROTEUS/Community/contact.html).

For PROTEUS, cite the [Journal of Open Source Software (JOSS) paper](https://joss.theoj.org/papers/10.21105/joss.09917) by Lichtenberg et al. (2026)[^cite-lichtenberg2026]. For each module you used, cite the papers its authors recommend (see the [bibliography](https://proteus-framework.org/PROTEUS/Reference/bibliography.html)). State your PROTEUS version (`proteus --version`). If [Zenodo](https://doi.org/10.5281/zenodo.21358380) lists that version, cite its DOI. The link opens the latest archived release.

[^cite-lichtenberg2026]: T. Lichtenberg, H. Nicholls, M. Attia, L. Soucasse, P. Bos, M. Sastre, D. J. Bower, R. Calder, L. Cesario, E. Decocq, M. R. van Dijk, M. Farhat, M. Hammond, L. Janssen, T. Kimura, I. Kisvárdai, Y. Miguel, I. Panagiotou, F. C. Pascal, R. T. Pierrehumbert, E. Postolec, B. Riegler, S. Seager, O. Shorttle, S. Smeets, H. Spreeuw, K. Stuitje, S.-M. Tsai, A. G. Ulses, *[PROTEUS: simulating the coupled interior-atmosphere evolution of rocky planets through deep time](https://doi.org/10.21105/joss.09917)*, Journal of Open Source Software, 11(128), 9917, 2026.
