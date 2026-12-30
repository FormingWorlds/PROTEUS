# Bibliography

<style>
@media (max-width: 40em) {
  article:has(#how-to-cite-proteus) table thead {
    position: absolute;
    clip-path: inset(50%);
  }
  article:has(#how-to-cite-proteus) table tbody tr {
    display: grid;
    padding: .5rem .75rem;
    border-top: 1px solid var(--md-typeset-table-color);
  }
  article:has(#how-to-cite-proteus) table tbody td {
    border: 0;
    padding: .1rem 0;
  }
  article:has(#how-to-cite-proteus) table tbody td:first-child {
    font-weight: bold;
  }
}
</style>

## How to cite PROTEUS

Cite [Lichtenberg et al. (2026) in the Journal of Open Source Software](https://doi.org/10.21105/joss.09917) and report the version you used (`proteus --version`). If [Zenodo](https://doi.org/10.5281/zenodo.21358380) lists your version, cite its DOI too. The link opens the latest archived release.

The [public SciX library](https://scixplorer.org/public-libraries/EVAJ1UgWTCy2Z7TRoSmjtQ) collects papers on the development and use of PROTEUS.

??? example "BibTeX for the PROTEUS paper"

    ```bibtex
    @article{Lichtenberg_2026_JOSS,
      author = {Lichtenberg, Tim and Nicholls, Harrison and Attia, Mara and Soucasse, Laurent and Bos, Patrick and Sastre, Mariana and Bower, Dan J. and Calder, Robb and Cesario, Lorenzo and Decocq, Emeline and van Dijk, Marijn R. and Farhat, Mohammad and Hammond, Mark and Janssen, Leoni and Kimura, Tadahiro and Kisvárdai, Imre and Miguel, Yamila and Panagiotou, Ioannis and Pascal, Flavia C. and Pierrehumbert, Raymond T. and Postolec, Emma and Riegler, Ben and Seager, Sara and Shorttle, Oliver and Smeets, Stef and Spreeuw, Hanno and Stuitje, Karen and Tsai, Shang-Min and Ulses, Anna Grace},
      title = {{PROTEUS: simulating the coupled interior-atmosphere evolution of rocky planets through deep time}},
      journal = {Journal of Open Source Software},
      year = {2026},
      volume = {11},
      number = {128},
      pages = {9917},
      doi = {10.21105/joss.09917}
    }
    ```

??? example "BibTeX for all papers on this page"

    [Download the BibTeX file](proteus.bib), which has one entry for each paper in these sections:

    1. PROTEUS
    2. Papers for each module
    3. Data and methods selected by settings
    4. Works that describe or further develop PROTEUS
    5. Works that use PROTEUS

## Papers to cite for each module

Use your run configuration to identify the modules you used. For example, a run with AGNI and SOCRATES uses both the climate model and the radiative transfer code. Cite both rows. For a software repository, give the version or commit you used.

| Module | Role in PROTEUS | What to cite |
| --- | --- | --- |
| [Zalmoxis](https://github.com/FormingWorlds/Zalmoxis) | Radius, gravity and density profiles | [Lichtenberg et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2609.23091) |
| [SPIDER](https://github.com/FormingWorlds/SPIDER) | Interior structure and mantle evolution | [Software](https://github.com/FormingWorlds/SPIDER/blob/main/CITATION.cff), [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004), [Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004), [Bower et al. (2019)](https://doi.org/10.1051/0004-6361/201935710), [Bower et al. (2022)](https://doi.org/10.3847/PSJ/ac5fb1)<br>For PALEOS, [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| [Aragog](https://github.com/FormingWorlds/aragog) | Heat transport in the mantle and core | [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004)<br>For the coupling, [Lichtenberg et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2609.23091)<br>For PALEOS, [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| [Boundary model](config/interior.md) | Mantle energy balance in a single reservoir | [Schaefer et al. (2016)](https://doi.org/10.3847/0004-637X/829/2/63) |
| [AGNI](https://github.com/nichollsh/AGNI) | Radiative and convective heat transport | [Nicholls et al. (2025a), MNRAS](https://doi.org/10.1093/mnras/stae2772), [Nicholls et al. (2025), JOSS](https://doi.org/10.21105/joss.07726), [Nicholls et al. (2026), NatAs](https://doi.org/10.1038/s41550-026-02815-8) |
| [JANUS](https://github.com/FormingWorlds/JANUS) | Multispecies pseudoadiabatic profiles | [Graham et al. (2021)](https://doi.org/10.3847/PSJ/ac214c), [Lichtenberg et al. (2021)](https://doi.org/10.1029/2020JE006711), [Nicholls et al. (2024)](https://doi.org/10.1029/2024JE008576) |
| [SOCRATES](https://github.com/FormingWorlds/SOCRATES) | Radiative transfer in AGNI and JANUS | [Edwards & Slingo (1996)](https://doi.org/10.1002/qj.49712253107), [Edwards (1996)](https://doi.org/10.1175/1520-0469%281996%29053%3C1921:ECOIFA%3E2.0.CO;2), [Manners (2024)](https://doi.org/10.1063/5.0185476) |
| [VULCAN](https://github.com/FormingWorlds/VULCAN) | Chemical kinetics and photochemistry after a run | [Tsai et al. (2017)](https://doi.org/10.3847/1538-4365/228/2/20), [Tsai et al. (2021)](https://doi.org/10.3847/1538-4357/ac29bc) |
| [MORS](https://github.com/FormingWorlds/MORS) | Stellar rotation, luminosity and XUV emission | [Johnstone et al. (2021)](https://doi.org/10.1051/0004-6361/202038407)<br>For `tracks = "spada"`, [Spada et al. (2013)](https://doi.org/10.1088/0004-637X/776/2/87)<br>For `tracks = "baraffe"`, [Baraffe et al. (2015)](https://doi.org/10.1051/0004-6361/201425481) |
| [ZEPHYRUS](https://github.com/FormingWorlds/ZEPHYRUS) | Atmospheric escape and impact erosion | [Postolec et al. (2026), A&A](https://doi.org/10.1051/0004-6361/202659336), [ZEPHYRUS repository](https://github.com/FormingWorlds/ZEPHYRUS) |
| [CALLIOPE](https://github.com/FormingWorlds/CALLIOPE) | Equilibrium between the melt and atmosphere | [Bower et al. (2019)](https://doi.org/10.1051/0004-6361/201935710), [Bower et al. (2022)](https://doi.org/10.3847/PSJ/ac5fb1), [Shorttle et al. (2024)](https://doi.org/10.3847/2041-8213/ad206e), [Nicholls et al. (2024)](https://doi.org/10.1029/2024JE008576), [Nicholls et al. (2026), NatAs](https://doi.org/10.1038/s41550-026-02815-8) |
| [atmodeller](https://github.com/FormingWorlds/atmodeller) | Chemical equilibrium and volatile partitioning | [Bower et al. (2025)](https://doi.org/10.3847/1538-4357/ae1479)<br>For the coupling, [Lichtenberg et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2609.23091)<br>For version 2, also cite the second paper in the [README](https://github.com/FormingWorlds/atmodeller/blob/main/README.md#citation). |
| [LavAtmos](https://github.com/FormingWorlds/LavAtmos) | Rock vapour above a silicate melt | [van Buchem et al. (2023)](https://doi.org/10.1111/maps.13994), [van Buchem et al. (2025)](https://doi.org/10.1051/0004-6361/202450992) |
| [Obliqua](https://github.com/FormingWorlds/Obliqua) | Tides in solid, partially molten and fluid layers | [van Dijk et al. (2026), PSJ](https://doi.org/10.3847/PSJ/ae5928), [van Dijk et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2612.21882) |
| [LovePy](https://github.com/nichollsh/LovePy) | Tides in a viscoelastic interior | [Hay & Matsuyama (2019)](https://doi.org/10.3847/1538-4357/ab0c21), [Nicholls et al. (2025b), MNRAS](https://doi.org/10.1093/mnras/staf1167) |
| [PROTEUS orbits](../Explanations/orbit.md) | Changes in orbital elements and spin | [van Dijk et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2612.21882) |
| [Morrigan](https://github.com/FormingWorlds/Morrigan) | Accretion through giant impacts | [Kimura et al. (2025)](https://doi.org/10.3847/1538-4357/ade992) |
| [Impact timeline](config/accretion.md) | Impacts at times supplied in a file | [Lichtenberg et al. (2026), JOSS](https://doi.org/10.21105/joss.09917) |
| [petitRADTRANS](https://petitradtrans.readthedocs.io/) | Transit and emission spectra | [Mollière et al. (2019)](https://doi.org/10.1051/0004-6361/201935470), for version 3 and later [Blain et al. (2024)](https://doi.org/10.21105/joss.07028) |
| [PandExo](https://natashabatalha.github.io/PandExo/) | Simulated JWST noise | [Batalha et al. (2017)](https://doi.org/10.1088/1538-3873/aa65b0) |
| [Parameter inference](../How-to/inference.md) | Bayesian optimisation with `proteus infer` | [Nicholls et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2607.25845) |
| [Dummy modules](../Explanations/dummy_modules.md) | Simplified models for controlled comparisons | [Lichtenberg et al. (2026), JOSS](https://doi.org/10.21105/joss.09917) |

## Data and methods selected by your settings

Cite only the choices that enter your calculation. A default value in an inactive module does not count. The first column gives the configuration section for short keys.

* With `planet.temperature_mode = "accretion"`, Zalmoxis uses the accretion energy budget. The dummy structure takes the core boundary temperature from the silicate melting curve.
* The settings in `[planet.interior_chem]` apply only with `planet.fO2_source = "from_mantle_redox"`.
* `redox_dV_eos` applies if `metal_saturation` or `fO2_pressure_term` is true. The choice of `feo_volume` matters only with `metal_saturation = true`.
* The melting curve and boundary layer in the Aragog core model apply with `interior_energetics.aragog.core_bc = "core_module"`.
* Cite the elastic profile for tides with Obliqua or LovePy.
* For impact erosion, the two laws apply with `accretion.atmloss_module = "zephyrus"`.
* For `escape.zephyrus.scheme = "dispatcher"`, check which escape regimes occurred in the run. Only this scheme uses `fractionate`.
* MORS uses `rot_pcntle` only with `tracks = "spada"`.
* MORS defaults to `spectrum_source = "phoenix"`. With `"none"` and no custom file, it looks for `star_name` in MUSCLES, solar and Named data, in that order. Cite the source of the file you used.

See the [CALLIOPE references](https://github.com/FormingWorlds/CALLIOPE/blob/main/docs/Reference/publications.md) for its solubility laws and equilibrium constants. The configuration pages for [the interior](config/interior.md) and [the atmosphere](config/atmosphere.md) give the sources for individual constants. The [reference data](data.md) page identifies the archived files. For observed stellar spectra, find your star in the [catalogue](data.md#muscles-mega-muscles-spectra) and cite the [data release and relevant papers](https://archive.stsci.edu/hlsp/muscles).

For `atmos_clim.spectral_group`, use the [SOCRATES list for your spectral file](https://github.com/FormingWorlds/SOCRATES/blob/main/docs/Reference/proteus_spectral_file_reference.md) to identify the line lists and continuum data. The table gives the continuum sources for the default file.

For atmodeller, match each gas to its solubility law and equation of state. The [example configuration](https://github.com/FormingWorlds/PROTEUS/blob/main/input/all_options.toml) lists keys for each gas. For other keys, cite the source given by atmodeller.

For `interior_struct.melting_dir`, cite the curve that the solver reads. When Zalmoxis uses PALEOS silicate, it takes the liquidus from PALEOS even in a mixture. This applies to `PALEOS:`, `PALEOS-2phase:`, `PALEOS-API:` and `PALEOS-API-2phase:`. The [melting curve reference](melting_curves.md) lists the names for tables you generate locally.

| Model or process | Setting and choice | Source |
| --- | --- | --- |
| Initial state | `planet.temperature_mode`<br>= `accretion` | With `interior_struct.module = "zalmoxis"`, [White & Li (2025)](https://doi.org/10.1029/2024JE008550)<br>With `dummy`, [Noack & Lasbleis (2020)](https://doi.org/10.1051/0004-6361/202037723) |
| Structure | `interior_struct.module`<br>= `dummy` | Analytic mass and radius relations<br>[Noack & Lasbleis (2020)](https://doi.org/10.1051/0004-6361/202037723) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>= `PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O` | Iron, silicate or water tables<br>[Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>= `PALEOS-API:iron`, `PALEOS-API:MgSiO3`, `PALEOS-API:H2O` | PALEOS tables from the API<br>[Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `mantle_eos`<br>= `PALEOS-2phase:MgSiO3`, `PALEOS-2phase:MgSiO3-highres`, `PALEOS-API-2phase:MgSiO3` | Separate tables for solid and liquid silicate<br>[Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>= `Seager2007:iron`, `Seager2007:MgSiO3`, `Seager2007:H2O` | Iron, silicate or water tables<br>[Seager et al. (2007)](https://doi.org/10.1086/521346) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>= `Analytic:iron`, `Analytic:MgSiO3`, `Analytic:H2O` | Analytic fits<br>[Seager et al. (2007)](https://doi.org/10.1086/521346) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `mantle_eos`<br>= `WolfBower2018:MgSiO3`, `RTPress100TPa:MgSiO3` | Silicate melt, [Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004)<br>Solid density, [Mosenfelder et al. (2009)](https://doi.org/10.1029/2008JB005900) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `dry_mantle`<br>= `false` | Dissolved water, [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790)<br>Hydrogen density and miscibility in silicate, [Chabrier et al. (2019)](https://doi.org/10.3847/1538-4357/aaf99f), [Rogers et al. (2025)](https://doi.org/10.1093/mnras/staf1940)<br>For hydrogen and water miscibility in the same layer, also [Gupta et al. (2025)](https://doi.org/10.3847/2041-8213/adb631) |
| Zalmoxis<br>`[interior_struct.zalmoxis]` | `mantle_eos`<br>with PALEOS silicate, alone or in a mixture | Silicate liquidus and the default solidus ratio<br>[Belonoshko et al. (2005)](https://doi.org/10.1103/PhysRevLett.94.195701), [Fei et al. (2021)](https://doi.org/10.1038/s41467-021-21170-y), [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076)<br>Default Debye temperature for bridgmanite entropy, [Stixrude & Lithgow-Bertelloni (2024)](https://doi.org/10.1093/gji/ggae126) |
| SPIDER or Aragog | `interior_struct.eos_dir`<br>= `WolfBower2018_MgSiO3` | Tabulated mantle properties<br>[Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `Monteux+600`, `Monteux-600`, `monteux_2016` | Monteux curves<br>[Monteux et al. (2016)](https://doi.org/10.1016/j.epsl.2016.05.010) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `Wolf_Bower+2018`, `wolf_bower_2018` | Wolf and Bower curves<br>[Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `andrault_2011` | Chondritic mantle<br>[Andrault et al. (2011)](https://doi.org/10.1016/j.epsl.2011.02.006) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `katz_2003` | Water correction to the dry curve<br>[Katz et al. (2003)](https://doi.org/10.1029/2002GC000433), [Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `hirschmann_2000` | Quadratic form with the coefficients of Katz et al.<br>[Hirschmann (2000)](https://doi.org/10.1029/2000GC000070), [Katz et al. (2003)](https://doi.org/10.1029/2002GC000433) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `fei_2021` | High-pressure melting<br>[Fei et al. (2021)](https://doi.org/10.1038/s41467-021-21170-y)<br>Solidus from the liquidus, [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `belonoshko_2005` | Silicate melting<br>[Belonoshko et al. (2005)](https://doi.org/10.1103/PhysRevLett.94.195701)<br>Solidus from the liquidus, [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `fiquet_2010` | Peridotite<br>[Fiquet et al. (2010)](https://doi.org/10.1126/science.1192448)<br>Solidus from the liquidus, [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `stixrude_2014` | Super-Earth mantles<br>[Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves<br>`[interior_struct]` | `melting_dir`<br>= `lin_2024` | Deep mantle melting<br>[Lin et al. (2024)](https://doi.org/10.1038/s41561-024-01495-1)<br>Dry solidus, [Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004)<br>Liquidus from the solidus, [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Aragog | `interior_energetics.aragog.rheology.enabled`<br>= `true` | Viscosity of the solid mantle<br>[Yamazaki & Karato (2001)](https://doi.org/10.2138/am-2001-0401), [Abe (1997)](https://doi.org/10.1016/S0031-9201%2896%2903229-3)<br>Stagnant lid and its yielding<br>[Solomatov (1995)](https://doi.org/10.1063/1.868624), [Moresi & Solomatov (1998)](https://doi.org/10.1046/j.1365-246X.1998.00521.x), [Tackley (2000)](https://doi.org/10.1029/2000GC000036), [Foley & Bercovici (2014)](https://doi.org/10.1093/gji/ggu275), [Foley & Becker (2009)](https://doi.org/10.1029/2009GC002378)<br>[Sources for individual constants](https://github.com/FormingWorlds/aragog/blob/main/docs/Explanations/solid_state_convection.md) |
| Core temperature | `interior_energetics.aragog.core_module.adiabat_mode`<br>= `power_law` | Liquid iron data for the default fit in Zalmoxis or the Aragog core energy budget<br>[Li et al. (2022)](https://doi.org/10.1029/2021JE007015) |
| Aragog core<br>`[interior_energetics.aragog.core_module]` | `melting_curve`<br>= `iron` | Iron melting with a correction for light elements<br>[Anzellini et al. (2013)](https://doi.org/10.1126/science.1233514), [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Aragog core<br>`[interior_energetics.aragog.core_module]` | `melting_curve`<br>= `quadratic` | Quadratic iron melting law<br>[Nimmo (2015)](https://doi.org/10.1016/b978-0-444-53802-4.00160-3) |
| Aragog core<br>`[interior_energetics.aragog.core_module]` | `ra_crit_cmb`<br>= `eq16`, `phase` | Lower thermal boundary layer (`eq16` and the solid limit of `phase`)<br>[Thiriet et al. (2019)](https://doi.org/10.1016/j.pepi.2018.11.003), [Deschamps & Sotin (2000)](https://doi.org/10.1046/j.1365-246x.2000.00228.x)<br>For `phase`, also [Miyazaki & Korenaga (2019)](https://doi.org/10.1029/2018JB016928) |
| Aragog<br>`[interior_energetics.aragog]` | `separation_buoyancy`<br>= `mixture` | Melt segregation relative to the mixture<br>[McKenzie (1984)](https://doi.org/10.1093/petrology/25.3.713) |
| Rheology<br>`[interior_energetics]` | `rheology_elastic_prf`<br>= `kervazo` | Elastic response of partially molten rock<br>[Kervazo et al. (2021)](https://doi.org/10.1051/0004-6361/202039433) |
| Boundary model<br>`[interior_energetics.boundary]` | `tidal_viscosity`<br>= `kervazo` | Shell viscosity from the melt fraction<br>[Kervazo et al. (2021)](https://doi.org/10.1051/0004-6361/202039433) |
| Redox | `planet.fO2_source`<br>= `from_mantle_redox` | Oxidation state as the mantle crystallises<br>[Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262), [Hirschmann (2022)](https://doi.org/10.1016/j.gca.2022.04.005), [Hirschmann (2021)](https://doi.org/10.1016/j.gca.2021.08.039) |
| Melt chemistry<br>`[planet.interior_chem]` | `partition_coefficients`<br>= `mgsio3`, `bulk_BSE` | Mineral or bulk partition coefficients for iron<br>[Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262) |
| Melt chemistry<br>`[planet.interior_chem]` | `partition_coefficients`<br>= `mgsio3_kd` | Iron exchange in bridgmanite and post-perovskite<br>[Dragulet & Stixrude (2024)](https://doi.org/10.1029/2023GL107979), [Dragulet & Stixrude (2026)](https://doi.org/10.48550/arXiv.2609.13527) |
| Melt chemistry<br>`[planet.interior_chem]` | `redox_dV_eos`<br>= `deng2020`, `keane_table` | Melt volumes or the data for the fit<br>[Deng et al. (2020)](https://doi.org/10.1038/s41467-020-15757-0)<br>Cold curve for `keane_table`, [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Melt chemistry<br>`[planet.interior_chem]` | `feo_volume`<br>= `komabayashi2014` | Liquid iron and FeO volumes<br>[Komabayashi (2014)](https://doi.org/10.1002/2014JB010980), [Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262) |
| Melt chemistry<br>`[planet.interior_chem]` | `feo_volume`<br>= `lange_carmichael` | Alternative liquid FeO volume<br>[Lange & Carmichael (1987)](https://doi.org/10.1016/0016-7037%2887%2990368-1)<br>Liquid iron, [Komabayashi (2014)](https://doi.org/10.1002/2014JB010980)<br>Compression of FeO, [Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262) |
| Outgassing<br>`[outgas.calliope]` | `include_He`, `include_Ne`, `include_Ar`, `include_Kr`, `include_Xe`<br>= `true` | Solubility of each enabled noble gas with a positive budget<br>[Jambon et al. (1986)](https://doi.org/10.1016/0016-7037%2886%2990193-6) |
| Outgassing | `outgas.module`<br>= `atmodeller` | Solubility of each noble gas above the amount threshold<br>[Jambon et al. (1986)](https://doi.org/10.1016/0016-7037%2886%2990193-6) |
| Outgassing | `outgas.module`<br>= `calliope` | Iron and wüstite reference at all temperatures<br>[Hirschmann (2021)](https://doi.org/10.1016/j.gca.2021.08.039) |
| atmodeller | `planet.fO2_source`<br>= `from_mantle_redox`, `user_constant`, `from_O_budget` | Iron and wüstite reference for mantle redox and derived offsets at all temperatures. For a constant offset or the initial oxygen budget with `planet.elements.O_mode = "ic_chemistry"`, use this reference from 1000 K.<br>[Hirschmann (2021)](https://doi.org/10.1016/j.gca.2021.08.039) |
| Outgassing | `outgas.trap_mode`<br>= `front`, `layers` | Volatiles retained in crystals and trapped melt<br>[Sim et al. (2024)](https://doi.org/10.1029/2024JE008346), [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004)<br>For drainage with `layers`, also [Miyazaki & Korenaga (2019)](https://doi.org/10.1029/2018JB016928) |
| Outgassing | `outgas.trap_mixing`<br>= `true` | Mixing between mush and ocean in the layer scheme<br>[Miyazaki (2026)](https://doi.org/10.48550/arXiv.2612.07971) |
| LavAtmos | `outgas.vapourise`<br>= `true` | MELTS thermodynamics of the surface melt<br>[Ghiorso & Sack (1995)](https://doi.org/10.1007/BF00307281) |
| LavAtmos | `outgas.vapourise`<br>= `true` | For equilibrium chemistry with FastChem 3.1.x, [Kitzmann et al. (2024)](https://doi.org/10.1093/mnras/stad3515), [Stock et al. (2022)](https://doi.org/10.1093/mnras/stac2623)<br>FastChem 4, [Kitzmann et al. (2026)](https://doi.org/10.1051/0004-6361/202660994) |
| LavAtmos<br>`[outgas.lavatmos]` | `fO2_buffer_model`<br>= `oneill` | Liquid FeO reference<br>[O'Neill & Eggins (2002)](https://doi.org/10.1016/S0009-2541%2801%2900414-4) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_H2O`<br>= `H2O_peridotite_sossi23` | Water in peridotite<br>[Sossi et al. (2023)](https://doi.org/10.1016/j.epsl.2022.117894) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_CO2`<br>= `CO2_basalt_dixon95` | Carbon dioxide in basalt<br>[Dixon et al. (1995)](https://doi.org/10.1093/oxfordjournals.petrology.a037267) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_H2`<br>= `H2_basalt_hirschmann12` | Hydrogen in basalt<br>[Hirschmann et al. (2012)](https://doi.org/10.1016/j.epsl.2012.06.031) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_N2`<br>= `N2_basalt_dasgupta22` | Nitrogen in basalt<br>[Dasgupta et al. (2022)](https://doi.org/10.1016/j.gca.2022.09.012) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_S2`<br>= `S2_sulfide_basalt_boulliung23` | Sulphide in basalt<br>[Boulliung & Wood (2023)](https://doi.org/10.1007/s00410-023-02033-9) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_CO`<br>= `CO_basalt_yoshioka19` | Carbon monoxide in basalt<br>[Yoshioka et al. (2019)](https://doi.org/10.1016/j.gca.2019.06.007) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_CH4`<br>= `CH4_basalt_ardia13` | Methane in basalt<br>[Ardia et al. (2013)](https://doi.org/10.1016/j.gca.2013.03.028) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_H2O`<br>= `H2O_basalt_dixon95` | Water in basalt<br>[Dixon et al. (1995)](https://doi.org/10.1093/oxfordjournals.petrology.a037267) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_H2`<br>= `H2_chachan18` | Hydrogen solubility<br>[Chachan & Stevenson (2018)](https://doi.org/10.3847/1538-4357/aaa459) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_N2`<br>= `N2_basalt_libourel03` | Nitrogen in basalt<br>[Libourel et al. (2003)](https://doi.org/10.1016/S0016-7037%2803%2900259-X) |
| atmodeller<br>`[outgas.atmodeller]` | `solubility_CO`<br>= `CO_basalt_armstrong15` | Carbon monoxide in basalt<br>[Armstrong et al. (2015)](https://doi.org/10.1016/j.gca.2015.07.007) |
| atmodeller<br>`[outgas.atmodeller]` | `eos_H2O`, `eos_H2`, `eos_O2`<br>= `H2O_zhang09`, `H2_zhang09`, `O2_zhang09` | Real gas equations of state for these and other species with the same suffix<br>[Zhang & Duan (2009)](https://doi.org/10.1016/j.gca.2009.01.021) |
| atmodeller<br>`[outgas.atmodeller]` | `eos_H2O`, `eos_CO2`<br>= `H2O_cork_holland98`, `CO2_cork_holland98` | Water and carbon dioxide fugacities<br>[Holland & Powell (1998)](https://doi.org/10.1111/j.1525-1314.1998.00140.x) |
| atmodeller<br>`[outgas.atmodeller]` | `eos_CH4`, `eos_CO`, `eos_N2`<br>= `CH4_cork_cs_holland91`, `CO_cork_cs_holland91`, `N2_cork_cs_holland91` | Corresponding states for methane, carbon monoxide and nitrogen<br>[Holland & Powell (1991)](https://doi.org/10.1007/BF00306484) |
| atmodeller<br>`[outgas.atmodeller]` | `eos_S2`, `eos_H2S`<br>= `S2_cork_cs_holland11`, `H2S_cork_cs_holland11` | Corresponding states for sulphur and hydrogen sulphide<br>[Holland & Powell (1991)](https://doi.org/10.1007/BF00306484), [Holland & Powell (2011)](https://doi.org/10.1111/j.1525-1314.2010.00923.x) |
| atmodeller<br>`[outgas.atmodeller]` | `eos_H2`, `eos_He`<br>= `H2_chabrier21`, `He_chabrier21` | Hydrogen and helium tables<br>[Chabrier & Debras (2021)](https://doi.org/10.3847/1538-4357/abfc48) |
| atmodeller | `planet.fO2_source`<br>= `user_constant`, or `from_O_budget` at the initial step with `planet.elements.O_mode = "ic_chemistry"` | Iron and wüstite reference for the imposed offset below 1000 K<br>[O'Neill & Pownceby (1993)](https://doi.org/10.1007/BF01046533), [Hirschmann et al. (2008)](https://doi.org/10.1029/2007GC001894) |
| Atmosphere | `atmos_clim.spectral_group`<br>= `Proudspire` | Water continuum and collision-induced absorption<br>[Mlawer et al. (2012)](https://doi.org/10.1098/rsta.2011.0295), [Terragni et al. (2025)](https://doi.org/10.1016/j.jqsrt.2025.109631) |
| Atmosphere | `atmos_clim.overlap_method`<br>= `ee`, `rorr`, `ro` | Comparison of methods for overlapping gas absorption<br>[Amundsen et al. (2017)](https://doi.org/10.1051/0004-6361/201629322) |
| AGNI<br>`[atmos_clim.agni]` | `surf_material`<br>= a spectrum such as `lunarmarebasalt.dat` | Surface reflectance<br>[Hammond et al. (2025)](https://doi.org/10.3847/2041-8213/ada0bc) |
| AGNI<br>`[atmos_clim.agni]` | `chemistry`<br>= `eq` | FastChem 3.1.x, [Kitzmann et al. (2024)](https://doi.org/10.1093/mnras/stad3515), [Stock et al. (2022)](https://doi.org/10.1093/mnras/stac2623)<br>FastChem 4, [Kitzmann et al. (2026)](https://doi.org/10.1051/0004-6361/202660994) |
| VULCAN | `atmos_chem.module`<br>= `vulcan` | Bundled FastChem 2, when used<br>[Stock et al. (2022)](https://doi.org/10.1093/mnras/stac2623) |
| MORS<br>`[star.mors]` | `rot_pcntle`<br>= a rotation percentile | For the rotation measurements, cite the sources in Table 1 of the following paper<br>[Johnstone et al. (2021)](https://doi.org/10.1051/0004-6361/202038407) |
| MORS<br>`[star.mors]` | `tracks`<br>= `spada` | Stellar evolution tracks<br>[Spada et al. (2013)](https://doi.org/10.1088/0004-637X/776/2/87) |
| MORS<br>`[star.mors]` | `tracks`<br>= `baraffe` | Low-mass stellar tracks<br>[Baraffe et al. (2015)](https://doi.org/10.1051/0004-6361/201425481) |
| MORS<br>`[star.mors]` | `spectrum_source`<br>= `solar` | Modern and historical solar spectra<br>[Gueymard (2004)](https://doi.org/10.1016/j.solener.2003.08.039), [Claire et al. (2012)](https://doi.org/10.1088/0004-637X/757/1/95) |
| MORS<br>`[star.mors]` | `spectrum_source`<br>= `phoenix` | Synthetic stellar spectra<br>[Husser et al. (2013)](https://doi.org/10.1051/0004-6361/201219058) |
| MORS<br>`[star.mors]` | `spectrum_source`<br>= `muscles` | MUSCLES spectra<br>[France et al. (2016)](https://doi.org/10.3847/0004-637X/820/2/89), [Youngblood et al. (2016)](https://doi.org/10.3847/0004-637X/824/2/101), [Loyd et al. (2016)](https://doi.org/10.3847/0004-637X/824/2/102) |
| MORS<br>`[star.mors]` | `spectrum_source`<br>= `muscles` | Mega-MUSCLES survey<br>[Wilson et al. (2025)](https://doi.org/10.3847/1538-4357/ad9251) |
| MORS<br>`[star.mors]` | `spectrum_source`<br>= `muscles` | MUSCLES extension for transmission spectroscopy<br>[Behr et al. (2023)](https://doi.org/10.3847/1538-3881/acdb70) |
| MORS<br>`[star.mors]` | `star_name`<br>= `trappist-1` | Mega-MUSCLES spectrum of TRAPPIST-1<br>[Wilson et al. (2021)](https://doi.org/10.3847/1538-4357/abe771) |
| Star<br>`[star.dummy]` | `star.module` = `dummy`<br>`calculate_radius` = `true`<br>`radius` = `"none"` | Mass and radius, [Demircan & Kahraman (1991)](https://doi.org/10.1007/BF00639097)<br>Mass and luminosity, [Eker et al. (2015)](https://doi.org/10.1088/0004-6256/149/4/131) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher` | Boil-off, wind temperature and onset<br>[Owen & Wu (2016b)](https://doi.org/10.3847/0004-637X/817/2/107), [Misener et al. (2025)](https://doi.org/10.3847/1538-4357/ada777), [Fossati et al. (2017)](https://doi.org/10.1051/0004-6361/201629716)<br>Wind cooling, [Johnstone et al. (2018)](https://doi.org/10.1051/0004-6361/201832776), [Nakayama et al. (2022)](https://doi.org/10.3847/1538-4357/ac86ca) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher`, `el` | Energy-limited wind<br>[Watson et al. (1981)](https://doi.org/10.1016/0019-1035%2881%2990101-9) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher` | Recombination-limited wind<br>[Murray-Clay et al. (2009)](https://doi.org/10.1088/0004-637X/693/1/23) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher` | Photon-limited wind<br>[Owen & Alvarez (2016a)](https://doi.org/10.3847/0004-637X/816/1/34) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher` | Jeans escape, diffusion and the transition to a fluid wind<br>[Volkov et al. (2011)](https://doi.org/10.1063/1.3592253), [Yelle (2024)](https://doi.org/10.1016/j.icarus.2024.116099), [Chatterjee & Pierrehumbert (2026)](https://doi.org/10.3847/1538-4357/ae2ffa) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `scheme`<br>= `dispatcher` | Roche lobe overflow and the Hill limit<br>[Jackson et al. (2017)](https://doi.org/10.3847/1538-4357/835/2/145), [Owen & Jackson (2012)](https://doi.org/10.1111/j.1365-2966.2012.21481.x) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `fractionate`<br>= `true` | Elemental fractionation and binary diffusion in a hydrodynamic wind<br>[Hunten et al. (1987)](https://doi.org/10.1016/0019-1035%2887%2990022-4), [Zahnle et al. (1990)](https://doi.org/10.1016/0019-1035%2890%2990050-J), [Zahnle & Kasting (1986)](https://doi.org/10.1016/0019-1035%2886%2990051-5), [Zahnle & Kasting (2023)](https://doi.org/10.1016/j.gca.2023.09.023) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `base_method`<br>= `lopez` | XUV absorption level<br>[Lopez (2017)](https://doi.org/10.1093/mnras/stx1558) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `efficiency_mode`<br>= `caldiroli` | Experimental escape efficiency<br>[Caldiroli et al. (2022)](https://doi.org/10.1051/0004-6361/202142763) |
| ZEPHYRUS<br>`[escape.zephyrus]` | `tidal`<br>= `true`, `none` | Tidal correction for `true`, or for `none` with `scheme = "dispatcher"`<br>[Erkaev et al. (2007)](https://doi.org/10.1051/0004-6361:20066929) |
| Accretion<br>`[accretion]` | `atmloss_law`<br>= `roche2026` | Atmospheric erosion by impacts<br>[Roche et al. (2026)](https://doi.org/10.3847/2041-8213/aeb26a) |
| Accretion<br>`[accretion]` | `atmloss_law`<br>= `kegerreis2020` | Atmospheric erosion by impacts<br>[Kegerreis et al. (2020)](https://doi.org/10.3847/2041-8213/abb5fb) |
| Obliqua<br>`[orbit.obliqua]` | `module_solid`<br>= `solid1d` | Radial integration of the solid tide<br>[Hay et al. (2025)](https://doi.org/10.1098/rspa.2025.0607) |
| Tides | `orbit.module`<br>= `dummy` | Prescribed tidal heat<br>[van Dijk et al. (2026), PSJ](https://doi.org/10.3847/PSJ/ae5928) |
| Orbit<br>`[orbit]` | `star_planet_model`<br>= `sp0d` | Tides with synchronous rotation<br>[Driscoll & Barnes (2015)](https://doi.org/10.1089/ast.2015.1325) |
| Orbit<br>`[orbit]` | `star_planet_model`<br>= `sp1d` | Vectorial tidal evolution<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3) |
| Orbit<br>`[orbit]` | `star_planet_model`<br>= `parameterized` | Prescribed migration<br>[Postolec et al. (2026), arXiv](https://doi.org/10.48550/arXiv.2609.03144) |
| Orbit<br>`[orbit]` | `planet_satellite_model`<br>= `ps0d` | Satellite migration and planetary spin<br>[Korenaga (2023)](https://doi.org/10.1016/j.icarus.2023.115564) |
| Orbit<br>`[orbit]` | `planet_satellite_model`<br>= `ps1d` | Vectorial tidal evolution<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3) |
| Orbit<br>`[orbit]` | `planet_satellite_model`<br>= `ps1d_evec` | Satellite tides with evection<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3), [Rufu & Canup (2020)](https://doi.org/10.1029/2019JE006312) |

## Works that describe or further develop PROTEUS

* Lichtenberg et al. (2026, _Journal of Open Source Software_, 11(128), 9917). The PROTEUS framework and its modules. [doi:10.21105/joss.09917](https://doi.org/10.21105/joss.09917) | [PDF](https://joss.theoj.org/papers/10.21105/joss.09917.pdf)
* van Dijk et al. (2026, _arXiv e-prints_). Obliqua couples multiphase tides to the evolution of the Earth and Moon. [doi:10.48550/arXiv.2612.21882](https://doi.org/10.48550/arXiv.2612.21882) | [arXiv PDF](https://arxiv.org/pdf/2612.21882)
* Lichtenberg et al. (2026, _arXiv e-prints_). A coupled model of how super-Earths contract as their mantles crystallise. [doi:10.48550/arXiv.2609.23091](https://doi.org/10.48550/arXiv.2609.23091) | [arXiv PDF](https://arxiv.org/pdf/2609.23091)
* Sastre et al. (2026, _Astronomy and Astrophysics_). Melting curves that depend on oxygen fugacity. [doi:10.1051/0004-6361/202660017](https://doi.org/10.1051/0004-6361/202660017) | [arXiv PDF](https://arxiv.org/pdf/2606.20249)
* Nicholls et al. (2026, _arXiv e-prints_). Asynchronous Bayesian optimisation for inference from planetary lifetimes. [doi:10.48550/arXiv.2607.25845](https://doi.org/10.48550/arXiv.2607.25845) | [arXiv PDF](https://arxiv.org/pdf/2607.25845)
* Nicholls et al. (2025a, _Monthly Notices of the Royal Astronomical Society_). A radiative-convective model for atmospheres above magma oceans. [doi:10.1093/mnras/stae2772](https://doi.org/10.1093/mnras/stae2772) | [arXiv PDF](https://arxiv.org/pdf/2412.11987)
* Nicholls et al. (2024, _Journal of Geophysical Research (Planets)_). Coupled evolution of the interior and atmosphere across mantle redox states. [doi:10.1029/2024JE008576](https://doi.org/10.1029/2024JE008576) | [arXiv PDF](https://arxiv.org/pdf/2411.19137)
* Lichtenberg et al. (2021, _Journal of Geophysical Research (Planets)_). A vertically resolved model of magma oceans and their early atmospheres. [doi:10.1029/2020JE006711](https://doi.org/10.1029/2020JE006711) | [arXiv PDF](https://arxiv.org/pdf/2101.10991)

## Works that use PROTEUS

* Postolec et al. (2026, _Astronomy and Astrophysics_). Outgassing and atmospheric escape on young molten rocky planets. [doi:10.1051/0004-6361/202659336](https://doi.org/10.1051/0004-6361/202659336) | [arXiv PDF](https://arxiv.org/pdf/2607.15011)
* Nicholls et al. (2026, _The Planetary Science Journal_). The CHILI comparison of magma ocean evolution on Earth and Venus. [doi:10.3847/PSJ/aec929](https://doi.org/10.3847/PSJ/aec929) | [arXiv PDF](https://arxiv.org/pdf/2606.24757)
* Zhan et al. (2026, _arXiv e-prints_). A test of the global mean approximation against a 3D climate model. [doi:10.48550/arXiv.2612.10923](https://doi.org/10.48550/arXiv.2612.10923) | [arXiv PDF](https://arxiv.org/pdf/2612.10923)
* Panagiotou et al. (2026, _Astronomy and Astrophysics_). Sulphur photochemistry as a tracer of mantle redox state. [doi:10.1051/0004-6361/202662013](https://doi.org/10.1051/0004-6361/202662013) | [arXiv PDF](https://arxiv.org/pdf/2607.15204)
* Sastre et al. (2026, _The Astrophysical Journal_). Predictions for the lava planets in Hell of a Survey. [doi:10.3847/1538-4357/aeb6d9](https://doi.org/10.3847/1538-4357/aeb6d9) | [arXiv PDF](https://arxiv.org/pdf/2609.20155)
* Kisvárdai et al. (2026, _arXiv e-prints_). The origin of the water-rich atmosphere of GJ 9827 d. [doi:10.48550/arXiv.2611.41475](https://doi.org/10.48550/arXiv.2611.41475) | [arXiv PDF](https://arxiv.org/pdf/2611.41475)
* Postolec et al. (2026, _arXiv e-prints_). Survival of a thick atmosphere on TOI-561 b. [doi:10.48550/arXiv.2609.03144](https://doi.org/10.48550/arXiv.2609.03144) | [arXiv PDF](https://arxiv.org/pdf/2609.03144)
* Cesario et al. (2026, _The Astrophysical Journal Letters_). Atmospheric inflation driven by mantle redox chemistry. [doi:10.3847/2041-8213/ae8b95](https://doi.org/10.3847/2041-8213/ae8b95) | [arXiv PDF](https://arxiv.org/pdf/2607.13793)
* Calder et al. (2026, _Monthly Notices of the Royal Astronomical Society_). The boundary between molten and solid gas dwarfs. [doi:10.1093/mnras/stag1007](https://doi.org/10.1093/mnras/stag1007) | [arXiv PDF](https://arxiv.org/pdf/2512.05816)
* Nicholls et al. (2026, _Nature Astronomy_). The volatile inventory of L 98-59 d. [doi:10.1038/s41550-026-02815-8](https://doi.org/10.1038/s41550-026-02815-8) | [arXiv PDF](https://arxiv.org/pdf/2507.02656)
* Lichtenberg et al. (2026, _The Planetary Science Journal_). The CHILI protocol for comparing magma ocean models. [doi:10.3847/PSJ/ae593b](https://doi.org/10.3847/PSJ/ae593b) | [arXiv PDF](https://arxiv.org/pdf/2511.16142)
* van Dijk et al. (2026, _The Planetary Science Journal_). Tidal and greenhouse feedbacks on the early Earth. [doi:10.3847/PSJ/ae5928](https://doi.org/10.3847/PSJ/ae5928) | [arXiv PDF](https://arxiv.org/pdf/2511.00952)
* Nicholls et al. (2025b, _Monthly Notices of the Royal Astronomical Society_). Self-limited tidal heating in the L 98-59 system. [doi:10.1093/mnras/staf1167](https://doi.org/10.1093/mnras/staf1167) | [arXiv PDF](https://arxiv.org/pdf/2505.03604)
