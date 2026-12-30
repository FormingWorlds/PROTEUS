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

[Download the BibTeX file](proteus.bib) for the papers on this page. The [public SciX library](https://scixplorer.org/public-libraries/EVAJ1UgWTCy2Z7TRoSmjtQ) collects papers on the development and use of PROTEUS.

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

## Papers to cite for each module

Use your run configuration to identify the modules you used. For example, a run with AGNI and SOCRATES uses both the climate model and the radiative transfer code. Cite both rows. For a software repository, give the version or commit you used.

| Module | Role in PROTEUS | What to cite |
| --- | --- | --- |
| [Zalmoxis](https://github.com/FormingWorlds/Zalmoxis) | Radius, gravity and density profiles | [Zalmoxis repository](https://github.com/FormingWorlds/Zalmoxis) |
| [SPIDER](https://github.com/FormingWorlds/SPIDER) | Interior structure and mantle evolution | [Software](https://github.com/FormingWorlds/SPIDER/blob/main/CITATION.cff), [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004), [Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004), [Bower et al. (2019)](https://doi.org/10.1051/0004-6361/201935710), [Bower et al. (2022)](https://doi.org/10.3847/PSJ/ac5fb1), for PALEOS [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| [Aragog](https://github.com/FormingWorlds/aragog) | Heat transport in the mantle and core | [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004), for PALEOS [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| [Boundary model](config/interior.md) | Mantle energy balance in a single reservoir | [Schaefer et al. (2016)](https://doi.org/10.3847/0004-637X/829/2/63) |
| [AGNI](https://github.com/nichollsh/AGNI) | Radiative and convective heat transport | [Nicholls et al. (2025a)](https://doi.org/10.1093/mnras/stae2772), [Nicholls et al. (2025), JOSS](https://doi.org/10.21105/joss.07726), [Nicholls et al. (2026)](https://doi.org/10.1038/s41550-026-02815-8) |
| [JANUS](https://github.com/FormingWorlds/JANUS) | Multispecies pseudoadiabatic profiles | [Graham et al. (2021)](https://doi.org/10.3847/PSJ/ac214c), [Lichtenberg et al. (2021)](https://doi.org/10.1029/2020JE006711), [Boukrouche et al. (2021)](https://doi.org/10.3847/1538-4357/ac1345) |
| [SOCRATES](https://github.com/FormingWorlds/SOCRATES) | Radiative transfer in AGNI and JANUS | [Edwards & Slingo (1996)](https://doi.org/10.1002/qj.49712253107), [Edwards (1996)](https://doi.org/10.1175/1520-0469%281996%29053%3C1921:ECOIFA%3E2.0.CO;2), [Manners (2024)](https://doi.org/10.1063/5.0185476) |
| [VULCAN](https://github.com/FormingWorlds/VULCAN) | Chemical kinetics and photochemistry after a run | [Tsai et al. (2017)](https://doi.org/10.3847/1538-4365/228/2/20), [Tsai et al. (2021)](https://doi.org/10.3847/1538-4357/ac29bc) |
| [MORS](https://github.com/FormingWorlds/MORS) | Stellar rotation, luminosity and XUV emission | [Johnstone et al. (2021)](https://doi.org/10.1051/0004-6361/202038407), [Spada et al. (2013)](https://doi.org/10.1088/0004-637X/776/2/87) |
| [ZEPHYRUS](https://github.com/FormingWorlds/ZEPHYRUS) | Atmospheric escape and impact erosion | [ZEPHYRUS repository](https://github.com/FormingWorlds/ZEPHYRUS) |
| [BOREAS](config/escape_outgas.md) | Hydrodynamic escape and elemental fractionation | [Valatsou et al. (2026)](https://doi.org/10.3847/1538-4357/ae5104) |
| [CALLIOPE](https://github.com/FormingWorlds/CALLIOPE) | Equilibrium between the melt and atmosphere | [Bower et al. (2019)](https://doi.org/10.1051/0004-6361/201935710), [Bower et al. (2022)](https://doi.org/10.3847/PSJ/ac5fb1), [Nicholls et al. (2024)](https://doi.org/10.1029/2024JE008576), [Nicholls et al. (2026)](https://doi.org/10.1038/s41550-026-02815-8) |
| [atmodeller](https://github.com/FormingWorlds/atmodeller) | Chemical equilibrium and volatile partitioning | [Bower et al. (2025)](https://doi.org/10.3847/1538-4357/ae1479) |
| [LavAtmos](https://github.com/FormingWorlds/LavAtmos) | Rock vapour above a silicate melt | [van Buchem et al. (2023)](https://doi.org/10.1111/maps.13994), [van Buchem et al. (2025)](https://doi.org/10.1051/0004-6361/202450992) |
| [Obliqua](https://github.com/FormingWorlds/Obliqua) | Tides in solid, partially molten and fluid layers | [van Dijk et al. (2026)](https://doi.org/10.48550/arXiv.2612.21882) |
| [LovePy](https://github.com/nichollsh/LovePy) | Tides in a viscoelastic interior | [Hay & Matsuyama (2019)](https://doi.org/10.3847/1538-4357/ab0c21), [Nicholls et al. (2025b)](https://doi.org/10.1093/mnras/staf1167) |
| [PROTEUS orbits](../Explanations/orbit.md) | Changes in orbital elements and spin | [Lichtenberg et al. (2026)](https://doi.org/10.21105/joss.09917) |
| [Morrigan](https://github.com/FormingWorlds/Morrigan) | Accretion through giant impacts | [Kimura et al. (2025)](https://doi.org/10.3847/1538-4357/ade992) |
| [Impact timeline](config/accretion.md) | Impacts at times supplied in a file | [Lichtenberg et al. (2026)](https://doi.org/10.21105/joss.09917) |
| [petitRADTRANS](https://petitradtrans.readthedocs.io/) | Transit and emission spectra | [Mollière et al. (2019)](https://doi.org/10.1051/0004-6361/201935470), for version 3 and later [Blain et al. (2024)](https://doi.org/10.21105/joss.07028) |
| [PandExo](https://natashabatalha.github.io/PandExo/) | Simulated JWST noise | [Batalha et al. (2017)](https://doi.org/10.1088/1538-3873/aa65b0) |
| [Dummy modules](../Explanations/dummy_modules.md) | Simplified models for controlled comparisons | [Lichtenberg et al. (2026)](https://doi.org/10.21105/joss.09917) |

## Data and methods selected by your settings

Cite the sources for the choices that enter your calculation. The configuration pages for [the interior](config/interior.md) and [the atmosphere](config/atmosphere.md) give the sources for individual constants. The [reference data](data.md) page identifies the archived files. For observed stellar spectra, find your star in the [catalogue](data.md#muscles-mega-muscles-spectra) and cite the [data release and relevant papers](https://archive.stsci.edu/hlsp/muscles).

For `atmos_clim.spectral_group`, use the [SOCRATES list for your spectral file](https://github.com/FormingWorlds/SOCRATES/blob/main/docs/Reference/proteus_spectral_file_reference.md) to identify the line lists and continuum data. The table gives the continuum sources for the default file.

For atmodeller, match each gas to its solubility law and equation of state. The [example configuration](https://github.com/FormingWorlds/PROTEUS/blob/main/input/all_options.toml) lists the species names.

For `interior_struct.melting_dir`, cite the curve that the solver reads. A single PALEOS mantle in Zalmoxis uses its own liquidus even if you supply a directory. The [melting curve reference](melting_curves.md) lists the names for tables you generate locally.

| Model or process | Setting and choice | Source |
| --- | --- | --- |
| Initial state | `planet.temperature_mode`<br>`accretion` | Initial temperature from accretion and differentiation<br>[White & Li (2025)](https://doi.org/10.1029/2024JE008550) |
| Structure | `interior_struct.module`<br>`dummy` | Analytic mass and radius relations<br>[Noack & Lasbleis (2020)](https://doi.org/10.1051/0004-6361/202037723) |
| Zalmoxis | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>`PALEOS:iron`, `PALEOS:MgSiO3`, `PALEOS:H2O` | Iron, silicate or water tables<br>[Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Zalmoxis | `core_eos`, `mantle_eos`, `ice_layer_eos`<br>`Seager2007:iron`, `Seager2007:MgSiO3`, `Seager2007:H2O` | Iron, silicate or water tables<br>[Seager et al. (2007)](https://doi.org/10.1086/521346) |
| Zalmoxis | `mantle_eos`<br>`WolfBower2018:MgSiO3`, `RTPress100TPa:MgSiO3` | Silicate melt equation of state and solid tables<br>[Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004) |
| Zalmoxis | `dry_mantle`<br>`false` | Tables for dissolved water and hydrogen<br>[Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790), [Chabrier et al. (2019)](https://doi.org/10.3847/1538-4357/aaf99f) |
| Zalmoxis | `mantle_eos`<br>`PALEOS:MgSiO3` | Silicate liquidus and the default solidus ratio<br>[Belonoshko et al. (2005)](https://doi.org/10.1103/PhysRevLett.94.195701), [Fei et al. (2021)](https://doi.org/10.1038/s41467-021-21170-y), [Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves | `melting_dir`<br>`Monteux+600`, `Monteux-600`, `monteux_2016` | Monteux curves<br>[Monteux et al. (2016)](https://doi.org/10.1016/j.epsl.2016.05.010) |
| Melting curves | `melting_dir`<br>`Wolf_Bower+2018`, `wolf_bower_2018` | Wolf and Bower curves<br>[Wolf & Bower (2018)](https://doi.org/10.1016/j.pepi.2018.02.004) |
| Melting curves | `melting_dir`<br>`andrault_2011` | Chondritic mantle<br>[Andrault et al. (2011)](https://doi.org/10.1016/j.epsl.2011.02.006) |
| Melting curves | `melting_dir`<br>`katz_2003` | Peridotite<br>[Katz et al. (2003)](https://doi.org/10.1029/2002GC000433) |
| Melting curves | `melting_dir`<br>`hirschmann_2000` | Quadratic form with the coefficients of Katz et al.<br>[Hirschmann (2000)](https://doi.org/10.1029/2000GC000070), [Katz et al. (2003)](https://doi.org/10.1029/2002GC000433) |
| Melting curves | `melting_dir`<br>`fei_2021` | High-pressure melting<br>[Fei et al. (2021)](https://doi.org/10.1038/s41467-021-21170-y) |
| Melting curves | `melting_dir`<br>`belonoshko_2005` | Silicate melting<br>[Belonoshko et al. (2005)](https://doi.org/10.1103/PhysRevLett.94.195701) |
| Melting curves | `melting_dir`<br>`fiquet_2010` | Peridotite<br>[Fiquet et al. (2010)](https://doi.org/10.1126/science.1192448) |
| Melting curves | `melting_dir`<br>`stixrude_2014` | Super-Earth mantles<br>[Stixrude (2014)](https://doi.org/10.1098/rsta.2013.0076) |
| Melting curves | `melting_dir`<br>`lin_2024` | Deep mantle melting<br>[Lin et al. (2024)](https://doi.org/10.1038/s41561-024-01495-1) |
| Aragog core | `melting_curve`<br>`iron` | Iron melting with a correction for light elements<br>[Anzellini et al. (2013)](https://doi.org/10.1126/science.1233514), [Attia et al. (2026)](https://doi.org/10.1051/0004-6361/202660790) |
| Aragog core | `melting_curve`<br>`quadratic` | Quadratic iron melting law<br>[Nimmo (2015)](https://doi.org/10.1016/b978-0-444-53802-4.00160-3) |
| Aragog core | `ra_crit_cmb`<br>`eq16`, `phase` | Lower thermal boundary layer in solid mantle<br>[Thiriet et al. (2019)](https://doi.org/10.1016/j.pepi.2018.11.003) |
| Aragog | `separation_buoyancy`<br>`mixture` | Melt segregation relative to the mixture<br>[McKenzie (1984)](https://doi.org/10.1093/petrology/25.3.713) |
| Rheology | `rheology_elastic_prf`<br>`nur` | Elastic moduli near the critical porosity<br>[Nur et al. (1998)](https://doi.org/10.1190/1.1437977) |
| Rheology | `rheology_elastic_prf`<br>`kervazo` | Elastic response of partially molten rock<br>[Kervazo et al. (2021)](https://doi.org/10.1051/0004-6361/202039433) |
| Boundary model | `tidal_viscosity`<br>`kervazo` | Shell viscosity from the melt fraction<br>[Kervazo et al. (2021)](https://doi.org/10.1051/0004-6361/202039433) |
| Redox | `planet.fO2_source`<br>`from_mantle_redox` | Oxidation state as the mantle crystallises<br>[Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262), [Hirschmann (2022)](https://doi.org/10.1016/j.gca.2022.04.005), [Hirschmann (2021)](https://doi.org/10.1016/j.gca.2021.08.039) |
| Melt chemistry | `partition_coefficients`<br>`mgsio3`, `bulk_BSE` | Mineral or bulk partition coefficients for iron<br>[Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262) |
| Melt chemistry | `partition_coefficients`<br>`mgsio3_kd` | Iron exchange in bridgmanite and post-perovskite<br>[Dragulet & Stixrude (2024)](https://doi.org/10.1029/2023GL107979), [Dragulet & Stixrude (2026)](https://doi.org/10.48550/arXiv.2609.13527) |
| Melt chemistry | `redox_dV_eos`<br>`deng2020`, `keane_table` | Melt volumes or the data for the fit<br>[Deng et al. (2020)](https://doi.org/10.1038/s41467-020-15757-0) |
| Melt chemistry | `feo_volume`<br>`komabayashi2014` | Liquid iron and FeO volumes<br>[Komabayashi (2014)](https://doi.org/10.1002/2014JB010980), [Schaefer et al. (2024)](https://doi.org/10.1029/2023JE008262) |
| Melt chemistry | `feo_volume`<br>`lange_carmichael` | Alternative liquid FeO volume<br>[Lange & Carmichael (1987)](https://doi.org/10.1016/0016-7037%2887%2990368-1) |
| Outgassing | `outgas.trap_mode`<br>`front`, `layers` | Volatiles retained in crystals and trapped melt<br>[Sim et al. (2024)](https://doi.org/10.1029/2024JE008346), [Bower et al. (2018)](https://doi.org/10.1016/j.pepi.2017.11.004) |
| Outgassing | `outgas.trap_mixing`<br>`true` | Mixing between mush and ocean in the layer scheme<br>[Miyazaki (2026)](https://doi.org/10.48550/arXiv.2612.07971) |
| LavAtmos | `outgas.vapourise`<br>`true` | MELTS thermodynamics of the surface melt<br>[Ghiorso & Sack (1995)](https://doi.org/10.1007/BF00307281) |
| LavAtmos | `fO2_buffer_model`<br>`oneill` | Liquid FeO reference<br>[O'Neill & Eggins (2002)](https://doi.org/10.1016/S0009-2541%2801%2900414-4) |
| atmodeller | `solubility_H2O`<br>`H2O_peridotite_sossi23` | Water in peridotite<br>[Sossi et al. (2023)](https://doi.org/10.1016/j.epsl.2022.117894) |
| atmodeller | `solubility_CO2`<br>`CO2_basalt_dixon95` | Carbon dioxide in basalt<br>[Dixon et al. (1995)](https://doi.org/10.1093/oxfordjournals.petrology.a037267) |
| atmodeller | `solubility_H2`<br>`H2_basalt_hirschmann12` | Hydrogen in basalt<br>[Hirschmann et al. (2012)](https://doi.org/10.1016/j.epsl.2012.06.031) |
| atmodeller | `solubility_N2`<br>`N2_basalt_dasgupta22` | Nitrogen in basalt<br>[Dasgupta et al. (2022)](https://doi.org/10.1016/j.gca.2022.09.012) |
| atmodeller | `solubility_S2`<br>`S2_sulfide_basalt_boulliung23` | Sulphide in basalt<br>[Boulliung & Wood (2023)](https://doi.org/10.1007/s00410-023-02033-9) |
| atmodeller | `solubility_CO`<br>`CO_basalt_yoshioka19` | Carbon monoxide in basalt<br>[Yoshioka et al. (2019)](https://doi.org/10.1016/j.gca.2019.06.007) |
| atmodeller | `solubility_CH4`<br>`CH4_basalt_ardia13` | Methane in basalt<br>[Ardia et al. (2013)](https://doi.org/10.1016/j.gca.2013.03.028) |
| atmodeller | `solubility_H2O`<br>`H2O_basalt_dixon95` | Water in basalt<br>[Dixon et al. (1995)](https://doi.org/10.1093/oxfordjournals.petrology.a037267) |
| atmodeller | `solubility_H2`<br>`H2_chachan18` | Hydrogen solubility<br>[Chachan & Stevenson (2018)](https://doi.org/10.3847/1538-4357/aaa459) |
| atmodeller | `solubility_N2`<br>`N2_basalt_libourel03` | Nitrogen in basalt<br>[Libourel et al. (2003)](https://doi.org/10.1016/S0016-7037%2803%2900259-X) |
| atmodeller | `solubility_CO`<br>`CO_basalt_armstrong15` | Carbon monoxide in basalt<br>[Armstrong et al. (2015)](https://doi.org/10.1016/j.gca.2015.07.007) |
| atmodeller | `eos_H2O`, `eos_H2`, `eos_O2`<br>`H2O_zhang09`, `H2_zhang09`, `O2_zhang09` | Real gas equations of state for these and other species with the same suffix<br>[Zhang & Duan (2009)](https://doi.org/10.1016/j.gca.2009.01.021) |
| atmodeller | `eos_H2O`, `eos_CO2`<br>`H2O_cork_holland98`, `CO2_cork_holland98` | Water and carbon dioxide fugacities<br>[Holland & Powell (1998)](https://doi.org/10.1111/j.1525-1314.1998.00140.x) |
| atmodeller | `eos_CH4`, `eos_CO`, `eos_N2`<br>`CH4_cork_cs_holland91`, `CO_cork_cs_holland91`, `N2_cork_cs_holland91` | Corresponding states for methane, carbon monoxide and nitrogen<br>[Holland & Powell (1991)](https://doi.org/10.1007/BF00306484) |
| atmodeller | `eos_S2`, `eos_H2S`<br>`S2_cork_cs_holland11`, `H2S_cork_cs_holland11` | Corresponding states for sulphur and hydrogen sulphide<br>[Holland & Powell (1991)](https://doi.org/10.1007/BF00306484), [Holland & Powell (2011)](https://doi.org/10.1111/j.1525-1314.2010.00923.x) |
| atmodeller | `eos_H2`, `eos_He`<br>`H2_chabrier21`, `He_chabrier21` | Hydrogen and helium tables<br>[Chabrier & Debras (2021)](https://doi.org/10.3847/1538-4357/abfc48) |
| atmodeller | `planet.fO2_source`<br>`user_constant` | Iron and wüstite reference below 1000 K<br>[O'Neill & Pownceby (1993)](https://doi.org/10.1007/BF01046533) |
| Atmosphere | `atmos_clim.spectral_group`<br>`Proudspire` | Water continuum and collision-induced absorption<br>[Mlawer et al. (2012)](https://doi.org/10.1098/rsta.2011.0295), [Terragni et al. (2025)](https://doi.org/10.1016/j.jqsrt.2025.109631) |
| AGNI | `surf_material`<br>a surface spectrum | Surface reflectance<br>[Hammond et al. (2025)](https://doi.org/10.3847/2041-8213/ada0bc) |
| AGNI | `chemistry`<br>`eq` | FastChem equilibrium chemistry, for version 4<br>[Kitzmann et al. (2026)](https://doi.org/10.1051/0004-6361/202660994) |
| VULCAN | `atmos_chem.module`<br>`vulcan` | Bundled FastChem 2, when used<br>[Stock et al. (2022)](https://doi.org/10.1093/mnras/stac2623) |
| MORS | `tracks`<br>`spada` | Stellar evolution tracks<br>[Spada et al. (2013)](https://doi.org/10.1088/0004-637X/776/2/87) |
| MORS | `tracks`<br>`baraffe` | Low-mass stellar tracks<br>[Baraffe et al. (2015)](https://doi.org/10.1051/0004-6361/201425481) |
| MORS | `spectrum_source`<br>`solar` | Modern and historical solar spectra<br>[Gueymard (2004)](https://doi.org/10.1016/j.solener.2003.08.039), [Claire et al. (2012)](https://doi.org/10.1088/0004-637X/757/1/95) |
| MORS | `spectrum_source`<br>`phoenix` | Synthetic stellar spectra<br>[Husser et al. (2013)](https://doi.org/10.1051/0004-6361/201219058) |
| MORS | `spectrum_source`<br>`muscles` | MUSCLES spectra<br>[France et al. (2016)](https://doi.org/10.3847/0004-637X/820/2/89), [Youngblood et al. (2016)](https://doi.org/10.3847/0004-637X/824/2/101), [Loyd et al. (2016)](https://doi.org/10.3847/0004-637X/824/2/102) |
| MORS | `spectrum_source`<br>`muscles` | Mega-MUSCLES survey<br>[Wilson et al. (2025)](https://doi.org/10.3847/1538-4357/ad9251) |
| MORS | `star_name`<br>`trappist-1` | Mega-MUSCLES spectrum of TRAPPIST-1<br>[Wilson et al. (2021)](https://doi.org/10.3847/1538-4357/abe771) |
| Star | `star.module`<br>`dummy` | Stellar mass and radius relation<br>[Demircan & Kahraman (1991)](https://doi.org/10.1007/BF00639097) |
| ZEPHYRUS | `base_method`<br>`lopez` | XUV absorption level<br>[Lopez (2017)](https://doi.org/10.1093/mnras/stx1558) |
| ZEPHYRUS | `efficiency_mode`<br>`caldiroli` | Experimental escape efficiency<br>[Caldiroli et al. (2022)](https://doi.org/10.1051/0004-6361/202142763) |
| ZEPHYRUS | `tidal`<br>`true` | Tidal correction to the escape energy<br>[Erkaev et al. (2007)](https://doi.org/10.1051/0004-6361:20066929) |
| Accretion | `atmloss_law`<br>`roche2026` | Atmospheric erosion by impacts<br>[Roche et al. (2026)](https://doi.org/10.3847/2041-8213/aeb26a) |
| Accretion | `atmloss_law`<br>`kegerreis2020` | Atmospheric erosion by impacts<br>[Kegerreis et al. (2020)](https://doi.org/10.3847/2041-8213/abb5fb) |
| Obliqua | `module_solid`<br>`solid1d` | Radial integration of the solid tide<br>[Hay et al. (2025)](https://doi.org/10.1098/rspa.2025.0607) |
| Tides | `orbit.module`<br>`dummy` | Prescribed tidal heat<br>[van Dijk et al. (2026)](https://doi.org/10.3847/PSJ/ae5928) |
| Orbit | `star_planet_model`<br>`sp0d` | Tides with synchronous rotation<br>[Driscoll & Barnes (2015)](https://doi.org/10.1089/ast.2015.1325) |
| Orbit | `star_planet_model`<br>`sp1d` | Vectorial tidal evolution<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3) |
| Orbit | `star_planet_model`<br>`parameterized` | Prescribed migration<br>[Postolec et al. (2026)](https://doi.org/10.48550/arXiv.2609.03144) |
| Orbit | `planet_satellite_model`<br>`ps0d` | Satellite migration and planetary spin<br>[Korenaga (2023)](https://doi.org/10.1016/j.icarus.2023.115564) |
| Orbit | `planet_satellite_model`<br>`ps1d` | Vectorial tidal evolution<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3) |
| Orbit | `planet_satellite_model`<br>`ps1d_evec` | Satellite tides with evection<br>[Correia & Valente (2022)](https://doi.org/10.1007/s10569-022-10079-3), [Rufu & Canup (2020)](https://doi.org/10.1029/2019JE006312) |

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
