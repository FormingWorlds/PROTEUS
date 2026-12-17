# Melting curves

PROTEUS uses precomputed solidus and liquidus curves from laboratory experiments and theoretical parametrizations of silicate melting. These curves define the temperatures at which a silicate material begins to melt (solidus) and becomes fully molten (liquidus) as a function of pressure.

The melting-curve exporter generates lookup tables in both pressure-temperature (P-T) and pressure-entropy (P-S) space for several literature parametrizations of peridotite / silicate melting.

## What the exporter does

The script `tools/solidus_func.py` works with the EOS lookup tables:

- `temperature_solid.dat`
- `temperature_melt.dat`

These tables provide temperature as a function of entropy and pressure on structured grids. The exporter performs the following steps:

1. Build solidus and liquidus curves in P-T space from literature fits.
2. Convert those curves into P-S space by inverting the EOS relation \(T(S, P)\).
3. Resample the solidus and liquidus entropy curves onto a common pressure grid.
4. Save both the P-T and P-S versions to disk for later use by PROTEUS.

## Available parametrizations

The following directory names are supported and should be used exactly as written in the TOML configuration in the `melting_dir` parameter:

| Directory name | Reference |
|---|---|
| `andrault_2011` | Andrault et al. (2011)[^cite-andrault2011] |
| `monteux_2016` | Monteux et al. (2016)[^cite-monteux2016] |
| `wolf_bower_2018` | Wolf & Bower (2018)[^cite-wolf2018]; Bower et al. (2018)[^cite-bower2018]; Bower et al. (2019)[^cite-bower2019] |
| `katz_2003` | Katz et al. (2003)[^cite-katz2003] |
| `fei_2021` | Fei et al. (2021)[^cite-fei2021] |
| `belonoshko_2005` | Belonoshko et al. (2005)[^cite-belonoshko2005] |
| `fiquet_2010` | Fiquet et al. (2010)[^cite-fiquet2010] |
| `hirschmann_2000` | Hirschmann (2000)[^cite-hirschmann2000] |
| `stixrude_2014` | Stixrude (2014)[^cite-stixrude2014] |
| `lin_2024` | Lin et al. (2024)[^cite-lin2024] |

## Generate melting curves

Before running PROTEUS, generate the lookup tables:

```console
python tools/solidus_func.py --all
```

Alternatively, generate a single parametrization using a specific flag (for example `--katz2003`, `--lin2024`).

This computes all parametrizations, converts them to P-T and P-S space, and stores them in:

```console
$FWL_DATA/interior_lookup_tables/Melting_curves/
```

---

**See also:** [Interior structure and energetics reference](config/interior.md) | [Configuration file](../How-to/config.md) | [Reference data](data.md)

[^cite-andrault2011]: D. Andrault, N. Bolfan-Casanova, G. Lo Nigro, M. A. Bouhifd, G. Garbarino, M. Mezouar, *[Solidus and liquidus profiles of chondritic mantle: Implication for melting of the Earth across its history](https://doi.org/10.1016/j.epsl.2011.02.006)*, Earth and Planetary Science Letters, 304, 251-259, 2011. [SciX](https://scixplorer.org/abs/2011E%26PSL.304..251A/abstract).
[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO3 melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-bower2019]: D. J. Bower, D. Kitzmann, A. S. Wolf, P. Sanan, C. Dorn, A. V. Oza, *[Linking the evolution of terrestrial interiors and an early outgassed atmosphere to astrophysical observations](https://doi.org/10.1051/0004-6361/201935710)*, Astronomy & Astrophysics, 631, A103, 2019. [SciX](https://scixplorer.org/abs/2019A%26A...631A.103B/abstract).
[^cite-katz2003]: R. F. Katz, M. Spiegelman, C. H. Langmuir, *[A new parameterization of hydrous mantle melting](https://doi.org/10.1029/2002GC000433)*, Geochemistry, Geophysics, Geosystems, 4, 1073, 2003. [SciX](https://scixplorer.org/abs/2003GGG.....4.1073K/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO3 determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-Pressure Melting of MgSiO3](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fiquet2010]: G. Fiquet, A. L. Auzende, J. Siebert, A. Corgne, H. Bureau, H. Ozawa, G. Garbarino, *[Melting of Peridotite to 140 Gigapascals](https://doi.org/10.1126/science.1192448)*, Science, 329, 1516-1518, 2010. [SciX](https://scixplorer.org/abs/2010Sci...329.1516F/abstract).
[^cite-hirschmann2000]: M. M. Hirschmann, *[Mantle solidus: Experimental constraints and the effects of peridotite composition](https://doi.org/10.1029/2000GC000070)*, Geochemistry, Geophysics, Geosystems, 1, 1042, 2000. [SciX](https://scixplorer.org/abs/2000GGG.....1.1042H/abstract).
[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
[^cite-lin2024]: Y. Lin, T. Ishii, W. van Westrenen, T. Katsura, H.-K. Mao, *[Melting at the base of a terrestrial magma ocean controlled by oxygen fugacity](https://doi.org/10.1038/s41561-024-01495-1)*, Nature Geoscience, 17, 803-808, 2024. [SciX](https://scixplorer.org/abs/2024NatGe..17..803L/abstract).
