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
| `wolf_bower_2018` | Bower et al. (2018)[^cite-bower2018], Bower et al. (2019)[^cite-bower2019] |
| `katz_2003` | Katz et al. (2003)[^cite-katz2003] |
| `fei_2021` | Fei et al. (2021)[^cite-fei2021] |
| `belonoshko_2005` | Belonoshko et al. (2005)[^cite-belonoshko2005] |
| `fiquet_2010` | Fiquet et al. (2010)[^cite-fiquet2010] |
| `hirschmann_2000` | Hirschmann (2000)[^cite-hirschmann2000] |
| `stixrude_2014` | Stixrude (2014)[^cite-stixrude2014] |
| `lin_2024` | Lin et al. (2024)[^cite-lin2024] |

## Valid pressure range of a melting-curve set

Up to which pressure can a run use a solidus and liquidus pair? A pair is valid up to the last row before its first faulty row. If the mantle reaches a higher pressure, PROTEUS stops the run with `MeltingCurveRangeError`.

PROTEUS reads a pair in 2 ways:

- The **entropy path**: SPIDER and Aragog with P-S curves derived from `melting_dir`. PROTEUS derives them from the P-T files with the equation of state (EOS) tables `temperature_solid.dat` and `temperature_melt.dat`.
- The **temperature path**: the built-in `boundary` interior module with `melt_model = 'adiabat'` (see [Interior structure and energetics reference](config/interior.md)). It reads the P-T curves directly and reads no EOS table.

PROTEUS runs 4 checks that stop a run, and 1 that warns:

| Check | Where it applies | The set stops being valid where |
|---|---|---|
| order check | every set that `melting_dir` names | the solidus is above the liquidus at the same pressure; equal values are allowed |
| table edge | the entropy path | a row is at or above the highest temperature of the EOS table, or deeper than its pressure grid, so its entropy is clipped to the edge of the table |
| file limit | the temperature path, and the Zalmoxis structure with a `WolfBower2018` or `RTPress100TPa` mantle | a row is above the stored limit of a served set, because the rows above that limit are not melting temperatures |
| file end | every set that `melting_dir` names | the solidus or liquidus file ends; deeper than its last row, the temperature path uses the last temperature, the entropy path the last entropy, and the Zalmoxis structure no value |
| file start (warning) | every set that `melting_dir` names | the mantle reaches a lower pressure than the first row of the solidus or liquidus file; the code that reads the file holds the first value there, and the run goes on with 1 warning |

### What happens in a run

- Entropy path: after each structure solve, PROTEUS compares the highest and the lowest mantle pressure with the limits. The highest pressure is the largest of the core-mantle boundary pressure, the deepest pressure of the mesh and, with the SPIDER structure, the deepest pressure of the interior solve (with Aragog, its pressure at the core-mantle boundary). The lowest pressure is the smaller of the top of the mesh and the lowest pressure of the interior solve, and 0 when neither is known. The limits are stored in `melting_curve_limits.json` next to the derived P-S curves, and a resumed run reads the limits of its configured set from that file.
- Zalmoxis structure with a `WolfBower2018` or `RTPress100TPa` mantle: the structure solve reads the P-T curves of `melting_dir` itself, so after each solve PROTEUS also applies the order check, the file limit, the file end and the file start to the same mantle pressures.
- Temperature path: PROTEUS compares the deepest and the shallowest level of its mesh with the order check, the file limit, the file end and the file start.

The message of `MeltingCurveRangeError` names the set, the check, the pressure to which the set is valid (when no row is valid, the pressure of the first row), and the pressure the mantle reaches; for the file end it also names the file and its last pressure. The warning of the file start names the file, its first pressure, the held solidus and liquidus temperatures and the mantle pressure range that takes them.

### Served sets

`melting_dir` accepts the names of the served sets below, and the name of a folder in `$FWL_DATA/interior_lookup_tables/Melting_curves/`, such as the folders that the exporter writes (see [Available parametrizations](#available-parametrizations)). The served sets come with the 1 TPa EOS tables ([Zenodo 19473625](https://doi.org/10.5281/zenodo.19473625)). Their files start at 0 GPa and end at 999 GPa, so the file start gives no warning and the file end lies beyond the limits below:

| `melting_dir` | Record | Valid to | First fault |
|---|---|---|---|
| `Wolf_Bower+2018` | [15728072](https://doi.org/10.5281/zenodo.15728072) | 397 GPa | liquidus at the table edge from 398 GPa (file limit 397 GPa where no EOS table is read); solidus above liquidus from 475 GPa |
| `Monteux-600` | [15728138](https://doi.org/10.5281/zenodo.15728138) | 713 GPa on the entropy path; 999 GPa (file end) where no EOS table is read | liquidus at the table edge from 714 GPa |
| `Monteux+600` | [15728091](https://doi.org/10.5281/zenodo.15728091) | no row (fails from the first row) | solidus above liquidus from the first row |

### Where the checks do not apply

- A set from a local folder gets the order check, the file end and the file start where no EOS table is read, and all checks of the entropy path. The exporter writes the Fei et al. (2021)[^cite-fei2021] curves from 1 GPa, because their liquidus law gives 0 K at 0 GPa; a run with such a set gets the file-start warning.
- The stored file limit of `Wolf_Bower+2018` belongs to record 15728072. The same set from another record or from a local folder gets 1 warning and no file limit.
- PROTEUS takes the PALEOS melting curves instead of `melting_dir` in 2 cases, so these checks do not apply:
    - the temperature path with the Zalmoxis structure;
    - the entropy path with a PALEOS mantle.

The functions are documented in the [melting-curve guard API](api/interior_energetics_melting_guard.md), and the served-set case is on the [validation page of the melting-curve guard](../Validation/interior_energetics/melting_guard.md).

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

[^cite-andrault2011]: D. Andrault, N. Bolfan-Casanova, G. Lo Nigro, M. A. Bouhifd, G. Garbarino, M. Mezouar, *[Solidus and liquidus profiles of chondritic mantle: Implication for melting of the Earth across its history](https://doi.org/10.1016/j.epsl.2011.02.006)*, Earth and Planetary Science Letters, 304, 251-259, 2011. [SciX](https://scixplorer.org/abs/2011E&PSL.304..251A/abstract).
[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E&PSL.448..140M/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-bower2019]: D. J. Bower, D. Kitzmann, A. S. Wolf, P. Sanan, C. Dorn, A. V. Oza, *[Linking the evolution of terrestrial interiors and an early outgassed atmosphere to astrophysical observations](https://doi.org/10.1051/0004-6361/201935710)*, Astronomy and Astrophysics, 631, A103, 2019. [SciX](https://scixplorer.org/abs/2019A&A...631A.103B/abstract).
[^cite-katz2003]: R. F. Katz, M. Spiegelman, C. H. Langmuir, *[A new parameterization of hydrous mantle melting](https://doi.org/10.1029/2002GC000433)*, Geochemistry, Geophysics, Geosystems, 4, 1073, 2003. [SciX](https://scixplorer.org/abs/2003GGG.....4.1073K/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO<sub>3</sub> determined by shock compression of bridgmanite to 1254GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-Pressure Melting of MgSiO<sub>3</sub>](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fiquet2010]: G. Fiquet, A. L. Auzende, J. Siebert, A. Corgne, H. Bureau, H. Ozawa, G. Garbarino, *[Melting of Peridotite to 140 Gigapascals](https://doi.org/10.1126/science.1192448)*, Science, 329, 1516-1518, 2010. [SciX](https://scixplorer.org/abs/2010Sci...329.1516F/abstract).
[^cite-hirschmann2000]: M. M. Hirschmann, *[Mantle solidus: Experimental constraints and the effects of peridotite composition](https://doi.org/10.1029/2000GC000070)*, Geochemistry, Geophysics, Geosystems, 1, 1042, 2000. [SciX](https://scixplorer.org/abs/2000GGG.....1.1042H/abstract).
[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
[^cite-lin2024]: Y. Lin, T. Ishii, W. van Westrenen, T. Katsura, H.-K. Mao, *[Melting at the base of a terrestrial magma ocean controlled by oxygen fugacity](https://doi.org/10.1038/s41561-024-01495-1)*, Nature Geoscience, 17, 803-808, 2024. [SciX](https://scixplorer.org/abs/2024NatGe..17..803L/abstract).
