# Melting curves

PROTEUS uses precomputed solidus and liquidus curves from laboratory experiments and theoretical parametrisations of silicate melting. These curves define the temperatures at which a silicate material begins to melt (solidus) and becomes fully molten (liquidus) as a function of pressure.

The melting-curve exporter generates lookup tables in both pressure-temperature (P-T) and pressure-entropy (P-S) space for several literature parametrisations of peridotite / silicate melting.

## What the exporter does

The script `tools/solidus_func.py` works with the EOS lookup tables:

- `temperature_solid.dat`
- `temperature_melt.dat`

These tables provide temperature as a function of entropy and pressure on structured grids. The exporter performs the following steps:

1. Build solidus and liquidus curves in P-T space from literature fits.
2. Convert those curves into P-S space by inverting the EOS relation \(T(S, P)\).
3. Resample the solidus and liquidus entropy curves onto a common pressure grid.
4. Save both the P-T and P-S versions to disk for later use by PROTEUS.

## Available parametrisations

The exporter writes one folder per parametrisation, under the names below. These names are not served sets: run the exporter first (see [Generate melting curves](#generate-melting-curves)), then set `melting_dir` to the folder name exactly as written.

| Directory name | Reference |
|---|---|
| `andrault_2011` | Andrault et al. (2011)[^cite-andrault2011] |
| `monteux_2016` | Monteux et al. (2016)[^cite-monteux2016] |
| `wolf_bower_2018` | Wolf & Bower (2018)[^cite-wolf2018] |
| `katz_2003` | Katz et al. (2003)[^cite-katz2003] |
| `fei_2021` | Fei et al. (2021)[^cite-fei2021] |
| `belonoshko_2005` | Belonoshko et al. (2005)[^cite-belonoshko2005] |
| `fiquet_2010` | Fiquet et al. (2010)[^cite-fiquet2010] |
| `hirschmann_2000` | The dry solidus (Eq. 4) and lherzolite liquidus (Eq. 5) use the coefficients in Table 2 of Katz et al. (2003)[^cite-katz2003] and the quadratic form of Hirschmann (2000)[^cite-hirschmann2000]. |
| `stixrude_2014` | Stixrude (2014)[^cite-stixrude2014] |
| `lin_2024` | Lin et al. (2024)[^cite-lin2024] |

## Valid pressure range of a melting-curve set

A melting-curve set is the solidus file and the liquidus file that `melting_dir` names. Up to which pressure can a run use a set? A set is valid up to the last row before its first faulty row. If the mantle reaches a higher pressure, PROTEUS stops the run with `MeltingCurveRangeError`.

PROTEUS reads a set in 3 ways:

- The **entropy path**: SPIDER and Aragog with P-S curves derived from `melting_dir`. PROTEUS derives them from the P-T files with the equation of state (EOS) tables `temperature_solid.dat` and `temperature_melt.dat`.
- The **temperature path**: the built-in `boundary` interior module with `melt_model = 'adiabat'` (see [Interior structure and energetics reference](config/interior.md)). It reads the P-T curves directly and reads no EOS table.
- The **Zalmoxis structure** with a `WolfBower2018` or `RTPress100TPa` mantle. It reads the P-T curves directly.

At a pressure lower than the first row of a file, a reader either holds the first value or gives no value. Where a reader holds the first value, PROTEUS warns; where it gives no value, PROTEUS stops the run. At a pressure higher than the last row of a file, PROTEUS always stops the run.

| Check | Where it applies | The set stops being valid where |
|---|---|---|
| order check | every set | the solidus is above the liquidus at the same pressure; equal values within a relative margin of 10<sup>-9</sup> are allowed |
| table edge | the entropy path | a row lies outside the temperature range of the EOS table, or within a relative margin of 10<sup>-9</sup> of its edge, or deeper than its pressure grid, so its entropy is the entropy of the table edge |
| file limit | the temperature path and the Zalmoxis structure | a row is above the stored limit of a served set, because the rows above that limit are not melting temperatures |
| file end | every set | the solidus or liquidus file ends; deeper than its last row, the temperature path uses the last temperature, the entropy path the last entropy, and the Zalmoxis structure no value |
| file start | every set | the mantle reaches a lower pressure than the first row of a file; the melt fraction of the temperature path and the entropy path hold the first value there and the run goes on with 1 warning; the Zalmoxis structure, and the adiabatic gradient of a two-phase mantle EOS on the temperature path, give no value there and take the solid table, so the run stops |

On the entropy path, rows at the top of a file that lie below the lowest temperature of the EOS table, or within a relative margin of 10<sup>-9</sup> of it, get the entropy of the table edge. They count as part of the file start: the set starts at the first row above them. A row below the table that follows a valid row ends the valid range, as a row above the table does.

### What happens in a run

After each structure solve, PROTEUS compares 2 mantle pressures with the limits of the set:

- The highest pressure: the largest of the core-mantle boundary pressure, the deepest pressure of the mesh and, with the SPIDER structure, the deepest pressure of the interior solve (with Aragog, its pressure at the core-mantle boundary).
- The lowest pressure: the smaller of the top of the mesh and the lowest pressure of the interior solve, and 0 when neither is known.

On the entropy path the limits are stored in `melting_curve_limits.json` next to the derived P-S curves, and a resumed run reads the limits of its configured set from that file. The temperature path compares the deepest and the shallowest level of its mesh with its limits.

A set whose liquidus file ends at 10 GPa stops a deeper mantle with:

```console
melting curves 'my_set' are valid to 10 GPa (file end, last row at 10 GPa in Melting_curves/my_set/liquidus_P-T.dat); the mantle reaches 20 GPa
```

A set whose files start at 1 GPa gives, on the temperature path and the entropy path, 1 warning per run:

```console
melting curves 'my_set': the mantle reaches 0.0001 GPa, less than the first row of Melting_curves/my_set/solidus_P-T.dat (1 GPa, 1550.0 K); the first row of Melting_curves/my_set/liquidus_P-T.dat (1 GPa, 1950.0 K); there the readers hold an edge value, not the curve
```

With the Zalmoxis structure the same set stops the run. The message gives the surface pressure `P_surf`, which sets the top of the Zalmoxis mantle, and ends with "the structure reads no value there and takes the solid phase. Add a first row at 0 GPa to the set". The check runs after each structure solve, so the stop can also come during a run, when `P_surf` falls below the first row. On the temperature path (the `boundary` interior with `melt_model = 'adiabat'`, which runs with the `dummy` structure), a two-phase mantle EOS in `interior_struct.zalmoxis.mantle_eos` (such as `PALEOS-2phase:MgSiO3`) also stops the run with the same set, as the adiabatic gradient of that EOS reads no melting temperature at a pressure lower than the first row; the message ends with "the adiabatic gradient of the two-phase mantle EOS reads no value there and takes the solid table. Add a first row at 0 GPa to the set".

On the entropy path, the warning names the first row above the EOS temperature floor when rows at the top of a file lie below the EOS table:

```console
melting curves 'my_set': the mantle reaches 0.0001 GPa, less than the first row above the EOS temperature floor of Melting_curves/my_set/liquidus_P-T.dat (2 GPa, 1800.0 K); there the readers hold an edge value, not the curve
```

A set without a valid row, such as `Monteux+600`, stops any mantle that reaches its first faulty row. The message names the check and the pressure of that row:

```console
melting curves 'Monteux+600' fail the order check, solidus above liquidus from 0 GPa; the mantle reaches 10 GPa
```

### Served sets

`melting_dir` accepts the names of the served sets below, and the name of a folder in `$FWL_DATA/interior_lookup_tables/Melting_curves/`, such as the folders that the exporter writes. PROTEUS reads the first column of a P-T file as pressure in Pa and the second as temperature in K. Each pressure must be 0 Pa or more and have 1 row; a file with 2 rows at 1 pressure, or with a pressure below 0 Pa, stops the run when PROTEUS reads it. The served sets come with the 1 TPa EOS tables ([Zenodo 19473625](https://doi.org/10.5281/zenodo.19473625)). Their files start at 0 GPa and end at 999 GPa, so the file start gives no warning and the file end lies beyond the limits below:

| `melting_dir` | Record | Valid to | First fault |
|---|---|---|---|
| `Wolf_Bower+2018` | [15728072](https://doi.org/10.5281/zenodo.15728072) | 397 GPa | liquidus at the table edge from 398 GPa (file limit 397 GPa where no EOS table is read); solidus above liquidus from 475 GPa |
| `Monteux-600` | [15728138](https://doi.org/10.5281/zenodo.15728138) | 713 GPa on the entropy path; 999 GPa (file end) where no EOS table is read | liquidus at the table edge from 714 GPa |
| `Monteux+600` | [15728091](https://doi.org/10.5281/zenodo.15728091) | no row (fails from the first row) | solidus above liquidus from the first row |

### Where the checks do not apply

- A set from a local folder gets every check except the file limit; the file limit applies only to a served set from its record.
- The stored file limit of `Wolf_Bower+2018` belongs to record 15728072. The same set from another record or from a local folder gets 1 warning and no file limit.
- The exporter writes pressure in Pa and temperature in K, the units that PROTEUS reads. A P-T file with pressure in GPa ends at 1000 Pa or less when PROTEUS reads it. PROTEUS then stops the run, and the message ends with the note "a last row below 1e4 Pa points to pressures in GPa, but PROTEUS reads Pa". It gives a "valid to" pressure of about 10<sup>-6</sup> GPa or less, or, when the first row already fails, the pressure from which the set fails. Which check stops it depends on the set.
- The exporter does not write every set from 0 to 1000 GPa. With its default arguments (`python tools/solidus_func.py --all`), these sets cover a shorter range:

    | Parametrisation | Pressure range | Why |
    |---|---|---|
    | `fei_2021`, `stixrude_2014` | 1 to 1000 GPa | exported from 1 GPa, because the liquidus law gives 0 K at 0 GPa |
    | `andrault_2011` | 6.5 to 653.8 GPa | the exporter keeps the longest range where the solidus lies below the liquidus |
    | `monteux_2016` | 0 to 491.2 GPa | as `andrault_2011` |
    | `wolf_bower_2018`, `katz_2003` | 0 to 477.2 GPa | as `andrault_2011` |
    | `hirschmann_2000` | 0 to 10 GPa | exported to 10 GPa |

    `belonoshko_2005`, `fiquet_2010` and `lin_2024` cover 0 to 1000 GPa. A run with a set that starts above 0 GPa gets the file-start warning, and with the Zalmoxis structure it stops. A mantle deeper than the end of a set stops at the file end. The exported `wolf_bower_2018` folder ends at 477.2 GPa; the served `Wolf_Bower+2018` set ends at 999 GPa.
- PROTEUS takes the PALEOS melting curves instead of `melting_dir` in 3 cases, so these checks do not apply:
    - the temperature path with the Zalmoxis structure;
    - the entropy path with a PALEOS mantle;
    - the Zalmoxis structure with a PALEOS mantle.

The functions are documented in the [melting-curve guard API](api/interior_energetics_melting_guard.md), and the served-set case is on the [validation page of the melting-curve guard](../Validation/interior_energetics/melting_guard.md).

## Generate melting curves

Before running PROTEUS, generate the lookup tables:

```console
python tools/solidus_func.py --all
```

Alternatively, generate a single parametrisation using a specific flag (for example `--katz2003`, `--lin2024`).

This computes all parametrisations, converts them to P-T and P-S space, and stores them in:

```console
$FWL_DATA/interior_lookup_tables/Melting_curves/
```

---

**See also:** [Interior structure and energetics reference](config/interior.md) | [Configuration file](../How-to/config.md) | [Reference data](data.md)

[^cite-andrault2011]: D. Andrault, N. Bolfan-Casanova, G. Lo Nigro, M. A. Bouhifd, G. Garbarino, M. Mezouar, *[Solidus and liquidus profiles of chondritic mantle: Implication for melting of the Earth across its history](https://doi.org/10.1016/j.epsl.2011.02.006)*, Earth and Planetary Science Letters, 304, 251-259, 2011. [SciX](https://scixplorer.org/abs/2011E%26PSL.304..251A/abstract).
[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-katz2003]: R. F. Katz, M. Spiegelman, C. H. Langmuir, *[A new parameterization of hydrous mantle melting](https://doi.org/10.1029/2002GC000433)*, Geochemistry, Geophysics, Geosystems, 4, 1073, 2003. [SciX](https://scixplorer.org/abs/2003GGG.....4.1073K/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94(19), 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fiquet2010]: G. Fiquet, A. L. Auzende, J. Siebert, A. Corgne, H. Bureau, H. Ozawa, G. Garbarino, *[Melting of Peridotite to 140 Gigapascals](https://doi.org/10.1126/science.1192448)*, Science, 329, 1516-1518, 2010. [SciX](https://scixplorer.org/abs/2010Sci...329.1516F/abstract).
[^cite-hirschmann2000]: M. M. Hirschmann, *[Mantle solidus: Experimental constraints and the effects of peridotite composition](https://doi.org/10.1029/2000GC000070)*, Geochemistry, Geophysics, Geosystems, 1, 1042, 2000. [SciX](https://scixplorer.org/abs/2000GGG.....1.1042H/abstract).
[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
[^cite-lin2024]: Y. Lin, T. Ishii, W. van Westrenen, T. Katsura, H.-K. Mao, *[Melting at the base of a terrestrial magma ocean controlled by oxygen fugacity](https://doi.org/10.1038/s41561-024-01495-1)*, Nature Geoscience, 17, 803-808, 2024. [SciX](https://scixplorer.org/abs/2024NatGe..17..803L/abstract).
