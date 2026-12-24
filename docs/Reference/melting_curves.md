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

A melting-curve set is the solidus file and the liquidus file that `melting_dir` names. Each set has 1 valid pressure range. A run stops with `MeltingCurveRangeError` when its mantle is deeper than the end of the range. After each step of SPIDER or Aragog in the main loop, PROTEUS checks the highest pressure that the solver used. With the Zalmoxis structure it also checks the mantle after each structure solve. With the dummy and SPIDER structures, the solver calls that set up a new run are not checked, so the first check is after the first step.

The range ends at the lowest of these pressures:

| End of the range | Where it applies |
|---|---|
| the last row that both files cover | every set |
| the last row before the solidus passes the liquidus | every set; equal curves are allowed |
| the last row inside the pressures of the equation of state (EOS) tables, before a curve reaches the highest temperature of its table | SPIDER and Aragog, which map each row to an entropy; past the edge the entropy is that of the table, not of the curve |
| the row before the first one whose entropy of fusion (the entropy of the liquidus less that of the solidus) is not positive | SPIDER and Aragog, whose melt fraction divides by it |
| the stored limit of a served record | `Wolf_Bower+2018`, where the curves are read without an EOS table: the `boundary` module with `melt_model = 'adiabat'`, and the Zalmoxis structure with a `WolfBower2018` or `RTPress100TPa` mantle |

The range starts at the first row that both files cover, for SPIDER and Aragog at the first one inside the EOS tables. At a lower pressure a solver holds the first value, and the order check includes these held values. What happens when the mantle starts at a lower pressure depends on the reader:

- SPIDER, Aragog and the melt fraction of the `boundary` module hold the first value. The run goes on with a warning. SPIDER and Aragog hold the entropy, so the temperatures there follow an isentrope: for `andrault_2011` the 2 temperatures cross by about 30 K near the surface.
- The Zalmoxis structure with a `WolfBower2018` or `RTPress100TPa` mantle, and the adiabatic gradient of a two-phase mantle EOS (such as `PALEOS-2phase:MgSiO3`) in the `boundary` module, get no value and would take the solid phase. The run stops. Add a first row at 0 GPa to the set.

For SPIDER and Aragog, the range is stored in `melting_curve_limits.json` next to the derived entropy curves. A resumed run reads the curves in its own folder, so it uses the range stored there. With SPIDER on the Zalmoxis structure it checks the stored mesh file against that range before the first step. PROTEUS gives a warning when the folder holds no range, because the run then goes on without this check, and when the range belongs to another set than `melting_dir` names. PROTEUS removes the range before it replaces the 2 curves and writes the new one after them, so a run that is cut in between leaves no range. A giant impact solves the structure again and derives the curves and the range of `melting_dir`.

### Served sets

PROTEUS reads the first column of a P-T file as pressure in Pa and the second as temperature in K, and sorts the rows by pressure. The served sets go with the 1 TPa EOS tables ([Zenodo 19473625](https://doi.org/10.5281/zenodo.19473625)). Their files run from 0 to 999 GPa.

| `melting_dir` | Record | Valid to | Why |
|---|---|---|---|
| `Wolf_Bower+2018` | [15728072](https://doi.org/10.5281/zenodo.15728072) | 397 GPa | the liquidus follows the highest temperature of the EOS table from 398 GPa; the solidus passes the liquidus at 475 GPa |
| `Monteux-600` | [15728138](https://doi.org/10.5281/zenodo.15728138) | 713 GPa with SPIDER and Aragog, else 999 GPa | the liquidus reaches the highest temperature of the EOS table at 714 GPa |
| `Monteux+600` | [25570486](https://doi.org/10.5281/zenodo.25570486) | 538 GPa with SPIDER and Aragog, else 999 GPa | the liquidus reaches the highest temperature of the EOS table at 539 GPa |

### Exported sets

The sets that the exporter writes with `python tools/solidus_func.py --all` cover these ranges, rounded down to 0.1 GPa:

| Parametrisation | Rows | Valid to with SPIDER and Aragog |
|---|---|---|
| `belonoshko_2005` | 0 to 1000 GPa | 1000 GPa |
| `fei_2021` | 1 to 1000 GPa | 1000 GPa |
| `andrault_2011` | 6.5 to 653.8 GPa | 653.8 GPa |
| `fiquet_2010` | 0 to 1000 GPa | 547.7 GPa |
| `monteux_2016` | 0 to 491.2 GPa | 491.2 GPa |
| `katz_2003` | 0 to 477.2 GPa | 477.2 GPa |
| `stixrude_2014` | 1 to 1000 GPa | 1.9 GPa: from 2.5 to 6.5 GPa the entropy of fusion is negative |
| `wolf_bower_2018` | 0 to 477.2 GPa | 397.6 GPa |
| `lin_2024` | 0 to 1000 GPa | 251.6 GPa |
| `hirschmann_2000` | 0 to 10 GPa | 10 GPa |

`fei_2021`, `stixrude_2014` and `andrault_2011` need a first row at 0 GPa for the 2 readers above that get no value.

### Where the check does not apply

- The run takes the PALEOS melting curves and not `melting_dir`: SPIDER or Aragog with a PALEOS mantle, and the `boundary` module with the Zalmoxis structure.
- SPIDER runs with constant properties (`const_properties = true`).
- A row below the lowest temperature of its EOS table gets the lowest entropy of the table, with a warning.
- The stored limit belongs to record 15728072. A copy of `Wolf_Bower+2018` in a local folder does not get it; the other ends of the range apply to the copy.

The functions are in the [melting-curve guard API](api/interior_energetics_melting_guard.md). The [validation page](../Validation/interior_energetics/melting_guard.md) compares the ranges of the served sets with their rows.

## Generate melting curves

Before running PROTEUS, generate the lookup tables:

```console
python tools/solidus_func.py --all
```

Alternatively, generate a single parametrisation with its own flag (for example `--fei2021`). `--katz2003` also needs the water content `--X-h2o`, and `--lin2024` the oxygen fugacity offset `--fO2`:

```console
python tools/solidus_func.py --katz2003 --X-h2o 30
python tools/solidus_func.py --lin2024 --fO2 -4
```

The exporter converts each parametrisation to P-T and P-S space and stores it in:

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
