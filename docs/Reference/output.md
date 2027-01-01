# Output format

PROTEUS writes simulation output to a directory inside `output/`. This page
documents the structure of that directory and the contents of the main output
files.

## Directory structure

A completed PROTEUS run produces:

```
output/<run_name>/
    runtime_helpfile.csv    # Main time-series output (tab-separated)
    init_coupler.toml       # Copy of the configuration used
    status                  # Exit status code and description
    proteus_00.log          # Log file (subsequent resumes: proteus_01.log, ...)
    plots/                  # Generated diagnostic plots
        plot_global.png
        plot_escape.png
        plot_interior.png
        ...
    data/                   # Module-specific output files
        <time>_atm.nc       # Atmosphere profiles (NetCDF, per snapshot)
        <time>.sflux        # Stellar spectrum from this time on, at the distance of the planet
        -1.sflux            # Stellar spectrum of today at 1 au (star.module = "mors")
        <time>_int.nc       # Aragog interior profile (NetCDF)
        <year>.json         # SPIDER interior state (whole-year name)
        tides_recent.dat    # Latest melt fraction and tidal heating (W/kg) per cell
        <time>_orbit.nc     # Tidal state and orbit substep (sp1d, ps1d and ps1d_evec)
        zalmoxis_output.dat # Mantle profile of the Zalmoxis or dummy structure (latest): r [m], P [Pa], rho [kg/m3], g [m/s2], T [K]; Aragog builds its mesh on it. Zalmoxis adds the surface pressure of its solve as the last line, "# surface_pressure_Pa = ..."
        <time>_zalmoxis.dat # Zalmoxis structure profile saved with each snapshot of a Zalmoxis + Aragog run, restored on resume
        spider_eos/         # Cached EOS lookup tables (if Aragog/SPIDER)
        ...
    observe/                # Synthetic observations (if enabled)
        transit_<source>_synthesis.csv   # Transit depth spectra
        eclipse_<source>_synthesis.csv   # Eclipse depth spectra
```

`<source>` is `outgas`, `profile`, or `offchem`, depending on
`observe.source`. With `observe.source = "all"` (default), PROTEUS writes one
pair of files per available source.

## Stellar spectrum files

`data/<time>.sflux` is a text file with 1 header line and 2 columns: the wavelength in nm, increasing, and the flux in erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$ at the planet.
The distance is the flux-weighted distance of the orbit, `star_spec_dist`.
`<time>` is the time of the spectrum in years with 3 decimals and `p` for the point, as in the names of the atmosphere files: `884p700.sflux` belongs to 884.7 yr.
A run of an older version named the file after the whole year (`884.sflux`); PROTEUS still reads these names, but 2 spectra of the same year share 1 file there, the later one.
A run writes a new file at the first step more than `params.dt.starspec` years after the last one, or when the star changes its effective temperature by more than 50 K or its $\log_{10} g$ by more than 0.1 (`star.module = "mors"`).

For a star with an evolution track:

- the integral of the flux over the wavelength, times 10$^{-3}$ for W m$^{-2}$, is the bolometric flux of the track at the age of the star, without `star.bol_scale`;
- the file reaches 1 mm. Where the last point with light of the spectrum of today lies earlier, a black body continues it from there, and the header names the wavelength: `black body above 2.49977583e+03 nm`;
- the file of a PHOENIX spectrum starts at 300 nm, and that of an observed spectrum or of your own file (`star_path`) at the first wavelength of that spectrum;
- a file has about 1 MB for a PHOENIX star and up to 90 MB for a MUSCLES star.

`data/-1.sflux` is the spectrum of today at 1 au, before any change with age: a copy of the file of an observed star with its own header, or the PHOENIX spectrum of the star. [The light of the star](../Explanations/star_light.md) explains how the files are made.

## Orbit snapshots

The orbit snapshot supplies the tidal response, heat source, melt fraction and orbit substep for the first step after a restart.
PROTEUS writes `data/<time>_orbit.nc` in NetCDF format once the tidal responses are available.

- For [star-planet tides](../How-to/usage_running.md#resuming-a-run-with-star-planet-tides) (`orbit.star_planet_model = 'sp1d'` and `orbit.perturber = 'star'`), the file holds the response of the planet to the star. The star has no tidal response in this model.
- For [satellite tides](../How-to/usage_running.md#resuming-a-run-with-a-satellite) (`orbit.satellite.include_satellite = true` and `orbit.planet_satellite_model` set to `ps1d` or `ps1d_evec`), the file holds the response of the planet to the satellite and that of the satellite to the planet.

NetCDF checks the Fletcher32 checksum of each array chunk on read.
If the check fails, PROTEUS treats the snapshot as damaged.
The check can miss damage that affects both the data and the checksum.
The time in years has three decimal places, with `p` for the decimal point.
For example, the orbit snapshot at 12.25 yr is `12p250_orbit.nc`.

In the tables, *all* means `sp1d`, `ps1d` and `ps1d_evec`.
*Satellite* means `ps1d` and `ps1d_evec`.
Only `ps1d_evec` uses the evection filter and the fine samples, so only its snapshot stores them.

| Attribute | Models | Meaning |
|---|---|---|
| `model`, `module` | All | Orbit model and tidal response module |
| `Time`, `axial_period` | All | Time (yr) and planetary spin period (s) |
| `dt_yr` | All | Adaptive orbit substep (yr), or -1 if unset |
| `semimajorax`, `eccentricity` | `sp1d` | Planetary semi-major axis (m) and eccentricity |
| `semimajorax_sat`, `eccentricity_sat` | Satellite | Satellite semi-major axis (m) and eccentricity |
| `axial_period_sat`, `evection_angle` | Satellite | Satellite spin period (s) and evection angle (rad) |
| `fine_csv_last_t_yr`, `fine_csv_next_target_yr` | `ps1d_evec` | Last sample time and next target time in years. A value of -1 means unset. The next target can be negative infinity before the first sample outside the band. |
| `active` | `ps1d_evec` | 1 when the evection resonance filter is on, otherwise 0 |
| `zone` | `ps1d_evec` | 1 when the filter is on or the absolute relative distance from resonance is at most `orbit.solver.resonance_margin_approach`, otherwise 0 |
| `cooldown` | `ps1d_evec` | Steps for which the limit on time step growth remains in force after the satellite leaves the zone, if enabled |

| Array | Models | Meaning |
|---|---|---|
| `nmk` | All | Degree, order and frequency index for each mode |
| `phi`, `tides` | All | Melt fraction and tidal heating (W/kg) per interior cell |
| `planet_sigma` | All | Forcing frequencies on the planet (rad/s) |
| `planet_real`, `planet_imag` | All | Real and imaginary parts of the planet's dimensionless Love numbers per mode |
| `satellite_sigma` | Satellite | Forcing frequencies on the satellite (rad/s) |
| `satellite_real`, `satellite_imag` | Satellite | Real and imaginary parts of the satellite's dimensionless Love numbers per mode |
| `ecc_history` | `ps1d_evec` | Recent pairs of time (yr) and satellite eccentricity |
| `band_history` | `ps1d_evec` | Up to 2 relative distances from resonance |

## Status codes

The `status` file contains a single integer followed by a human-readable
description. Only the process that runs the simulation writes it: `proteus start`,
or a worker of an [inference](../How-to/inference.md). When a grid case ends without a
final code, `proteus grid` or its Slurm job script writes 25 or 30 for it. Commands that
read a run, such as `proteus plot` and `proteus offchem`, leave the file as it is.

If `proteus start` or `proteus start -r` cannot load the configuration, it writes code 20
in the named output folder. If an unknown or retired key prevents the start, a run that
ended in completion or error keeps its status and the reason in the file. The other files
stay as they are. Invalid TOML and `params.out.path = "auto"` name no output folder,
so neither writes a status file.

The codes are:

| Code | Meaning |
|------|---------|
| 0 | Started |
| 1 | Running |
| 10 | Completed: mantle solidified |
| 11 | Completed: maximum clock runtime |
| 12 | Completed: maximum iterations reached |
| 13 | Completed: target time reached |
| 14 | Completed: net flux is small (radiative equilibrium) |
| 15 | Completed: atmosphere escaped |
| 16 | Completed: planet disintegrated |
| 17 | Completed: satellite escaped |
| 18 | Completed: satellite disintegrated |
| 19 | Completed: volatile O spent (with atmodeller under `planet.fO2_source = "from_O_budget"`, the O that the solve sees is at or below the lower of the [mass threshold](../Explanations/outgas.md#terms-used-on-this-page) and 10$^6$ kg while H, C, N or S is above the mass threshold) |
| 20 | Error: configuration, missing data, or an error without a code of its own |
| 21 | Error: interior module |
| 22 | Error: atmosphere module |
| 23 | Error: stellar module |
| 24 | Error: chemistry module |
| 25 | Error: killed or crashed |
| 26 | Error: tidal module |
| 27 | Error: outgassing module |
| 28 | Error: escape module |
| 29 | Completed: planet evaporated |
| 30 | Error: killed for memory (written by the Slurm job script) |
| 31 | Error: the rise of `T_magma` was [limited again and again](../Explanations/coupling_loop.md#convergence-and-termination) (with `surface_flux_law = "follow"`) |
| 32 | Error: a rejected atmosphere solve [gives a wrong heat loss](../Explanations/coupling_loop.md#stop-on-a-wrong-heat-loss) |

## Helpfile columns

The `runtime_helpfile.csv` is a tab-separated file with one row per coupling
iteration. All quantities use SI units unless noted otherwise. The columns
are grouped by category below.

The first line holds the column names, and every line ends with a newline (LF or
CRLF). Each float is written in the shortest form that reads back as the same double,
and a missing value as the token `nan`. `read_helpfile_table` in `proteus.utils.coupler`
reads the file exactly and splits a tab-separated file on tabs. It raises
`HelpfileFormatError` for a file whose content it cannot read: no header line, a row
whose field count differs from the header, a last line without its newline, a NUL byte,
a lone carriage return, bytes that are not UTF-8, text pandas cannot tokenise, a column
of text, or fewer data rows than the caller needs (`min_rows`, which a resume leaves at
0 and the inference readers set to 1). A missing file or a directory in its place
raises the operating system's error.

<!-- BEGIN GENERATED: helpfile-matrix -->
<!-- Generated by tools/generate_output_reference.py; edit src/proteus/, not these tables -->
Each iteration carries the previous row forward and overwrites only the columns the active modules produce, so a column whose producer is not part of the current configuration keeps its previous value (initially zero) for the whole run. The "written when" column names the configuration that actually writes each column. The "Read by" column names modules that consume each column, and can over-approximate when consumers read keys through variable or template loops, or under-approximate when consumers read keys dynamically at runtime through computed keys. The "(possible)" label marks consumers in consumers_possible that read columns only conditionally, such as for specific species.

### Model tracking

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `Time` | `yr` |  | `proteus.py` | always | accretion, atmos_chem, atmos_clim, escape, interior_energetics, interior_struct, main loop, observe, orbit, outgas, plot, utils |
| `dt_hysteresis_remaining` | `1` | accepted speed-up requests still limited by hysteresis_sfinc after this step | `proteus.py` | always | main loop |
| `cmb_cut_step_end` | `yr` | end time of the step that a melt level of the lowest mantle cell cut at this row, the time the next step aims at; 0 on a row at the end of a full step | `interior_energetics/aragog.py`<br>`proteus.py` | always; interior_energetics.module = "aragog" | interior_energetics |
| `escape_dt_limit` | `yr` | upper limit on the next step from escape before the timestep floor, zero after a step without a loss | `proteus.py` | always | main loop |

### Orbital and spin parameters of planet

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `semimajorax` | `m` | semi-major axis | `accretion/wrapper.py`<br>`orbit/orbit.py`<br>`orbit/parameterized.py`<br>`orbit/wrapper.py` | always; orbit.evolve = true | accretion, escape, observe, orbit, plot, star |
| `sma_dot_planet` | `m s-1` | semi-major axis derivative | `orbit/orbit.py`<br>`orbit/satellite.py` | orbit.evolve = true; orbit.satellite = true |   |
| `separation` | `m` | time-averaged separation | `orbit/wrapper.py` | always | orbit, plot, utils |
| `perihelion` | `m` | lowest point in orbit | `orbit/wrapper.py` | always | orbit |
| `orbital_period` | `s` | orbital duration | `orbit/wrapper.py` | always | observe, orbit, plot |
| `eccentricity` | `1` | orbital eccentricity | `accretion/wrapper.py`<br>`orbit/orbit.py`<br>`orbit/parameterized.py`<br>`orbit/wrapper.py` | always; orbit.evolve = true | accretion, escape, orbit, plot, star |
| `ecc_dot_planet` | `1 s-1` | eccentricity derivative | `orbit/orbit.py`<br>`orbit/satellite.py` | orbit.evolve = true; orbit.satellite = true |   |
| `dEdt_orb` | `W` | orbital energy rate of a prescribed track | `orbit/parameterized.py` | always | orbit |
| `plan_star_am` | `kg m2 s-1` | angular momentum of star+planet | `orbit/orbit.py` | orbit.evolve = true |   |
| `axial_period` | `s` | day length of planet around its axis | `orbit/common.py`<br>`orbit/orbit.py`<br>`orbit/satellite.py`<br>`orbit/wrapper.py` | always; orbit.evolve = true; orbit.satellite = true | atmos_clim, orbit, plot, utils |
| `Imk2` | `1` | Imaginary part of k2 Love Number | `orbit/wrapper.py` | always | orbit |
| `longitude` | `deg` | column longitude relative to substellar point | `atmos_clim/agni.py`<br>`orbit/wrapper.py` | always; atmos_clim.module = "agni" | atmos_clim |
| `latitude` | `deg` | column latitude relative to substellar point | `atmos_clim/agni.py`<br>`orbit/wrapper.py` | always; atmos_clim.module = "agni" | atmos_clim |

### Satellite system

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `semimajorax_sat` | `m` | semi-major axis | `orbit/satellite.py`<br>`orbit/wrapper.py` | always; orbit.satellite = true | orbit, plot, utils |
| `sma_dot_sat` | `m s-1` | semi-major axis derivative | `orbit/satellite.py` | orbit.satellite = true |   |
| `separation_sat` | `m` | time-averaged separation | `orbit/wrapper.py` | always | utils |
| `perigee` | `m` | lowest point in orbit | `orbit/wrapper.py` | always | orbit |
| `orbital_period_sat` | `s` | orbital duration | `orbit/wrapper.py` | always | orbit, plot |
| `eccentricity_sat` | `1` | orbital eccentricity of satellite | `orbit/satellite.py`<br>`orbit/wrapper.py` | always; orbit.satellite = true | orbit, plot |
| `ecc_dot_sat` | `1 s-1` | eccentricity derivative | `orbit/satellite.py` | orbit.satellite = true |   |
| `plan_sat_am` | `kg m2 s-1` | angular momentum of satellite+planet | `orbit/satellite.py` | orbit.satellite = true | orbit, plot |
| `axial_period_sat` | `s` | day length of satellite around its axis | `orbit/satellite.py`<br>`orbit/wrapper.py` | always; orbit.satellite = true | orbit, plot, utils |
| `R_sat` | `m` | radius of satellite | `orbit/wrapper.py` | always | orbit |
| `M_sat` | `kg` | mass of satellite | `orbit/wrapper.py` | always | orbit |
| `C_sat` | `kg m2` | principal moment of inertia of satellite | `orbit/wrapper.py` | always | orbit |
| `evection_angle` | `rad` | evection angle | `orbit/satellite.py`<br>`orbit/wrapper.py` | always; orbit.satellite = true | orbit, plot |
| `evection_dt_cap_yr` | `yr` | next macro-step dt cap, rate + growth limiter folded in | `orbit/satellite.py` | orbit.satellite = true | interior_energetics |

### Planet structure

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `R_int` | `m` | interior radius | `interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | atmos_chem, atmos_clim, escape, interior_energetics, interior_struct, main loop, observe, orbit, outgas, plot, utils |
| `M_int` | `kg` | interior mass | `interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | atmos_clim, interior_energetics, interior_struct, orbit, outgas, utils |
| `M_planet` | `kg` | total planet wet+dry mass | `interior_energetics/wrapper.py` | always | accretion, atmos_clim, escape, interior_energetics, interior_struct, orbit, plot, utils |
| `M_vaps` | `kg` | vapourised rock mass, including the vapourised oxygen | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `R_core` | `m` | core radius | `interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | interior_energetics, interior_struct, main loop, utils |
| `C_int` | `kg m2` | principal moment of inertia of planet | `interior_energetics/common.py`<br>`orbit/common.py` | always | orbit |
| `R_solvus` | `m` | solvus radius for global_miscibility mode | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics, interior_struct, main loop |
| `P_solvus` | `Pa` | solvus pressure for global_miscibility mode | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_struct, main loop |
| `T_solvus` | `K` | solvus temperature for global_miscibility mode | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_struct, main loop |
| `P_center` | `Pa` | central pressure from Zalmoxis structure ; 0 for SPIDER, which models the mantle only | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics, interior_struct |
| `P_cmb` | `Pa` | core-mantle boundary pressure, from Zalmoxis structure or SPIDER's basic-node pressure profile | `interior_energetics/spider.py`<br>`interior_struct/zalmoxis.py` | interior_energetics.module = "spider"; interior_struct.module = "zalmoxis" | interior_energetics, interior_struct, utils |
| `core_density` | `kg m-3` | core density from structure solver | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_energetics.module = "aragog"; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | interior_energetics, interior_struct, orbit |
| `core_heatcap` | `J kg-1 K-1` | core heat capacity | `interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | interior_energetics |
| `X_H2_int` | `1` | H2 mass fraction in interior (sub-Neptune mode) | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_struct |
| `struct_mass_desync_frac` | `1` | \|trapezoid - ODE accumulator\| / accumulator structure mass self-consistency | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_struct |
| `struct_core_T_used` | `1` | 1 when the last Zalmoxis solve set its core temperature from the core temperature table, else 0 | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics, interior_struct |
| `struct_core_T_excess` | `1` | largest distance of a core node of that solve beyond the core temperature table, as a fraction of its pressure range | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics |
| `struct_ref_time` | `yr` | time of the last structure update, the reference of the structure triggers; before the first, the time of the initial condition | `interior_energetics/wrapper.py`<br>`proteus.py` | always | interior_energetics, main loop |
| `struct_ref_T_magma` | `K` | T_magma at the last structure update, the reference of the dT/T trigger; before the first, T_magma after the initial condition | `interior_energetics/wrapper.py`<br>`proteus.py` | always | interior_energetics, main loop |
| `struct_ref_Phi` | `1` | Phi_global at the last structure update, the reference of the dPhi trigger; before the first, Phi_global after the initial condition | `interior_energetics/wrapper.py`<br>`proteus.py` | always | interior_energetics, main loop |
| `struct_ref_w_H2O_liquid` | `1` | dissolved H2O mass fraction of the mantle at the last structure update, the reference of the composition trigger | `interior_energetics/wrapper.py` | always | interior_energetics |
| `struct_ref_w_H2_liquid` | `1` | dissolved H2 mass fraction of the mantle at the last structure update, the reference of the composition trigger | `interior_energetics/wrapper.py` | always | interior_energetics |

### Temperatures

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `T_surf` | `K` | global surface temperature | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`atmos_clim/wrapper.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/zalmoxis.py`<br>`proteus.py` | always; atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus"; interior_energetics.module = "boundary"; interior_struct.module = "zalmoxis" | atmos_chem, atmos_clim, escape, interior_energetics, interior_struct, main loop, plot, utils |
| `T_magma` | `K` | global outgassing temperature | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/zalmoxis.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog"; interior_struct.module = "zalmoxis" | atmos_clim, interior_chem, interior_energetics, interior_struct, main loop, outgas, plot, utils |
| `lid_weight` | `1` | weight of the Aragog sub-grid lid | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | atmos_clim, interior_energetics, outgas |
| `lid_conductance` | `W m-2 K-1` | conductance of the Aragog sub-grid lid | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | atmos_clim |
| `lid_delta` | `m` | thickness of the Aragog sub-grid lid; 0 without the lid, read with lid_weight | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | outgas |
| `lid_delta_on` | `m` | onset thickness of the Aragog sub-grid lid; 0 without the lid | `interior_energetics/aragog.py` | interior_energetics.module = "aragog" |   |
| `lid_T_surface` | `K` | surface temperature of the Aragog sub-grid lid | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" |   |
| `lid_T_base` | `K` | base temperature of the Aragog sub-grid lid | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | atmos_clim |
| `lid_T_node` | `K` | top basic node of the Aragog mesh | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | atmos_clim |
| `lid_F_open` | `W m-2` | start flux of the open part 1 - w, per open area | `atmos_clim/wrapper.py` | always |   |
| `lid_F_resid` | `W m-2` | residual F_atm - B of the atmosphere solve against the skin balance B of the call, per total area; 0 without a lid; a call with a size above 1 W m-2 or not finite logs a warning | `atmos_clim/wrapper.py` | always | atmos_clim |
| `lid_F_diff` | `W m-2` | F_int of the step minus the F_atm it started from; 0 in grey_body mode and with surface_flux_law = 'follow' | `interior_energetics/aragog.py` | interior_energetics.module = "aragog" |   |
| `lid_weight_max` | `1` | largest weight of the Aragog sub-grid lid over the accepted states of the step | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | interior_energetics |
| `lid_slope_guard` | `1` | slope guard of the lid slope (cap and open part) in the step that ends at this row: 0 none, 2 slope cut at the grey secant of the 2 rows, 3 a live lid took the newest usable earlier secant, 4 a live lid took the grey tangent (no usable secant in the run), 5 as 3 with that secant cut at the grey tangent; a cap re-solve records the code of its own secant | `interior_energetics/aragog.py` | interior_energetics.module = "aragog" |   |
| `T_magma_clipped` | `1` | 1 where the step clipped a rise of T_magma, else 0 | `interior_energetics/boundary.py`<br>`interior_energetics/wrapper.py` | always; interior_energetics.module = "boundary" | utils |
| `T_cmb` | `K` | core temperature: the bottom mantle cell, or the core state with core_bc = core_module or bower2018 | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" | interior_energetics |
| `T_cmb_node` | `K` | mantle temperature at the core-mantle boundary basic node; with core_bc = core_module the temperature of the bottom-cell entropy at the pressure of that node in the interior step: P_cmb of the structure at the start of the step, moved by the gas since its solve with interior_struct.zalmoxis.gas_pressure = follow; on the row of a giant impact, P_cmb of the grown structure. The CMB contrast is T_cmb - T_cmb_node, or core_T_top - T_cmb_node with stratification or a solid iron layer | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" |   |
| `T_cmb_liquidus` | `K` | liquidus temperature at the pressure of the core-mantle boundary; Aragog only, 0 otherwise | `interior_energetics/core_transition.py` | interior_energetics.module = "aragog" |   |
| `T_cmb_solidus` | `K` | solidus temperature at the pressure of the core-mantle boundary; Aragog only, 0 otherwise | `interior_energetics/core_transition.py` | interior_energetics.module = "aragog" |   |
| `T_eqm` | `K` | grey radiative equilibrium temperature | `proteus.py`<br>`star/wrapper.py` | always | escape, interior_energetics, interior_struct, star |
| `T_skin` | `K` | grey radiative skin temperature | `star/wrapper.py` | always | atmos_clim |
| `T_surface_initial` | `K` | self-consistent T_surf from accretion mode | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics |
| `T_surf_accr` | `K` | surface temperature from accretion energy balance | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |
| `DeltaT_accretion` | `K` | accretion-energy DeltaT contribution | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |
| `DeltaT_adiabat` | `K` | adiabatic DeltaT contribution | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |
| `DeltaT_differentiation` | `K` | core-mantle differentiation DeltaT contribution | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |
| `U_grav_diff` | `J` | gravitational binding energy (differentiated) | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |
| `U_grav_undiff` | `J` | gravitational binding energy (undifferentiated) | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" |   |

### Planet energy fluxes

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `F_int` | `W m-2` | flux from top of interior, the mean over the step with surface_flux_law = 'follow' | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`proteus.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider" | atmos_clim, escape, interior_energetics, plot, utils |
| `F_atm` | `W m-2` | flux from top of atmosphere | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`proteus.py` | always; atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_chem, atmos_clim, interior_energetics, main loop, plot, utils |
| `F_atm_slope` | `W m-2 K-1` | change of F_atm per kelvin of T_magma, for surface_flux_law = 'follow'; 0 with the held flux | `atmos_clim/agni.py` | atmos_clim.module = "agni" | atmos_clim, interior_energetics, utils |
| `F_atm_T_magma` | `K` | T_magma of the atmosphere solve that gave F_atm and F_atm_slope; 0 with the held flux | `atmos_clim/agni.py` | atmos_clim.module = "agni" | atmos_clim |
| `F_net` | `W m-2` | flux difference F_int-F_atm; with surface_flux_law = 'follow' F_int is a step mean, so this also holds the change of the flux inside the step | `atmos_clim/wrapper.py` | always |   |
| `F_olr` | `W m-2` | outgoing longwave radiation | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim, interior_energetics, plot |
| `F_sct` | `W m-2` | outgoing shortwave radiation | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim, plot |
| `F_ins` | `W m-2` | incoming instellation flux | `star/wrapper.py` | always | atmos_clim, escape, observe, plot, star |
| `F_xuv` | `W m-2` | incoming XUV radiation flux | `star/wrapper.py` | always | escape, star |
| `bol_scale` | `1` | bolometric scaling factor | `star/wrapper.py` | always | atmos_clim, observe, star |
| `tau_atm_TOA` | `1` | optical depth at TOA, at ref wavelength | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `tau_atm_surface` | `1` | optical depth at surface, at ref wavelength | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `atm_Ra_max` | `1` | maximum Rayleigh number across levels | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `atm_t_conv_over_t_rad` | `1` | convective vs radiative timescale ratio | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `interior_converged` | `1` | interior solve outcome: +1 solved, -1 failed: the old state is kept (a skipped step) or, in the boundary interior, the step ends early, 0 no record | `interior_energetics/boundary.py`<br>`interior_energetics/wrapper.py`<br>`utils/solve_outcomes.py` | always; interior_energetics.module = "boundary" | utils |
| `struct_converged` | `1` | outcome of the structure updates: +1 solved, -1 or -2 for 1 or 2 failures with the old structure kept, 0 no update, a rejected radius increase or no record | `interior_energetics/wrapper.py`<br>`utils/solve_outcomes.py` | always | interior_energetics, utils |
| `atm_converged` | `1` | atmosphere solve outcome: +1 converged, -1 rejected or unusable column, 0 no solve | `atmos_clim/wrapper.py` | always | atmos_clim, interior_energetics, utils |
| `atm_levels_stale` | `1` | consecutive iterations without a converged solve of this run | `atmos_clim/wrapper.py` | always | atmos_clim |
| `atm_nonphysical_iters` | `1` | columns that could not set the energy balance since the last converged solve | `atmos_clim/wrapper.py` | always | atmos_clim, main loop |
| `atm_fluxes_carried` | `1` | 1 when F_atm, F_olr, F_sct and the albedo come from the last converged solve | `atmos_clim/wrapper.py` | always | atmos_clim, interior_energetics, main loop |
| `F_tidal` | `W m-2` | tidal power per unit area at the top of the mantle | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider" | interior_energetics, orbit, plot, utils |
| `F_radio` | `W m-2` | radiogenic power per unit area at the top of the mantle | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider" | interior_energetics, plot, utils |
| `F_cmb` | `W m-2` | heat flux at the CMB (signed, +out-of-core) | `interior_energetics/aragog.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider" | utils |

### Planet interior properties

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `gravity` | `m s-2` | surface gravity | `interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | atmos_chem, atmos_clim, escape, interior_energetics, interior_struct, outgas, utils |
| `Phi_global` | `1` | mantle melt mass-fraction | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`outgas/layer_trapping.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" | accretion, interior_energetics, interior_struct, main loop, outgas, plot, utils |
| `Phi_global_vol` | `1` | mantle melt volume-fraction | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" |   |
| `RF_depth` | `1` | depth of rheological front | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" | interior_energetics, plot |
| `phi_cmb` | `1` | melt mass fraction of the lowest mantle cell; Aragog only, 0 otherwise | `interior_energetics/core_transition.py` | interior_energetics.module = "aragog" |   |
| `cmb_bed_thickness` | `m` | thickness of the layer above the core in which every cell holds less melt than interior_energetics.rfront_loc; Aragog only, 0 otherwise | `interior_energetics/core_transition.py` | interior_energetics.module = "aragog" |   |
| `M_core` | `kg` | dry mass of core; with Zalmoxis the core mass of the solve, the mass inside R_core | `interior_energetics/aragog.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/dummy.py`<br>`interior_struct/zalmoxis.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "spider"; interior_struct.module = "dummy"; interior_struct.module = "zalmoxis" | interior_energetics, interior_struct, outgas |
| `M_mantle` | `kg` | mass of mantle, with the dissolved volatiles where the structure includes them (dry_mantle = false) | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/impact_structure.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/dummy.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; giant impact, interior_energetics.module = "aragog"; interior_energetics.module = "spider"; interior_struct.module = "dummy" | interior_energetics, interior_struct, main loop, outgas |
| `M_core_target` | `kg` | core mass target of the Zalmoxis structure; 0 with another structure module | `accretion/wrapper.py`<br>`interior_struct/zalmoxis.py` | always; interior_struct.module = "zalmoxis" | accretion, interior_struct |
| `M_core_solve` | `kg` | core mass of the last accepted Zalmoxis solve, equal to M_core; 0 with another structure module | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics |
| `M_int_struct` | `kg` | interior mass of the last secant or post-init impact solve of the dummy structure; 0 with another structure module | `interior_struct/dummy.py` | interior_struct.module = "dummy" | accretion, interior_energetics, interior_struct, main loop |
| `M_dissolved_target` | `kg` | dissolved volatile and noble-gas element mass less O_kg_from_silicate inside the target of the last accepted Zalmoxis solve (0 with zalmoxis.dry_mantle = true or another structure module) | `interior_struct/zalmoxis.py` | interior_struct.module = "zalmoxis" | interior_energetics, interior_struct |
| `M_mantle_solid` | `kg` | dry mass of solid-phase mantle | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/dummy.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog"; interior_struct.module = "dummy" | interior_energetics, interior_struct |
| `M_mantle_liquid` | `kg` | dry mass of liquid-phase mantle | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py`<br>`interior_struct/dummy.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog"; interior_struct.module = "dummy" | interior_energetics, interior_struct |
| `T_pot` | `K` | characteristic mantle potential temperature | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/dummy.py`<br>`interior_energetics/spider.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "dummy"; interior_energetics.module = "spider"; giant impact, interior_energetics.module = "aragog" |   |
| `boundary_layer_thickness` | `m` | conductive skin thickness given to the atmosphere, written by the skin step over any interior value; 0 for a fixed surface under 'saturation' | `atmos_clim/surface_skin.py`<br>`interior_energetics/aragog.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/spider.py` | always; interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "spider" | atmos_clim, interior_energetics |
| `boundary_layer_conductivity` | `W m-1 K-1` | conductive skin conductivity given to the atmosphere, 0 for a fixed surface under 'saturation' | `atmos_clim/surface_skin.py` | always | atmos_clim, plot |
| `core_r_icb` | `m` | inner-core boundary radius; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" |   |
| `core_C_eff` | `J K-1` | core effective heat capacity incl. nucleation terms with core_bc = core_module, core_heatcap * tfac_core_avg * M_core of the solver with core_bc = energy_balance, 0 otherwise | `interior_energetics/aragog_core.py`<br>`interior_energetics/aragog_core_balance.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module"; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "energy_balance" | utils |
| `core_dynamo_margin` | `W K-1` | entropy margin for dynamo action; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" |   |
| `core_B_rms` | `T` | rms field (CHR09; superadiabatic reference flux, 0 when subadiabatic); computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" |   |
| `core_regime` | `1` | crystallisation code: 0 fully liquid, 1 freezing from the centre outwards, 4 fully frozen; 2 (from the top) and 3 (snow) do not appear, Aragog ends the run at such a state; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" |   |
| `core_strat_depth` | `m` | thermally stratified layer depth below the CMB; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" |   |
| `core_T_top` | `K` | temperature at the top of the core, the top shell cell with stratification, the iron surface above a solid layer (solid_creep), else T_cmb; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module"; giant impact, interior_energetics.module = "aragog" |   |

### Energy-conservation columns

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `E_th_mantle` | `J` | thermal-energy proxy (do not use for conservation) | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider" |   |
| `E_state_J` | `J` | mantle enthalpy, the sum of cell mass times specific enthalpy, without the colder crust of a live lid (diagnostic only) | `interior_energetics/aragog.py` | interior_energetics.module = "aragog" |   |
| `E_state_cons_J` | `J` | equal to E_state_J (diagnostic only) | `interior_energetics/aragog.py` | interior_energetics.module = "aragog" | utils |
| `Q_radio_W` | `W` | instantaneous radiogenic power summed over heated cells | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider" |   |
| `Q_tidal_W` | `W` | instantaneous tidal power summed over heated cells | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "spider" |   |
| `step_dE_F_int_J` | `J` | per-call ∫ -F_int*A_int dt | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_F_cmb_J` | `J` | per-call ∫ +F_cmb*A_cmb dt | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_Q_radio_J` | `J` | per-call ∫ +Q_radio dt (predicted side) | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_Q_tidal_J` | `J` | per-call ∫ +Q_tidal dt (predicted side) | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_Q_radio_cons_J` | `J` | equal to step_dE_Q_radio_J (diagnostic) | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" |   |
| `step_dE_Q_tidal_cons_J` | `J` | equal to step_dE_Q_tidal_J (diagnostic) | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" |   |
| `step_solver_residual_J` | `J` | per-call entropy-ODE LHS-RHS | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_compression_J` | `J` | mantle enthalpy change at fixed entropy from a structure solve or, with gas_pressure = 'follow', a change in gas pressure (diagnostic). A skipped interior step records zero with no later entry for that change, and a restart without replay can omit the enthalpy of a pending structure or gas pressure change. | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" |   |
| `step_dE_state_heat_J` | `J` | per-call entropy-transported heat content change | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog" | utils |
| `step_dE_impact_J` | `J` | giant-impact re-melt heat injection (both residual sides) | `interior_energetics/aragog.py`<br>`interior_energetics/wrapper.py`<br>`proteus.py` | always; interior_energetics.module = "aragog"; giant impact, interior_energetics.module = "aragog" | interior_energetics, utils |
| `step_dE_impact_core_J` | `J` | giant-impact core heat on the first kept row after the impact: with core_bc = core_module the T_core lift under the refitted profile; with core_bc = energy_balance the change of core_C_eff * T_cmb_node from the end of the landing step to the start of the next call, the structure update of that call included; 0 otherwise | `interior_energetics/aragog_core.py`<br>`interior_energetics/aragog_core_balance.py`<br>`proteus.py` | always; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module"; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "energy_balance" | utils |
| `step_dE_impact_core_refit_J` | `J` | giant-impact core refit content change at the pre-impact T_core (the added iron's heat from the profile reference), on the first kept row after the impact; computed only with core_bc = core_module, 0 otherwise | `interior_energetics/aragog_core.py`<br>`proteus.py` | always; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module" | utils |
| `step_dE_struct_core_J` | `J` | change of the core heat content across the structure updates since the last kept interior call, positive when the heat content rises; with core_bc = core_module the core keeps its mass and total entropy, and as the rule keeps entropy and the heat content is an energy, with an inner core the term also holds the latent and gravitational energy of the mass that freezes or melts at the update, which the rule does not put into the core, and the change of the reference from which each budget counts that energy; with core_bc = energy_balance the change of core_C_eff * T_cmb_node, except at the update after an impact (step_dE_impact_core_J); 0 otherwise | `interior_energetics/aragog_core.py`<br>`interior_energetics/aragog_core_balance.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module"; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "energy_balance"; interior_energetics.module = "aragog" | utils |
| `E_state_heat_cons_J` | `J` | cumulative sum of step_dE_state_heat_J across rows | `utils/coupler.py` | always |   |
| `dE_predicted_cons_J` | `J` | cumulative sum of boundary fluxes + step_dE_Q_*_J | `utils/coupler.py` | always |   |
| `E_residual_cons_J` | `J` | E_state_heat_cons_J - dE_predicted_cons_J | `utils/coupler.py` | always |   |
| `E_residual_cons_frac` | `1` | E_residual_cons_J / max(\|E_state_heat_cons_J\|, 1 J) | `utils/coupler.py` | always |   |
| `solver_residual_J` | `J` | cumulative entropy-ODE LHS-RHS residual | `utils/coupler.py` | always |   |
| `step_dE_core_J` | `J` | core heat change over the call net of its internal source, plus the jump of the heat content since the last kept call; computed only with core_bc = core_module or energy_balance, 0 otherwise | `interior_energetics/aragog_core.py`<br>`interior_energetics/aragog_core_balance.py`<br>`interior_energetics/wrapper.py` | interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "core_module"; interior_energetics.module = "aragog", interior_energetics.aragog.core_bc = "energy_balance"; interior_energetics.module = "aragog" | utils |
| `E_core_residual_J` | `J` | cumulative core ledger: sum(step_dE_core_J + step_dE_F_cmb_J - step_dE_impact_core_J - step_dE_impact_core_refit_J - step_dE_struct_core_J); computed only with core_bc = core_module or energy_balance, 0 otherwise | `utils/coupler.py` | always | utils |
| `E_core_residual_frac` | `1` | E_core_residual_J / max(sum(\|step_dE_F_cmb_J\| + \|the 3 booked terms\|), 1 J); a booked term equals the jump it explains by construction, so the fraction checks the bookkeeping of those terms and the solver's core heat against its CMB flux; computed only with core_bc = core_module or energy_balance, 0 otherwise | `utils/coupler.py` | always |   |
| `Cp_eff` | `J kg-1 K-1` | mean specific heat (Aragog divides the sum of cell heat capacities by the sum of cell masses. The direct JAX runner uses the same mass sum with a lower limit of 1 kg.) | `interior_energetics/aragog.py`<br>`interior_energetics/aragog_jax.py`<br>`interior_energetics/boundary.py`<br>`interior_energetics/spider.py` | interior_energetics.module = "aragog"; interior_energetics.module = "boundary"; interior_energetics.module = "spider" |   |

### Host star properties

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `M_star` | `kg` | mass of star | `star/wrapper.py` | always | orbit |
| `R_star` | `m` | photospheric radius | `star/wrapper.py` | always | atmos_chem, atmos_clim, observe, orbit, plot, star |
| `age_star` | `yr` | age relative to deuterium fusion 'stellar birthline' | `proteus.py` | always | escape, main loop, star |
| `T_star` | `K` | photospheric temperature | `star/wrapper.py` | always | atmos_clim, main loop, observe, star |
| `star_inst_time` | `yr` | time of the last update of the stellar radius, temperature and fluxes | `proteus.py` | always | main loop |
| `star_spec_time` | `yr` | time of the last update of the stellar spectrum | `proteus.py` | always | atmos_clim, main loop, observe, star, utils |
| `star_spec_age` | `yr` | star age of that spectrum | `proteus.py` | always | main loop, star |
| `star_spec_dist` | `m` | flux-weighted star-planet distance that spectrum is scaled to; 0 before the first | `proteus.py` | always | atmos_chem, main loop, observe, utils |
| `star_spec_temp` | `K` | photospheric temperature of the star at that spectrum; 0 before the first | `atmos_clim/rayleigh.py`<br>`proteus.py` | always | atmos_clim, main loop |

### Planet observational properties

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `p_obs` | `bar` | transit pressure level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim |
| `R_obs` | `m` | transit radius | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim, escape, observe, orbit, plot |
| `T_obs` | `K` | transit temperature | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim, escape |
| `g_obs` | `m s-2` | transit gravity | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim |
| `rho_obs` | `kg m-3` | transit bulk density | `atmos_clim/wrapper.py` | always |   |
| `transit_depth` | `1` | primary transit light curve depth | `atmos_clim/wrapper.py` | always | plot |
| `eclipse_depth` | `1` | secondary eclipse light curve depth | `atmos_clim/wrapper.py` | always | plot |
| `albedo_pl` | `1` | INPUT bond albedo from config: constant value (0 to 1) | `atmos_clim/wrapper.py` | always | atmos_clim, plot |
| `bond_albedo` | `1` | OUTPUT calculated bond albedo from radtrans: SW_UP/SW_DN, zero if no scattering | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`atmos_clim/wrapper.py` | always; atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim, plot |

### Atmospheric composition from outgassing

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `M_ele` | `kg` | mass of the volatile and noble elements less the O from the silicate, so it can be below 0; rock vapour excluded | `interior_energetics/wrapper.py`<br>`outgas/wrapper.py` | always | interior_energetics, outgas |
| `M_atm` | `kg` | total mass of atmosphere | `accretion/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, outgas, plot, utils |
| `P_surf` | `bar` | total surface pressure | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `P_vap` | `bar` | rock vapour surface pressure | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `P_vol` | `bar` | volatiles surface pressure | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `atm_kg_per_mol` | `kg mol-1` | outgassed atmosphere MMW | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, outgas |
| `atm_extended` | `1` | 1 when the gas mass of the last usable AGNI column depends on where it ends, here or at the pressures without this flag | `atmos_clim/agni.py`<br>`atmos_clim/wrapper.py`<br>`outgas/mass_factor.py`<br>`proteus.py` | always; atmos_clim.module = "agni" | atmos_clim, main loop, outgas |
| `atm_mass_factor` | `1` | gas mass of the last usable AGNI column over the flat mass 4 pi R_int^2 P_surf/gravity, P_surf in Pa; 0 while no AGNI column has converged | `atmos_clim/agni.py`<br>`atmos_clim/wrapper.py`<br>`proteus.py` | always; atmos_clim.module = "agni" | atmos_clim, main loop, outgas |
| `atm_mass_factor_used` | `1` | factor c between gas mass and pressure in this row, M_atm = 4 pi R_int^2 c P_surf/gravity; 1 for a flat layer | `outgas/mass_factor.py`<br>`proteus.py` | always | main loop, outgas |
| `atm_mass_passes` | `1` | repeats of the outgassing and the AGNI column in this row that converged | `outgas/mass_factor.py`<br>`proteus.py` | always | outgas |
| `atm_mass_unsettled` | `1` | 1 when the gas mass of this row is more than 0.5 % off the shell that its column needs | `outgas/mass_factor.py` | always | outgas, utils |
| `M_vol_atm` | `kg` | atmospheric mass of volatiles and noble gases; rock vapour excluded | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `fO2_shift_IW_derived` | `dex` | offset of the fO2 from the CALLIOPE IW buffer | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `fO2_shift_uncertainty` | `dex` | derived IW offset change inside the solver tolerance, 0 if not computed | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `fO2_vapourise_derived` | `log10 bar` | rock-vapour fO2 | `outgas/lavatmos.py` | outgas.vapourise = true | outgas |
| `fO2_vapourise_shift_IW_derived` | `dex` | rock-vapour IW offset | `outgas/lavatmos.py` | outgas.vapourise = true | outgas |
| `O_kg_seed` | `kg` | O of the volatiles at the start offset, fO2 start mode | `outgas/fo2_start.py` | always | outgas |
| `O_kg_seed_from_silicate` | `kg` | O that dissolved S and nitride N set free from the silicate at the start offset, fO2 start mode | `outgas/fo2_start.py` | always | outgas |
| `O_res` | `kg` | O mass-balance residual | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O_kg_from_silicate` | `kg` | O that the S and nitride N of the melt and the trapped melt set free from the silicate; above O_kg_total where the budget is below 0 | `accretion/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fo2_start.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas |
| `O_kg_from_silicate_trapped` | `kg` | part of O_kg_from_silicate that belongs to the trapped S and nitride N | `outgas/trap_bookkeeping.py` | always | outgas |
| `N_kg_nitride` | `kg` | N of the melt that is nitride | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, outgas |
| `N_kg_nitride_trapped` | `kg` | N of the trapped N2 that is nitride | `outgas/trap_bookkeeping.py` | always | accretion, outgas |
| `S_ppmw_melt` | `ppmw` | S of the melt at the last CALLIOPE solve | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `S_ppmw_limit` | `ppmw` | S at which that melt would form a separate sulfide | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `N_ppmw_melt` | `ppmw` | N of the melt at the last CALLIOPE solve | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `N_ppmw_limit` | `ppmw` | highest measured N of a melt at nitride saturation | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `gas_melt_exchange_ended` | `1` | 1 after the last ocean melt froze without a gas solution, until a layer step writes an ocean or an impact melts rock or changes the volatiles; the gas then exchanges no mass with the mantle | `accretion/wrapper.py`<br>`proteus.py` | always | main loop, outgas |
| `melt_overfull` | `1` | 1 if the S or the N of the melt is above its limit, else 0 | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `H2_miscible` | `1` | 1 if the CALLIOPE solve of this row dissolves H2 with 'basalt_gilmore26' and finds that H2 and melt mix in any proportion, so the gas-melt split is a convention; else 0, also without a solve. The rule leaves out rock vapour and reads the higher of T_magma and outgas.T_floor | `outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O_vapourised_kg` | `kg` | oxygen released by rock vapourisation (LavAtmos) | `outgas/lavatmos.py` | outgas.vapourise = true |   |
| `T_O_seed` | `K` | temperature of the O seed, fO2 start mode; 0 before it | `outgas/fo2_start.py` | always | outgas |
| `a_fe_max_mantle` | `1` | Fe-metal activity of the tested cell (base or largest) | `interior_chem/redox.py` | always | interior_energetics |
| `a_fe_max_cell_mantle` | `1` | index of the tested cell (-1: none tested) | `interior_chem/redox.py` | always |   |
| `fO2_shift_IW_mantle` | `dex` | tracked-melt-redox surface Delta-IW | `interior_chem/redox.py` | always | interior_chem, outgas |
| `fe_metal_kg_mantle` | `kg` | cumulative Fe metal formed in the mantle | `interior_chem/redox.py` | always |   |
| `ferric_frac_mantle` | `1` | global melt Fe3+/FeT from the tracker | `interior_chem/redox.py` | always | interior_chem |
| `n_fe_metal_mantle` | `mol` | cumulative Fe metal formed in the mantle | `interior_chem/redox.py` | always | interior_chem |
| `n_fe_metal_step_mantle` | `mol` | Fe metal formed on this step | `interior_chem/redox.py` | always |   |
| `tau_metal_mantle` | `yr` | convective delivery time to the metal cell (-1: not evaluated) | `interior_chem/redox.py` | always |   |
| `M_vol_initial` | `kg` | bulk volatile inventory baseline | `accretion/wrapper.py`<br>`escape/wrapper.py` | always | accretion, escape, outgas |
| `esc_kg_cumulative` | `kg` | cumulative mass lost to space by escape and impact stripping, floor-deleted mass excluded | `accretion/wrapper.py`<br>`escape/wrapper.py` | always | accretion, escape, outgas |
| `M_desiccated` | `kg` | element mass removed at desiccation without escape | `escape/wrapper.py`<br>`outgas/wrapper.py` | always | outgas |
| `H_kg_floor_deleted` | `kg` | cumulative H the escape floor removed beyond escape | `escape/wrapper.py` | always | escape |
| `O_kg_floor_deleted` | `kg` | cumulative O the escape floor removed beyond escape; 0 where CALLIOPE or atmodeller derive the O total from the fO2 (fO2_source 'user_constant' or 'from_mantle_redox'), with the dummy outgassing, with atmodeller under 'from_O_budget' while H, C, N or S is above the mass threshold in the mass the next solve sees, and with CALLIOPE while the melt holds sulfide and nitride whose O from the silicate is above the threshold | `escape/wrapper.py` | always | escape |
| `C_kg_floor_deleted` | `kg` | cumulative C the escape floor removed beyond escape | `escape/wrapper.py` | always | escape |
| `N_kg_floor_deleted` | `kg` | cumulative N the escape floor removed beyond escape | `escape/wrapper.py` | always | escape |
| `S_kg_floor_deleted` | `kg` | cumulative S the escape floor removed beyond escape | `escape/wrapper.py` | always | escape |
| `esc_kg_floor_deleted` | `kg` | cumulative mass the escape floor removed beyond escape, every element; O counts except where CALLIOPE or atmodeller derive the O total from the fO2 (fO2_source 'user_constant' or 'from_mantle_redox') | `escape/wrapper.py` | always | escape, outgas |
| `esc_clamp_frac` | `1` | requested per-step loss / escapable reservoir | `escape/wrapper.py` | always | escape |
| `esc_step_kg` | `kg` | mass escape took on this step, after the cap, floor-deleted mass excluded | `escape/wrapper.py`<br>`proteus.py` | always | escape, outgas |

### Solid-phase volatile trapping

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `trap_dM_RM` | `kg` | mantle mass crystallised this step, negative when it remelted | `outgas/trap_bookkeeping.py` | always | outgas |
| `trap_F_tl` | `1` | melt mass fraction the mantle that solidified this step keeps | `outgas/trap_bookkeeping.py` | always | outgas |
| `trap_kg_step` | `kg` | net volatile mass moved from the melt into the solid this step, negative when trapping returned more than it took | `outgas/trap_bookkeeping.py` | always |   |
| `trap_kg_cumulative` | `kg` | net volatile mass trapped since the run began | `outgas/trap_bookkeeping.py` | always | outgas |
| `trap_branch` | `1` | diagnostic regime code: 0 no front and no node drained (a freezing step still traps by crystal partitioning), 1 Darcy, 2 matrix, 3 no-drainage bound, 6 no interior profiles, 7 return by remelting | `outgas/trap_bookkeeping.py` | always | outgas |
| `trap_tau_D` | `yr` | percolation time at the top of the freezing front, the thickest mush layer in the layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_tau_s` | `yr` | matrix deformation time of the freezing front, the thickest mush layer in the layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_t_res` | `yr` | residence time in the mush of the melt that reached the porosity floor | `outgas/trap_bookkeeping.py` | always |   |
| `trap_n_front` | `1` | nodes of the freezing front, the thickest mush layer in the layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_L_front` | `m` | thickness of the freezing front, the thickest mush layer in the layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_v_front` | `m s-1` | front speed from the mass crystallised, at the base of the front or of the thickest mush layer | `outgas/trap_bookkeeping.py` | always |   |
| `trap_front_courant` | `1` | front advance over one step, in front thicknesses | `outgas/trap_bookkeeping.py` | always |   |
| `trap_w_matrix_over_vf` | `1` | matrix speed at the top of the front over the front speed, 0 in the layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_n_exited` | `1` | mush nodes that reached the porosity floor this step, layer scheme | `outgas/trap_bookkeeping.py` | always |   |
| `trap_frac_bound` | `1` | mass share of those nodes that reached it on the no-drainage bound, including nodes that drained before they were sealed | `outgas/trap_bookkeeping.py` | always |   |
| `trap_n_substeps` | `1` | drainage attempts this step, including rejected sub-steps | `outgas/trap_bookkeeping.py` | always |   |
| `trap_n_mush` | `1` | mush nodes of the whole mesh, layer scheme; 0 in the front scheme | `outgas/trap_bookkeeping.py`<br>`outgas/trapping.py` | always | outgas |
| `trap_kg_returned` | `kg` | volatile mass trapping returned to the melt this step, by remelting, drainage or mixing | `outgas/trap_bookkeeping.py` | always | outgas |
| `trap_Phi_ocean` | `1` | melt of the liquid nodes over the mantle mass, the melt the chemistry dissolves into in the layer scheme; 0 when no layer step set it | `outgas/trap_bookkeeping.py`<br>`outgas/trapping.py` | always | outgas |

### Giant-impact accretion ledger

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `M_accreted_rock` | `kg` | cumulative rock mass added by giant impacts | `accretion/wrapper.py` | always | accretion, interior_struct, main loop |
| `n_impacts_applied` | `1` | count of giant impacts applied | `accretion/wrapper.py` | always | accretion, atmos_clim, interior_energetics, interior_struct, main loop |
| `f_remelt` | `1` | largest melt mass fraction a giant impact re-melted on this row, 0 without one | `interior_energetics/wrapper.py`<br>`proteus.py` | always | interior_energetics, main loop |
| `M_volatile_change` | `kg` | cumulative element mass added to the Zalmoxis or dummy target: delivered (rock O and init-stage impacts excluded) minus stripped minus escaped (rock vapour and sub-threshold zeroing included) minus removed at desiccation | `accretion/wrapper.py`<br>`interior_struct/common.py` | giant impact; interior_struct.module = "zalmoxis" or "dummy" | accretion, interior_struct |
| `C_cd_activity` | `1` | activity of the condensate in the solved inventory; 1 = saturated, and below 1 beside a layer held by prevent_desaturation | `outgas/atmodeller.py` | outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `C_cd_kg` | `kg` | condensed mass | `outgas/atmodeller.py`<br>`outgas/fractionated_debit.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `S_cd_activity` | `1` | activity of the condensate in the solved inventory; 1 = saturated, and below 1 beside a layer held by prevent_desaturation | `outgas/atmodeller.py` | outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `S_cd_kg` | `kg` | condensed mass | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `H2O_cd_activity` | `1` | activity of the condensate in the solved inventory; 1 = saturated, and below 1 beside a layer held by prevent_desaturation | `outgas/atmodeller.py` | outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `H2O_cd_kg` | `kg` | condensed mass | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `H2O4S_cd_activity` | `1` | activity of the condensate in the solved inventory; 1 = saturated, and below 1 beside a layer held by prevent_desaturation | `outgas/atmodeller.py` | outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `H2O4S_cd_kg` | `kg` | condensed mass | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | atmos_clim, outgas, plot |
| `H2O_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `CO2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `O2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `H2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `CH4_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `CO_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `N2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `NH3_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `S2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `SO2_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `H2S_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `H_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `O_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `C_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `N_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `S_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `He_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `Ne_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `Ar_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `Kr_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |
| `Xe_kg_trapped` | `kg` | mass trapped in the solid mantle | `outgas/trap_bookkeeping.py` | always | outgas |

### Gases from outgassing

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `H2O_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2O_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2O_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2O_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `H2O_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `H2O_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | interior_struct, outgas |
| `H2O_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | interior_energetics, interior_struct, outgas |
| `H2O_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `H2O_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `H2O_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2O_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `CO2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CO2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `CO2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `CO2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `CO2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `CO2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CO2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `O2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `O2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `O2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `O2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `O2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `O2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `O2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `O2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `H2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `H2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | interior_struct, outgas, utils |
| `H2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy" | interior_struct, outgas |
| `H2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy" | interior_energetics, interior_struct, outgas |
| `H2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | interior_struct, outgas |
| `H2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `H2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `CH4_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CH4_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CH4_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CH4_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `CH4_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `CH4_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CH4_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CH4_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `CH4_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `CH4_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CH4_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `CO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `CO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `CO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `CO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `CO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `N2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `N2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `N2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `N2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `N2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `N2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `N2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `N2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `N2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `N2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `N2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `NH3_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NH3_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NH3_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NH3_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `NH3_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `NH3_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NH3_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NH3_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `NH3_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `NH3_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NH3_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `S2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `S2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `S2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `S2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `S2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `S2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `S2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `S2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `S2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `S2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `S2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `SO2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SO2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SO2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SO2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `SO2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `SO2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SO2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SO2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SO2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `SO2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SO2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `H2S_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2S_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2S_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2S_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `H2S_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, utils |
| `H2S_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2S_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `H2S_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `H2S_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_chem, atmos_clim, escape, outgas |
| `H2S_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `H2S_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `He_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `He_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `He_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `He_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `He_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `He_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `He_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `He_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `He_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `He_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `He_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Ne_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ne_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ne_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ne_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ne_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ne_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ne_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ne_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `Ne_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Ne_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ne_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Ar_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ar_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ar_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ar_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ar_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ar_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ar_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ar_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `Ar_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Ar_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ar_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Kr_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Kr_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Kr_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Kr_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Kr_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Kr_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Kr_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Kr_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `Kr_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Kr_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Kr_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Xe_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Xe_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Xe_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Xe_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/trapping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Xe_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Xe_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Xe_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Xe_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `Xe_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Xe_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Xe_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `SiO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `SiO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `SiO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `SiO2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiO2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `SiO2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiO2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiO2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiO2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `SiO2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiO2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Si_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Si_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Si_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Si_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Si_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Si_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Si_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Si_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Si_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Si_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Si_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Na_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Na_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Na_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Na_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Na_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Na_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Na_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Na_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Na_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `K_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `K_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `K_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `K_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `K_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `K_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `K_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `K_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `K_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `K_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `K_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Ti_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ti_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ti_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ti_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Ti_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ti_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ti_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ti_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ti_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Ti_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ti_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `TiO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `TiO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `TiO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `TiO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `TiO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `TiO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `TiO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `TiO2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `TiO2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `TiO2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `TiO2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `TiO2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `TiO2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `TiO2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `TiO2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Mg_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Mg_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Mg_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Mg_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Mg_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Mg_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Mg_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Mg_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Mg_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `MgO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `MgO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `MgO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `MgO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `MgO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `MgO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `MgO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `MgO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `MgO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `MgO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `MgO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Al_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Al_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Al_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Al_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Al_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Al_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Al_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Al_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Al_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Al_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Al_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `HAlO2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `HAlO2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `HAlO2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `HAlO2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `HAlO2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `HAlO2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `HAlO2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `HAlO2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `HAlO2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `HAlO2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `HAlO2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `SiH_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiH_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `SiH_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiH_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiH_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `SiH_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiH_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `SiH4_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiH4_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH4_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH4_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `SiH4_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiH4_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH4_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `SiH4_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `SiH4_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `SiH4_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `SiH4_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Fe_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Fe_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Fe_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Fe_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Fe_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Fe_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Fe_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Fe_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Fe_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Fe_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Fe_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `FeO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `FeO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `FeO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `FeO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `FeO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `FeO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `FeO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `FeO2H2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `FeO2H2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO2H2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO2H2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `FeO2H2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `FeO2H2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO2H2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `FeO2H2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `FeO2H2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `FeO2H2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `FeO2H2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `CaO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CaO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CaO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CaO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `CaO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `CaO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CaO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `CaO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `CaO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `CaO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `CaO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `NaOH_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NaOH_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaOH_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaOH_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `NaOH_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `NaOH_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaOH_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaOH_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `NaOH_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `NaOH_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NaOH_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Ca_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ca_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ca_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Ca_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Ca_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ca_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ca_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `Ca_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `Ca_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Ca_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Ca_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `KOH_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `KOH_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `KOH_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `KOH_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `KOH_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `KOH_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `KOH_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `KOH_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `KOH_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `KOH_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `KOH_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `V_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `V_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `V_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `V_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `V_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `V_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `V_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `V_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `V_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `V_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `V_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Mg2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Mg2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Mg2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `Mg2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Mg2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `Mg2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Mg2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Mg2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `VO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `VO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `VO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `VO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `VO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `VO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `VO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `VO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `VO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `VO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `VO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `AlO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `AlO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `AlO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `AlO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `AlO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `AlO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `AlO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `AlO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `AlO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `AlO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `AlO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `Na2_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Na2_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na2_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na2_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `Na2_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `Na2_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na2_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `Na2_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `Na2_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `Na2_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `Na2_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |
| `NaO_mol_atm` | `mol` | number outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NaO_mol_solid` | `mol` | number in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaO_mol_liquid` | `mol` | number in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaO_mol_total` | `mol` | number in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | plot |
| `NaO_kg_atm` | `kg` | mass outgassed to atmosphere | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `NaO_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaO_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas |
| `NaO_kg_total` | `kg` | mass in whole planet | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lavatmos.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas |
| `NaO_vmr` | `1` | outgassed volume mixing ratio | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | atmos_clim, escape, outgas |
| `NaO_bar` | `bar` | partial surface pressure | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/mass_factor.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | outgas, plot |
| `NaO_vmr_xuv` | `1` | volume mixing ratio at XUV level | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | escape (possible) |

### Quantities for each element

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `H_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `H_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `H_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/binodal.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; h2 binodal enabled; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `H_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `O_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `O_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `O_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `O_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fo2_start.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `C_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `C_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `C_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `C_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `N_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `N_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `N_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `N_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `S_kg_atm` | `kg` | mass outgassed to atmosphere | `accretion/wrapper.py`<br>`outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/fractionated_debit.py`<br>`outgas/lavatmos.py`<br>`outgas/lid_seal.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy"; outgas.vapourise = true | accretion, escape, interior_struct, outgas, plot, utils |
| `S_kg_solid` | `kg` | mass in solid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `S_kg_liquid` | `kg` | mass in liquid mantle | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/lid_seal.py`<br>`outgas/trap_bookkeeping.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope"; outgas.module = "dummy" | outgas, utils |
| `S_kg_total` | `kg` | mass in whole planet | `accretion/wrapper.py`<br>`escape/wrapper.py`<br>`outgas/calliope.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" | accretion, escape, interior_energetics, interior_struct, outgas, plot, utils |
| `H_kg_condensed` | `kg` | mass in condensed phases at the surface | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | outgas, utils |
| `O_kg_condensed` | `kg` | mass in condensed phases at the surface | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | outgas, utils |
| `C_kg_condensed` | `kg` | mass in condensed phases at the surface | `outgas/atmodeller.py`<br>`outgas/fractionated_debit.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | outgas, utils |
| `N_kg_condensed` | `kg` | mass in condensed phases at the surface | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | outgas, utils |
| `S_kg_condensed` | `kg` | mass in condensed phases at the surface | `outgas/atmodeller.py`<br>`outgas/wrapper.py` | always; outgas.module = "atmodeller" | outgas, utils |

### Outgassing call of the step

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `desiccated` | `1` | 1 if the planet was desiccated in the step, else 0; a resumed run starts from it | `proteus.py` | always | main loop |
| `outgas_called` | `1` | 1 if an outgassing solve ran in the step, else 0 | `outgas/atmodeller.py`<br>`outgas/wrapper.py`<br>`proteus.py` | always; outgas.module = "atmodeller" | outgas |
| `outgas_converged` | `1` | outgassing outcome: +1 solved, -1 fallback accepted, 0 no solve or no record | `outgas/atmodeller.py`<br>`outgas/calliope.py`<br>`outgas/wrapper.py`<br>`proteus.py`<br>`utils/solve_outcomes.py` | always; outgas.module = "atmodeller"; outgas.module = "calliope" | utils |

### Lid seal

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `seal_active` | `1` | whether the lid seal holds the melt inventory | `outgas/lid_seal.py` | always | outgas |
| `seal_path` | `1` | crust a closed seal reads: 0 open, 1 mesh crust, 2 sub-grid lid | `outgas/lid_seal.py` | always | outgas |
| `seal_t_close` | `yr` | time the seal last closed | `outgas/lid_seal.py` | always | main loop, outgas |
| `seal_Tmagma_close` | `K` | T_magma of the closing chemistry solve | `outgas/lid_seal.py` | always | outgas |
| `seal_phi_close` | `1` | global melt fraction of the closing step | `outgas/lid_seal.py` | always | outgas |
| `seal_xtal_kg` | `kg` | crystals formed since closure, under front trapping | `outgas/lid_seal.py` | always | outgas |
| `seal_tl_kg` | `kg` | melt trapped in those crystals | `outgas/lid_seal.py` | always | outgas |
| `seal_delta` | `m` | crust thickness the seal reads | `outgas/lid_seal.py` | always |   |
| `seal_phi_top` | `1` | melt fraction of the top mesh cell | `outgas/lid_seal.py` | always |   |
| `seal_crust_rate` | `kg yr-1` | melt mass reaching the crust over the step | `outgas/lid_seal.py` | always |   |
| `seal_volc_capped` | `1` | whether crust_rate dt was cut to the melt mass | `outgas/lid_seal.py` | always |   |
| `seal_open_kg` | `kg` | sealed mass returned to the melt on an opening step | `outgas/lid_seal.py` | always | outgas |
| `seal_leak_kg_cum` | `kg` | mass leaked to the atmosphere since the run began | `outgas/lid_seal.py` | always | outgas |
| `H2O_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2O_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CO2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CO2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `O2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `O2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CH4_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CH4_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CO_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `CO_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `N2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `N2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `NH3_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `NH3_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `S2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `S2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `SO2_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `SO2_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2S_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2S_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `He_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `He_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `Ne_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `Ne_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `Ar_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `Ar_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `Kr_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `Kr_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `Xe_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `Xe_mol_sealed` | `mol` | number held under the closed crust | `outgas/lid_seal.py` | always | outgas |
| `H2O_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `CO2_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `CO_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `CH4_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `N2_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `S2_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `He_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `Ne_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `Ar_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `Kr_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `Xe_kg_eq` | `kg` | dissolved equilibrium of the sealed reservoir | `outgas/lid_seal.py` | always |   |
| `H_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `H_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `H_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `O_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `O_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `O_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `C_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `C_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `C_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `N_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `N_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `N_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `S_kg_sealed` | `kg` | mass held under the closed crust | `outgas/lid_seal.py` | always | outgas, utils |
| `S_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `S_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `He_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `He_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `Ne_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `Ne_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `Ar_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `Ar_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `Kr_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `Kr_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |
| `Xe_kg_leak_tau` | `kg` | sealed mass leaked by relaxation over the step | `outgas/lid_seal.py` | always |   |
| `Xe_kg_leak_volc` | `kg` | sealed mass leaked by volcanism over the step | `outgas/lid_seal.py` | always |   |

### Element mass ratios in atmosphere

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `O/H_atm` | `1` | mass ratio of O to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `C/H_atm` | `1` | mass ratio of C to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `N/H_atm` | `1` | mass ratio of N to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `S/H_atm` | `1` | mass ratio of S to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Si/H_atm` | `1` | mass ratio of Si to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/H_atm` | `1` | mass ratio of Mg to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/H_atm` | `1` | mass ratio of Fe to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/H_atm` | `1` | mass ratio of Na to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/H_atm` | `1` | mass ratio of Al to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/H_atm` | `1` | mass ratio of Ti to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/H_atm` | `1` | mass ratio of Ca to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/H_atm` | `1` | mass ratio of K to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/H_atm` | `1` | mass ratio of V to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/H_atm` | `1` | mass ratio of He to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/H_atm` | `1` | mass ratio of Ne to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/H_atm` | `1` | mass ratio of Ar to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/H_atm` | `1` | mass ratio of Kr to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/H_atm` | `1` | mass ratio of Xe to H in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `C/O_atm` | `1` | mass ratio of C to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `N/O_atm` | `1` | mass ratio of N to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `S/O_atm` | `1` | mass ratio of S to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Si/O_atm` | `1` | mass ratio of Si to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/O_atm` | `1` | mass ratio of Mg to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/O_atm` | `1` | mass ratio of Fe to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/O_atm` | `1` | mass ratio of Na to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/O_atm` | `1` | mass ratio of Al to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/O_atm` | `1` | mass ratio of Ti to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/O_atm` | `1` | mass ratio of Ca to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/O_atm` | `1` | mass ratio of K to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/O_atm` | `1` | mass ratio of V to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/O_atm` | `1` | mass ratio of He to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/O_atm` | `1` | mass ratio of Ne to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/O_atm` | `1` | mass ratio of Ar to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/O_atm` | `1` | mass ratio of Kr to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/O_atm` | `1` | mass ratio of Xe to O in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `N/C_atm` | `1` | mass ratio of N to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `S/C_atm` | `1` | mass ratio of S to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Si/C_atm` | `1` | mass ratio of Si to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/C_atm` | `1` | mass ratio of Mg to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/C_atm` | `1` | mass ratio of Fe to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/C_atm` | `1` | mass ratio of Na to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/C_atm` | `1` | mass ratio of Al to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/C_atm` | `1` | mass ratio of Ti to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/C_atm` | `1` | mass ratio of Ca to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/C_atm` | `1` | mass ratio of K to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/C_atm` | `1` | mass ratio of V to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/C_atm` | `1` | mass ratio of He to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/C_atm` | `1` | mass ratio of Ne to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/C_atm` | `1` | mass ratio of Ar to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/C_atm` | `1` | mass ratio of Kr to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/C_atm` | `1` | mass ratio of Xe to C in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `S/N_atm` | `1` | mass ratio of S to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Si/N_atm` | `1` | mass ratio of Si to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/N_atm` | `1` | mass ratio of Mg to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/N_atm` | `1` | mass ratio of Fe to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/N_atm` | `1` | mass ratio of Na to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/N_atm` | `1` | mass ratio of Al to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/N_atm` | `1` | mass ratio of Ti to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/N_atm` | `1` | mass ratio of Ca to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/N_atm` | `1` | mass ratio of K to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/N_atm` | `1` | mass ratio of V to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/N_atm` | `1` | mass ratio of He to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/N_atm` | `1` | mass ratio of Ne to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/N_atm` | `1` | mass ratio of Ar to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/N_atm` | `1` | mass ratio of Kr to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/N_atm` | `1` | mass ratio of Xe to N in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Si/S_atm` | `1` | mass ratio of Si to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/S_atm` | `1` | mass ratio of Mg to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/S_atm` | `1` | mass ratio of Fe to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/S_atm` | `1` | mass ratio of Na to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/S_atm` | `1` | mass ratio of Al to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/S_atm` | `1` | mass ratio of Ti to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/S_atm` | `1` | mass ratio of Ca to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/S_atm` | `1` | mass ratio of K to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/S_atm` | `1` | mass ratio of V to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/S_atm` | `1` | mass ratio of He to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/S_atm` | `1` | mass ratio of Ne to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/S_atm` | `1` | mass ratio of Ar to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/S_atm` | `1` | mass ratio of Kr to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/S_atm` | `1` | mass ratio of Xe to S in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Mg/Si_atm` | `1` | mass ratio of Mg to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/Si_atm` | `1` | mass ratio of Fe to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/Si_atm` | `1` | mass ratio of Na to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/Si_atm` | `1` | mass ratio of Al to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/Si_atm` | `1` | mass ratio of Ti to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Si_atm` | `1` | mass ratio of Ca to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Si_atm` | `1` | mass ratio of K to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Si_atm` | `1` | mass ratio of V to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Si_atm` | `1` | mass ratio of He to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Si_atm` | `1` | mass ratio of Ne to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Si_atm` | `1` | mass ratio of Ar to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Si_atm` | `1` | mass ratio of Kr to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Si_atm` | `1` | mass ratio of Xe to Si in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Fe/Mg_atm` | `1` | mass ratio of Fe to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/Mg_atm` | `1` | mass ratio of Na to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/Mg_atm` | `1` | mass ratio of Al to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/Mg_atm` | `1` | mass ratio of Ti to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Mg_atm` | `1` | mass ratio of Ca to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Mg_atm` | `1` | mass ratio of K to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Mg_atm` | `1` | mass ratio of V to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Mg_atm` | `1` | mass ratio of He to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Mg_atm` | `1` | mass ratio of Ne to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Mg_atm` | `1` | mass ratio of Ar to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Mg_atm` | `1` | mass ratio of Kr to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Mg_atm` | `1` | mass ratio of Xe to Mg in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Na/Fe_atm` | `1` | mass ratio of Na to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/Fe_atm` | `1` | mass ratio of Al to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/Fe_atm` | `1` | mass ratio of Ti to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Fe_atm` | `1` | mass ratio of Ca to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Fe_atm` | `1` | mass ratio of K to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Fe_atm` | `1` | mass ratio of V to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Fe_atm` | `1` | mass ratio of He to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Fe_atm` | `1` | mass ratio of Ne to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Fe_atm` | `1` | mass ratio of Ar to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Fe_atm` | `1` | mass ratio of Kr to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Fe_atm` | `1` | mass ratio of Xe to Fe in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Al/Na_atm` | `1` | mass ratio of Al to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/Na_atm` | `1` | mass ratio of Ti to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Na_atm` | `1` | mass ratio of Ca to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Na_atm` | `1` | mass ratio of K to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Na_atm` | `1` | mass ratio of V to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Na_atm` | `1` | mass ratio of He to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Na_atm` | `1` | mass ratio of Ne to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Na_atm` | `1` | mass ratio of Ar to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Na_atm` | `1` | mass ratio of Kr to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Na_atm` | `1` | mass ratio of Xe to Na in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ti/Al_atm` | `1` | mass ratio of Ti to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Al_atm` | `1` | mass ratio of Ca to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Al_atm` | `1` | mass ratio of K to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Al_atm` | `1` | mass ratio of V to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Al_atm` | `1` | mass ratio of He to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Al_atm` | `1` | mass ratio of Ne to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Al_atm` | `1` | mass ratio of Ar to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Al_atm` | `1` | mass ratio of Kr to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Al_atm` | `1` | mass ratio of Xe to Al in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ca/Ti_atm` | `1` | mass ratio of Ca to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Ti_atm` | `1` | mass ratio of K to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Ti_atm` | `1` | mass ratio of V to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Ti_atm` | `1` | mass ratio of He to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Ti_atm` | `1` | mass ratio of Ne to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Ti_atm` | `1` | mass ratio of Ar to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Ti_atm` | `1` | mass ratio of Kr to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Ti_atm` | `1` | mass ratio of Xe to Ti in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `K/Ca_atm` | `1` | mass ratio of K to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/Ca_atm` | `1` | mass ratio of V to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/Ca_atm` | `1` | mass ratio of He to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/Ca_atm` | `1` | mass ratio of Ne to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Ca_atm` | `1` | mass ratio of Ar to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Ca_atm` | `1` | mass ratio of Kr to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Ca_atm` | `1` | mass ratio of Xe to Ca in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `V/K_atm` | `1` | mass ratio of V to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/K_atm` | `1` | mass ratio of He to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/K_atm` | `1` | mass ratio of Ne to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/K_atm` | `1` | mass ratio of Ar to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/K_atm` | `1` | mass ratio of Kr to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/K_atm` | `1` | mass ratio of Xe to K in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `He/V_atm` | `1` | mass ratio of He to V in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/V_atm` | `1` | mass ratio of Ne to V in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/V_atm` | `1` | mass ratio of Ar to V in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/V_atm` | `1` | mass ratio of Kr to V in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/V_atm` | `1` | mass ratio of Xe to V in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ne/He_atm` | `1` | mass ratio of Ne to He in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/He_atm` | `1` | mass ratio of Ar to He in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/He_atm` | `1` | mass ratio of Kr to He in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/He_atm` | `1` | mass ratio of Xe to He in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Ar/Ne_atm` | `1` | mass ratio of Ar to Ne in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Ne_atm` | `1` | mass ratio of Kr to Ne in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Ne_atm` | `1` | mass ratio of Xe to Ne in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Kr/Ar_atm` | `1` | mass ratio of Kr to Ar in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Ar_atm` | `1` | mass ratio of Xe to Ar in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |
| `Xe/Kr_atm` | `1` | mass ratio of Xe to Kr in the atmosphere | `outgas/calliope.py`<br>`outgas/common.py`<br>`outgas/dummy.py`<br>`outgas/wrapper.py` | always; outgas.module = "calliope"; outgas.module = "dummy" |   |

### Atmospheric escape

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `p_xuv` | `bar` | pressure of XUV absorption | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`escape/boreas.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus"; escape.module = "boreas"; escape.module = "zephyrus"; escape.module = "dummy" | atmos_clim |
| `R_xuv` | `m` | radius of XUV absorption | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`atmos_clim/wrapper.py`<br>`escape/boreas.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus"; escape.module = "boreas"; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, atmos_clim, escape, orbit, plot |
| `T_xuv` | `K` | temperature at R_xuv | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim |
| `g_xuv` | `m s-2` | gravity at R_xuv | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py`<br>`atmos_clim/wrapper.py` | always; atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" | atmos_clim |
| `cs_xuv` | `m s-1` | sound speed, at R_xuv | `escape/boreas.py`<br>`escape/wrapper.py` | escape.module = "boreas"; escape.module = "dummy" |   |
| `esc_rate_total` | `kg s-1` | bulk escape rate | `escape/boreas.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape.module = "zephyrus"; escape.module = "dummy" | escape, outgas, plot |
| `esc_rate_H` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, escape, plot |
| `esc_rate_O` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, escape, plot |
| `esc_rate_C` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, escape, plot |
| `esc_rate_N` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, escape, plot |
| `esc_rate_S` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | atmos_chem, escape, plot |
| `esc_rate_Si` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Mg` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Fe` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Na` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Al` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Ti` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Ca` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_K` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_V` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_He` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Ne` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Ar` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Kr` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_rate_Xe` | `kg s-1` | escape rate of each element | `escape/boreas.py`<br>`escape/common.py`<br>`escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "boreas"; escape enabled; escape.module = "zephyrus"; escape.module = "dummy" | escape, plot |
| `esc_regime` | `1` | dispatcher regime code, see escape.dispatcher.REGIME_CODES, 0 if not set | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_rate_branch` | `1` | code of the branch that set the rate, 0 if not set | `escape/dispatcher.py` | escape.module = "zephyrus" | escape |
| `esc_kn_sonic` | `1` | Knudsen number at the sonic point, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" | escape |
| `esc_lambda` | `1` | restricted Jeans parameter at the launch level, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_T_exo` | `K` | exobase temperature of the hydrostatic branch, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_T_esc_neutral` | `K` | neutral escape temperature at the exobase, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_T_esc_plasma` | `K` | plasma escape temperature at the exobase, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_f_ion_exo` | `1` | ionization fraction at the exobase, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_efficiency` | `1` | escape efficiency of the energy-limited wind, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_T_wind` | `K` | wind temperature of the hydrodynamic branch, -1 if not evaluated | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_base_clamp_dex` | `1` | decades between the wind base and the level used | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_profile_source` | `1` | column read: 1 latest solve, 2 earlier solve, 3 isothermal, 0 not set | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_flags` | `1` | dispatcher flags as bits, see escape.dispatcher.FLAG_BITS, 0 if none or not set | `escape/dispatcher.py` | escape.module = "zephyrus" |   |
| `esc_energy_ratio` | `1` | power that a boil-off or Roche-lobe loss needs over the power of star and interior: above 1 the loss is too fast; 0 for other branches and without loss | `escape/dispatcher.py`<br>`escape/wrapper.py` | always; escape.module = "zephyrus" | escape, main loop |
| `esc_graphite_kg` | `kg` | carbon escape left as graphite over a frozen mantle | `outgas/fractionated_debit.py` | always | outgas |

### Climate quantities

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `P_surf_clim` | `bar` | total surface pressure, after rainout | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" |   |
| `ocean_areacov` | `1` | ocean surface-area fraction | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" |   |
| `ocean_maxdepth` | `m` | maximum depth of oceans | `atmos_clim/agni.py`<br>`atmos_clim/dummy.py`<br>`atmos_clim/janus.py` | atmos_clim.module = "agni"; atmos_clim.module = "dummy"; atmos_clim.module = "janus" |   |
| `H2O_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `CO2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `O2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `H2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `CH4_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `CO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `N2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `NH3_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `S2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `SO2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `H2S_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `He_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Ne_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Ar_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Kr_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Xe_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `SiO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `SiO2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Si_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Na_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `K_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Ti_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `TiO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `TiO2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Mg_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `MgO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Al_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `HAlO2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `SiH_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `SiH4_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Fe_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `FeO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `FeO2H2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `CaO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `NaOH_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Ca_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `KOH_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `V_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Mg2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `VO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `AlO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `Na2_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |
| `NaO_ocean` | `kg m-2` | ocean surface density | `atmos_clim/agni.py` | atmos_clim.module = "agni" |   |

### Diagnostic variables

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `wtg_surf` | `1` | Weak temperature gradient parameter at the surface | `atmos_clim/wrapper.py` | always |   |
| `roche_limit` | `m` | Roche limit, orbital distance | `orbit/wrapper.py` | always | orbit, utils |
| `breakup_period` | `s` | Critical day length | `orbit/wrapper.py` | always | orbit, utils |
| `hill_radius` | `m` | Hill radius, radial distance | `orbit/wrapper.py` | always | atmos_clim, orbit |
| `roche_limit_sat` | `m` | Roche limit, orbital distance for the satellite | `orbit/wrapper.py` | always | orbit, utils |
| `breakup_period_sat` | `s` | Critical day length for satellite | `orbit/wrapper.py` | always | orbit, utils |

### Simulation's computational variables

| Column | Unit | Description | Producer | Written when | Read by |
|---|---|---|---|---|---|
| `runtime` | `s` | Simulation wall-clock runtime | `proteus.py` | always | utils |

### Reads with computed keys

A computed key is a helpfile column name constructed dynamically at runtime through variable lookups or formatted strings. Because static analysis cannot determine the accessed column names in advance, these read sites are not attributed to specific columns in the table above.

- `src/proteus/atmos_chem/common.py::resolve_chemistry_targets`: `dynamic key key`
- `src/proteus/atmos_clim/agni.py::_validate_surface_state`: `dynamic key name` (touches T_surf, T_magma, P_surf)
- `src/proteus/escape/common.py::calc_unfract_fluxes`: `dynamic key e + key` (touches <element>_kg_total, <element>_kg_atm)
- `src/proteus/escape/wrapper.py::reservoir_mass`: `dynamic key f'{element}{key}'`
- `src/proteus/interior_struct/common.py::warn_dry_gravity`: `dynamic key f'{e}_kg_{r}'` (touches <element>_kg_liquid, <element>_kg_sealed)
- `src/proteus/interior_struct/dummy.py::rewrite_structure_profile`: `dynamic key key` (touches M_int_struct, M_int, M_core, R_core, R_int, core_density)
- `src/proteus/observe/petitRADTRANS.py::_get_mix`: `dynamic key key` (touches <gas>_vmr)
- `src/proteus/orbit/resume.py::_coordinate_error`: `dynamic key key`
- `src/proteus/orbit/resume.py::save_orbit`: `dynamic key key`
- `src/proteus/orbit/resume.py::_read`: `dynamic key k`
- `src/proteus/orbit/resume.py::_read`: `dynamic key spec.eccentricity`
- `src/proteus/orbit/resume.py::restore_orbit`: `dynamic key spec.eccentricity`
- `src/proteus/outgas/atmodeller.py::calc_surface_pressures_atmodeller`: `dynamic key k` (touches <element>_kg_total)
- `src/proteus/outgas/atmodeller.py::calc_surface_pressures_atmodeller`: `dynamic key f'{el}_kg_{r}'` (touches <element>_kg_total)
- `src/proteus/outgas/common.py::solve_threshold`: `template <s>_bar`
- `src/proteus/outgas/layer_trapping.py::_check_record`: `dynamic key reservoir_key(sp, 'trapped')`
- `src/proteus/outgas/layer_trapping.py::run_layer_trapping`: `dynamic key reservoir_key(sp, 'liquid')`
- `src/proteus/outgas/trapping.py::released_mass`: `dynamic key key`
- `src/proteus/plot/cpl_global.py::plot_global`: `dynamic key k` (touches F_int, F_atm, F_olr, F_tidal, F_radio)
- `src/proteus/plot/cpl_orbit.py::_plot_orbit_snapshot`: `dynamic key sma_col` (touches semimajorax, semimajorax_sat, eccentricity, eccentricity_sat)
- `src/proteus/plot/cpl_orbit.py::_plot_orbit_snapshot`: `dynamic key ecc_col` (touches semimajorax, semimajorax_sat, eccentricity, eccentricity_sat)
- `src/proteus/utils/coupler.py::assert_mass_conservation`: `dynamic key f'{e}_kg_{r}'`
- `src/proteus/utils/solve_outcomes.py::failed_times`: `dynamic key column`
<!-- END GENERATED: helpfile-matrix -->

### Accretion mode columns (when `temperature_mode = 'accretion'`)

| Column | Units | Description |
|--------|-------|-------------|
| `T_surf_accr` | K | Surface temperature from accretion energy balance |
| `DeltaT_accretion` | K | Accretion-energy temperature contribution |

### Heat sources in Aragog and SPIDER

Aragog and SPIDER report the instantaneous radiogenic power `Q_radio_W` and tidal power `Q_tidal_W` in W.
Both modules divide each power by the area at the top of the solver mesh to obtain `F_radio` and `F_tidal` in W m$^{-2}$.
The heated mass of a full shell is its density times its volume.
In the standard Aragog solver this is the density of its structure mesh. It does not change with the entropy, so each shell keeps its mass until the mesh changes.
With an active [lid](../Explanations/lid_coupling.md), Aragog counts the fluid part of the top cell plus the lid mass in both powers.
The radius of that mesh can differ from `R_int` if a structure update follows the step, including during initialisation.

The experimental direct JAX runner (`AragogJAXRunner`) reports both powers with shell masses from the density at the current entropy.
It holds the radiogenic heating rate constant at its value at the start of each step.
It evaluates the rate again at the end of the step for `Q_radio_W` and `F_radio`.
Its solver takes the shell masses from the density of the structure mesh, so the reported power differs from the power that heats the mantle.
The total heating rate `Htotal_s` in W kg$^{-1}$ in the interior snapshot also uses this final radiogenic rate.

#### Heat fluxes on resume

The last saved row of an older Aragog run can use the structure model's mantle mass for `F_radio` and full cells for `F_tidal` even with a lid.
A row of an Aragog release that took the shell masses from the density at the current entropy can also have fluxes that differ from those of the resumed run, because the shell masses differ.
An older SPIDER row can use the shell masses in its JSON field `mass_s` for both fluxes.
The first new row uses the heated masses described above.
With `interior_energetics.heat_tidal = false`, a saved Aragog row can still contain a nonzero `F_tidal`.
The first new Aragog row reports zero `F_tidal` in that case.

With adaptive steps and `params.stop.radeqm.enabled = true`, the last 2 rows give an estimate of the time to equilibrium.
Only the first new row can pair with a saved row and mix the 2 mass definitions.
From the second new row, each pair uses the same mass definition for the radiogenic and tidal fluxes.
If this estimate shortens the next step, later steps can also be shorter because the controller scales the previous step.
The [equilibrium test](../Explanations/coupling_loop.md#energy-conservation-diagnostics) uses only the current row.

For a planet of 1 Earth mass, an Aragog run with Zalmoxis resumed at 32 yr.
The run used no tides and a fixed atmospheric heat loss of 0.205 W m$^{-2}$.
At 62 yr the first new row and the saved row gave an estimated 73.87 yr to equilibrium.
Recalculating the saved flux from the power and mesh area gave 1.318 million yr.
The proposed step of 48 yr (30 yr times the growth factor of 1.6) was shorter than either estimate.
The two estimates gave the same next step.
The minimum step was 100 yr (`params.dt.minimum`) plus $10^{-5}$ (`params.dt.minimum_rel`) times the model time, or 100.00062 yr.

### Energy conservation diagnostics (Aragog only)

| Column | Units | Description |
|--------|-------|-------------|
| `E_state_J` | J | Mantle enthalpy: the sum of cell mass times specific enthalpy. With a live lid, the top cell counts in full at the entropy of the melt, without the colder crust |
| `E_state_cons_J` | J | Equal to `E_state_J` |
| `E_state_heat_cons_J` | J | Cumulative heat from entropy changes and impacts |
| `dE_predicted_cons_J` | J | Cumulative predicted energy change from flux integrals |
| `E_residual_cons_J` | J | Cumulative energy residual |
| `E_residual_cons_frac` | 1 | Fractional energy residual |
| `solver_residual_J` | J | Entropy-equation flux-divergence self-consistency check (machine-zero by construction; non-zero flags an assembly bug, not integrator quality) |

## Synthetic observation CSV columns

Files in `observe/` are tab-separated. The spectra (`*_synthesis.csv`) contain:

- `Wavelength/um`
- `None/ppm` (baseline spectrum with all included gases)

When `observe.remove_one_gas = true`, additional columns are
included:

- `<SPECIES>_removed/ppm` for each leave-one-out run

The telescope noise files (`observe.noise = "pandexo"`) contain `Wavelength/um`,
`Depth/ppm`, `Error/ppm` and `Noisy/ppm`.

## Synthetic observation output files

When `observe.module = "petitRADTRANS"`, PROTEUS writes CSV files to
`observe/` for each composition source that `observe.source` selects (`all` selects
`outgas`, `profile` and `offchem`). A source needs a composition and the atmosphere
snapshot of the same time, or it gets no file.
Files are named `transit_<source>_synthesis.csv` and
`eclipse_<source>_synthesis.csv`.

The set of files is controlled by `observe.spectrum_type`:

- `both`: writes both transit and eclipse files
- `transit`: writes transit files only
- `eclipse`: writes eclipse files only

These files are tab-separated with a one-line header. The first column is
always the wavelength grid; subsequent columns are depth values in ppm:

| Column | Description |
|--------|-------------|
| `Wavelength/um` | Wavelength \[μm\] on a log-spaced grid |
| `None/ppm` | Baseline depth \[ppm\] with all included gases |
| `<SPECIES>_removed/ppm` | Depth \[ppm\] without the opacity of `<SPECIES>` (one column per gas in the mixture, with at least 2 gases) |

The number of `*_removed` columns varies with the gases that reach the
`observe.clip_vmr` threshold at the time of the calculation. A gas without a line table in
`$FWL_DATA/prt/input_data` has a column too.

The `plot_spectra` diagnostic has 3 panels. The upper one shows the transit depth and
the middle one the eclipse depth, both for the baseline (`None/ppm`). The lower one
shows, for each gas, the baseline depth minus the depth without that gas. It uses the
transit spectrum, or the eclipse spectrum if there is no transit spectrum.

<figure markdown="span">
  ![Example synthetic spectrum: transit depth, eclipse depth and the contribution of each gas](../assets/example_spectrum.avif#only-light)
  ![Example synthetic spectrum: transit depth, eclipse depth and the contribution of each gas](../assets/example_spectrum_dark.avif#only-dark)
  <figcaption><b>Example <code>plot_spectra</code> output.</b>
  Upper panel: transit depth \[ppm\]. Middle panel: eclipse depth \[ppm\]. Lower panel:
  baseline depth minus the depth without each gas \[ppm\].</figcaption>
</figure>

## Diagnostic plots

PROTEUS generates diagnostic plots at intervals controlled by
`params.out.plot_mod`. Available plot types:

| Plot file | Content |
|-----------|---------|
| `plot_global` | Multi-panel overview: temperatures, fluxes, melt fraction, pressures |
| `plot_escape` | Escape rates by element, surface pressure, XUV flux |
| `plot_saturated` | Condensate activity, condensed column density and estimated layer thickness, magma temperature and melt fraction (atmodeller with condensates) |
| `plot_interior` | Mantle temperature, viscosity, heat flux, melt fraction profiles |
| `plot_interior_cmesh` | Composite mesh visualisation of interior structure |
| `plot_structure` | Temperature against radius through the core, mantle and atmosphere at selected snapshots; a dashed segment at the surface marks the conductive skin (SPIDER or Aragog interior) |
| `plot_atmosphere` | Atmospheric T(p) profiles at selected snapshots |
| `plot_atmosphere_cbar` | Atmospheric profiles with continuous time colorbar |
| `plot_emission` | Emission spectra at selected snapshots |
| `plot_fluxes_global` | Time evolution of all energy flux components |
| `plot_fluxes_atmosphere` | Net, upwelling, downwelling radiative fluxes |
| `plot_bolometry` | TOA bolometric flux evolution |
| `plot_sflux` | Stellar flux spectrum evolution (colorbar) |
| `plot_sflux_cross` | Stellar flux in wavelength bins over time |
| `plot_orbit` | Semi-major axis and eccentricity evolution |
| `plot_population` | Mass-radius diagram with exoplanet population overlay |
| `plot_visual` | Rendered disk image of planet and star |
| `plot_spectra` | Transit and eclipse depth spectra (baseline + per-species removed overlays) |
| `plot_chem_atmosphere` | Atmospheric chemical species mixing ratios |
