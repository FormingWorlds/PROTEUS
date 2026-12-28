# Orbit and tides

This tutorial demonstrates how to use PROTEUS to model the orbital and 
tidal evolution of a planet with a satellite. It covers the setup of the 
planet-satellite system, the configuration of tidal parameters, and the 
execution of simulations to study the effects of tides on planetary orbits.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the
  [installation guide](../How-to/installation.md)), which builds AGNI and
  SOCRATES and sets up Obliqua
- SPIDER (with PETSc), which the installer does not build
  (commands below)
- `FWL_DATA` and `RAD_DIR` environment variables set
- Spectral files downloaded (`proteus get spectral -n Proudspire -b 64`)
- Solar spectrum downloaded (`proteus get stellar`)
- Interior data downloaded, including the EOS tables that SPIDER reads
  (`proteus get interiordata --config-path input/tutorials/tutorial_earth_moon.toml`)

Reference data is also fetched automatically when `proteus start` runs
without the `--offline` flag, so the download commands above are only
required for offline use.

The config uses SPIDER for the interior structure and energetics and Obliqua
for the tides. Build SPIDER after the standard install, from the PROTEUS folder
with the `proteus` environment active:

```bash
bash tools/get_petsc.sh
bash tools/get_spider.sh
```

SPIDER can only model a planet whose mantle base stays below the pressure at
which the melting curve leaves the melt table; see [How deep the melting curves reach in SPIDER](../Explanations/model.md#how-deep-the-melting-curves-reach-in-spider)
before you raise the planet mass.

The installer sets up Obliqua. When `proteus doctor` reports Obliqua as not
installed, run `bash tools/get_obliqua.sh` from the PROTEUS folder.

The [optional modules](../How-to/optionalmodules_installation.md) page
describes each step.

## Physical setup

This example uses `ps1d` and sets `interior_energetics.heat_tidal = true`.
Keep this setting if you change to [`ps0d`](../Explanations/orbit.md).
With the default `false`, every interior module reports zero `F_tidal`.
The satellite distance then stays constant in `ps0d`.
The planet can still spin faster or slower as its mass distribution changes.

The physical setup for the orbit and tides tutorial involves defining the 
properties of the planet and its satellite. For the satellite a data file called 
`tutorial_earth_moon.json` is included in the `input/tutorials/` directory relative 
to the PROTEUS root directory. The data file must be a JSON file with the following 
structure. The `//` comments explain the fields here and are not part of the
file: JSON has no comment syntax, and the file in the repository holds only
the values.

```json
{
    "omega": 1.0e-06,       // Orbital frequency in rad/s
    "axial": 1.0e-06,       // Axial rotation frequency in rad/s
    "ecc": 0.1,             // Orbital eccentricity
    "sma": 1.82e7,          // Semi-major axis in meters
    "S_mass": 6e24,         // Mass of the central body in kg
    "density": [            // Radial density profile in kg/m^3
        7822.0,             // Iron core density
        3500.0,             // Solid mantle density
        3500.0              // Molten crust density
    ],
    "radius": [             // Radial radius profile in meters
        480000.0,           // Radius of the iron core in meters
        995613.0,           // Radius of the solid mantle in meters
        1650000.0           // Radius of the molten crust in meters (i.e. the surface)
    ],
    "visc": [               // Viscosity profile in Pa.s
        1e22,               // Viscosity of the solid mantle in Pa.s
        1e2                 // Viscosity of the molten crust in Pa.s
    ],
    "shear": [              // Shear modulus profile in Pa
        65857968278.256905, // Shear modulus of the solid mantle in Pa
        10.0                // Shear modulus of the molten crust in Pa
    ],
    "bulk": [               // Bulk modulus profile in Pa
        147739735943.7933,  // Bulk modulus of the solid mantle in Pa
        1000000000.0        // Bulk modulus of the molten crust in Pa
    ],
    "phi": [                // Porosity profile (dimensionless)
        0.0,                // Porosity of the solid mantle (dimensionless)
        1.0                 // Porosity of the molten crust (dimensionless
    ]
}
```

The specific values provided here reflect a partially molten Moon, with a fluid iron core, 
a solid mantle, and a partially molten crust. Although we do not require the orbital 
parameters for this test case, we still need to provide them in the data file. The 
values provided here are arbitrary and do not affect the tidal response calculations.

## Running the simulation

```bash
conda activate proteus
mkdir -p output/tutorial_earth_moon
nohup proteus start -c input/tutorials/tutorial_earth_moon.toml \
    > /tmp/proteus_earth_moon_launch.log 2>&1 & disown
```

Add `--offline` to skip the reference-data check on later runs; the first
run must be able to download any missing data (or download it beforehand,
see the prerequisites above).

Monitor progress with `tail -f output/tutorial_earth_moon/proteus_00.log`
(the log appears once PROTEUS has initialized).

!!! info "Runtime"
    This run can take several hours. The reference run needed 3.7 hours on a
    desktop computer that other jobs kept busy. A fine excuse to go read up on
    the physics while SPIDER, AGNI, and Obliqua sort out the Earth-Moon system
    on your behalf: the [orbital dynamics](../Explanations/orbit.md)
    page covers PROTEUS's own orbital models, or head over to the
    [Obliqua documentation](https://proteus-framework.org/Obliqua) for the
    multi-phase tidal-response theory driving this tutorial, whose
    [usage guide](https://proteus-framework.org/Obliqua/dev/how-to-guides/usage/)
    includes a tidal response evolution animation for an Earth-like planet. Not in
    the mood to wait at all? The [Results](#results) section below already
    has the pregenerated plots from a reference run. 

## Configuration

The config at `input/tutorials/tutorial_earth_moon.toml` sets:

- **Star**: Sun on Spada [^cite-spada2013] tracks starting at 50 Myr. The solar
  spectrum is used for radiative transfer. Stellar luminosity, radius, and
  XUV flux evolve with age.
- **Interior**: SPIDER solves the mantle energy equation on an 80-node radial
  grid. SPIDER also computes the hydrostatic structure using the
  `MgSiO3_Wolf_Bower_2018_1TPa` EOS tables.
- **Outgassing**: CALLIOPE partitions the hydrogen, carbon, nitrogen and
  sulfur volatiles (among them H$_2$O, CO$_2$, CO, H$_2$, CH$_4$ and N$_2$)
  between atmosphere and melt. A [reference solve](../Explanations/fo2_start.md)
  at IW+2 and 2173 K sets the oxygen inventory for a fully molten mantle.
  The oxygen fugacity then follows the available oxygen.
- **Atmosphere**: AGNI computes the radiative fluxes on a prescribed
  temperature profile (`atmos_clim.agni.solve_energy = false`): a dry adiabat
  from the surface, which is held at the magma temperature
  (`atmos_clim.surf_state = "fixed"`), with condensation above it. It uses
  Proudspire 64-band correlated-k opacities and real-gas corrections.
- **Escape**: the ZEPHYRUS dispatcher selects the escape regime at each step
  from the atmosphere column and returns a mass loss rate for each element,
  at 20% heating efficiency where the rate is energy-limited.

## Results

After the run completes, generate plots:

```bash
proteus plot -c input/tutorials/tutorial_earth_moon.toml all
```

The run also writes these plots by itself when it ends. Its Love number
figure, shown below, holds every snapshot; `proteus plot` draws that figure
from a sample of 8 snapshots.

The figures below come from one run of this config without any change, the
reference run.

The config limits the run to 8 &times; 10<sup>5</sup> yr of evolution
(`params.stop.time.maximum`), so the reference run below ends at that time
(status: *Completed (target time)*), with the mantle still around 7%
molten ($\Phi \approx 0.07$) rather than fully solidified. Overall, finer 
time resolution will substantially reduce the jumping behavior in the tidal heating.
Ultimately, this is beyond the scope of this tutorial, as it would take substantially 
longer to run. 

<figure markdown="span">
  ![Orbital evolution](../assets/orbit/orbit_tides_orbit.avif#only-light){ width="100%" }
  ![Orbital evolution](../assets/orbit/orbit_tides_orbit_dark.avif#only-dark){ width="100%" }
  <figcaption><b>Planet-star and satellite-planet orbital evolution.</b>
  The planet's heliocentric semi-major axis and eccentricity stay pinned at
  1.00 AU and 0 (Obliqua evolves the planet-satellite pair; the star-planet
  orbit is not perturbed by it here), so the planet's orbital period holds at
  365.2563 days while its axial (spin) period lengthens from 4.00 h to
  7.18 h. About two thirds of this change comes from the tides, which move
  angular momentum from the spin of the planet to the orbit of the satellite.
  The rest comes from the moment of inertia of the planet: it rises by 20%,
  because PROTEUS applies the density of the freezing mantle to a fixed planet
  radius. The satellite's semi-major axis climbs
  from ~3.5 to ~19.7 Earth radii over the run, with its orbital and axial spin
  periods rising together from ~9.1 h to ~121 h (in the plotted time range
  the two agree to within 0.1%, i.e. it stays tidally locked). Its
  eccentricity, 0.05 at the start, is damped away
  within the first ~20 yr, before the plotted time range.</figcaption>
</figure>

<figure markdown="span">
  ![Global flux budget](../assets/orbit/orbit_tides_fluxes_global.avif#only-light){ width="100%" }
  ![Global flux budget](../assets/orbit/orbit_tides_fluxes_global_dark.avif#only-dark){ width="100%" }
  <figcaption><b>Global flux budget.</b> The tides of one step heat the mantle in the next step. The first value of the tidal heating (gold), ~5.5 &times; 10<sup>5</sup> W m<sup>-2</sup> at 10<sup>3</sup> yr, therefore belongs to the orbit at ~20 yr, with the satellite at ~5.3 Earth radii. The next value, ~1.7 &times; 10<sup>4</sup> W m<sup>-2</sup>, belongs to the orbit at 10<sup>3</sup> yr (~9.5 Earth radii) and is about 50 times below the net interior/atmosphere flux (orange/grey). The heating then decreases as the satellite moves away from the planet. At t &approx; 7.8 &times; 10<sup>4</sup> yr it drops from ~290 to ~32 W m<sup>-2</sup>, below the runaway-greenhouse (S&ndash;N) limit: the tidal model has just begun to count the base of the mantle as a solid layer (see the Love-number figure below). It is back at ~210 W m<sup>-2</sup> at 8.8 &times; 10<sup>4</sup> yr, falls in steps to ~5 W m<sup>-2</sup> at 1.5 &times; 10<sup>5</sup> yr, and stays between ~8 and ~13 W m<sup>-2</sup> until 1.8 &times; 10<sup>5</sup> yr. Once less than a quarter of the mantle is molten, it falls below 2 W m<sup>-2</sup> at 1.9 &times; 10<sup>5</sup> yr and then decays smoothly to ~0.5 W m<sup>-2</sup> when the run ends at t = 8 &times; 10<sup>5</sup> yr. The mantle is then still ~7% molten, and the tidal heating sits well below the net interior/atmosphere flux, which ranges over ~40 to ~120 W m<sup>-2</sup> in the last 2 &times; 10<sup>4</sup> yr.</figcaption>
</figure>

<figure markdown="span">
  ![Love number spectrum evolution](../assets/orbit/orbit_tides_lovenumber.avif#only-light){ width="100%" }
  ![Love number spectrum evolution](../assets/orbit/orbit_tides_lovenumber_dark.avif#only-dark){ width="100%" }
  <figcaption><b>Degree-2 Love number spectrum evolution (Obliqua).</b> The dominant, almost always populated mode is the semidiurnal (n=2, m=2, k=2) tide; its forcing frequency |&sigma;| rises from ~4.9 &times; 10<sup>-4</sup> to ~6.5 &times; 10<sup>-4</sup> rad s<sup>-1</sup> in the first ~10<sup>3</sup> yr and then decreases to ~4.6 &times; 10<sup>-4</sup> rad s<sup>-1</sup> as the spin of the planet slows. Both panels show magnitudes. From 10<sup>3</sup> yr on, Re(k<sub>22</sub>) lies between ~0.07 and ~0.12 while the layer list of the tidal model holds only a fluid layer. It jumps to ~1.3 at t &approx; 7.5 &times; 10<sup>4</sup> yr, in the snapshot where a solid layer first appears in this list (&Phi; &approx; 0.69), and the forcing frequency changes by less than 0.5% between these two snapshots. The lowest mantle layer freezes at ~10<sup>4</sup> yr, but Obliqua merges a solid base thinner than 2% of the mantle thickness (<code>orbit.obliqua.min_frac</code>) with the fluid above it. From ~2.8 &times; 10<sup>5</sup> yr on this layer is slightly molten again, with 6% melt at the end of the run. Re(k<sub>22</sub>) stays between ~0.95 and ~1.3 while the solid base lies under the fluid, and once the layer list holds a single solid layer, from t &approx; 1.6 &times; 10<sup>5</sup> yr, it falls from ~0.93 to ~0.64 at the end of the run. It never reaches the threshold of the red rings and is never negative. The magnitude of Im(k<sub>22</sub>) stays below ~0.32 and is smallest, 10<sup>-3.1</sup>, at the end of the run, where the tidal heating is also at its minimum.</figcaption>
</figure>

---

**See also:** [Model description](../Explanations/model.md) | [Orbital dynamics](../Explanations/orbit.md) |[Coupling loop](../Explanations/coupling_loop.md) | [Configuration reference](../Reference/config/params.md) | [Output format](../Reference/output.md)

[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).
