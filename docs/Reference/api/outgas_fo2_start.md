# `proteus.outgas.fo2_start`

The fO$_2$ start mode: a chemistry solve at the offset `outgas.fO2_shift_IW` gives the free O of the start, stored as `O_kg_seed` \[kg\]. By default this solve is made on a fully molten copy of the start state at 2173 K. The first output row takes that O as its budget, so its offset can differ from `outgas.fO2_shift_IW`. Later calls take the O that the planet still has, `O_kg_total` \[kg\]. In the initialisation stage, a new gas mass factor makes the seed again ([Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor)).

For how this part works, see [Start at a buffer offset and keep the oxygen](../../Explanations/fo2_start.md).

## Details of the solves

- **First guess.** From $t$ = 1 yr, in a run without noble gases, CALLIOPE starts its search at the offset of the solve before. In all other cases it starts at `outgas.fO2_shift_IW`, or at IW$-$6 or IW+8 when the set offset lies beyond these values. The search itself covers IW$-$12 up to the offset at which O$_2$ reaches $10^7$ bar ([Limits](../../Explanations/fo2_start.md#limits)).
- **Zalmoxis structure.** The start loop (`interior_struct.zalmoxis.equilibrate_init`, default `true`) makes a chemistry solve and a structure solve in each pass. Once a structure solve has changed `M_mantle`, each pass sets `O_kg_seed` and `T_O_seed` to 0, and the next chemistry solve makes the seed again. After the last pass, this is the solve of row 0. Before that solve the interior module sets `M_mantle` from its own mesh, so the seed of row 0 holds for this mass, as the budgets in ppmw do. With Aragog the 2 masses differ by a relative $10^{-5}$ to $10^{-4}$.
- **Planet mass after the loop.** The loop stops when the radius and the pressure change by less than `interior_struct.zalmoxis.equilibrate_tol` (1 %) in a pass. The last structure solve sets the interior mass so that the interior and the volatiles add up to `planet.mass_tot`. Row 0 solves the chemistry once more on the mesh of the interior module. `M_planet` then misses `planet.mass_tot` by the change of the total volatile mass and of the interior mass: at most 0.2 % for the 5 planets of the [validation case](../../Validation/outgas/fo2_start.md#a-started-planet-holds-the-oxygen-of-its-start-offset). An exchange between melt and gas alone does not change `M_planet`. Near IW+6 and with `dry_mantle = true`, a planet of 1 Earth mass with a core of 10 % and more than about 8 % H by mass of the mantle uses all passes without convergence. The code then logs a WARNING, and `M_planet` misses the configured mass by more.
- **Dummy structure.** The first row, and each initialisation row in which the outgassing takes a new gas mass factor, makes the seed again for each trial of the planet structure; the seed of the last trial then stays.
- **No new seed.** A mantle that keeps its mass through the whole loop keeps its seed. A budget set by the user (`O_mode` other than `"ic_chemistry"`), a fixed offset and a resumed run have no seed to make again.
- **A failed seed.** A reference seed that fails in row 0 falls back to the start state, on the mantle of row 0. If this seed fails too, the run stops. The seed of an earlier pass of the start loop is never used. When the outgassing is repeated within a row for another gas mass factor, the row goes back to a solve that worked ([Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#the-gas-mass-fits-the-column-of-its-own-row)).

## The start offset warning

The code makes this check for a start-state seed, and for a reference seed that fell back to the start state. It finds a fallback from `T_O_seed`, which then differs from `O_seed_T`. A fallback at a start temperature equal to `O_seed_T` shows only its own WARNING.

- **A cold start with atmodeller.** A seed below 1000 K is made at atmodeller's own IW buffer. This buffer lies 0.18, 0.10 and 0.019 dex below the CALLIOPE buffer at 700, 800 and 999 K, and equals it from 1000 K (`_o2_log10_fugacity` in `src/proteus/outgas/atmodeller.py`). The derived offset is taken from the CALLIOPE buffer, so the warning can fire on a correct start.
- **A planet that changes after row 0.** Rows 1 to 3 of the initialisation stage keep the seed of row 0, unless the outgassing takes a new gas mass factor there. When the interior module changes the temperature, the melt mass or the mantle mass between these rows, the derived offset moves away from the start offset.

## The small seed warning

Below `outgas.mass_thresh` \[kg\] the code can treat an element as absent. With CALLIOPE, an escape step can then remove all O that escape can reach. atmodeller stops in the initialisation stage when another element lies above the threshold. Lower [`outgas.mass_thresh`](../config/escape_outgas.md#outgassing-outgas) below the seed mass to keep the oxygen budget as the constraint, or set `planet.fO2_source = "user_constant"` for a fixed IW offset without a conserved oxygen budget.

## Functions

::: proteus.outgas.fo2_start
    options:
      show_source: true
      show_root_heading: true
