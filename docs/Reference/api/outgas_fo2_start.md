# `proteus.outgas.fo2_start`

The fO$_2$ start mode: the first outgassing call solves at the offset `outgas.fO2_shift_IW` and stores the O it holds as `O_kg_seed`; later calls conserve that O. In the initialisation stage, a new gas mass factor makes the seed again ([Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor)).

For how this part works, see [Start at a buffer offset and keep the oxygen](../../Explanations/fo2_start.md).

## Details of the solves

- **First guess.** From $t$ = 1 yr, in a run without noble gases, CALLIOPE starts its search at the offset of the solve before. In all other cases it starts at `outgas.fO2_shift_IW`, or at IW$-$6 or IW+8 when the set offset lies beyond these values. The search itself covers IW$-$12 up to the offset at which O$_2$ reaches $10^7$ bar ([Limits](../../Explanations/fo2_start.md#limits)).
- **Dummy structure.** The first row, and each initialisation row with a new gas mass factor, makes the seed again for each trial of the planet structure; the seed of the last trial then stays.

## The start offset warning

The code makes this check for a start-state seed, and for a reference seed that fell back to the start state. It finds a fallback from `T_O_seed`, which then differs from `O_seed_T`. A fallback at a start temperature equal to `O_seed_T` shows only its own WARNING.

- **A cold start with atmodeller.** A seed below 1000 K is made at atmodeller's own IW buffer. This buffer lies 0.18, 0.10 and 0.019 dex below the CALLIOPE buffer at 700, 800 and 999 K, and equals it from 1000 K (`_o2_log10_fugacity` in `src/proteus/outgas/atmodeller.py`). The derived offset is taken from the CALLIOPE buffer, so the warning can fire on a correct start.
- **A planet that changes during the initialisation.** A planet of 5 Earth masses at IW+2 with atmodeller and a start-state seed is an example. Its fixed-offset run needs $1.3 \times 10^{-4}$ more O, as a fraction of the seed, at its first output. The start-mode run lies $1.04 \times 10^{-3}$ dex below the start offset there, just above the limit of $10^{-3}$ dex.

## The small seed warning

Below `outgas.mass_thresh` \[kg\] the code can treat an element as absent. With CALLIOPE, an escape step can then remove all O that escape can reach. atmodeller stops in the initialisation stage when another element lies above the threshold. Lower [`outgas.mass_thresh`](../config/escape_outgas.md#outgassing-outgas) below the seed mass to keep the oxygen budget as the constraint, or set `planet.fO2_source = "user_constant"` for a fixed IW offset without a conserved oxygen budget.

## Functions

::: proteus.outgas.fo2_start
    options:
      show_source: true
      show_root_heading: true
