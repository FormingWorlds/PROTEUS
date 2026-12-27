"""Start an O-budget run at a buffer offset.

With ``planet.fO2_source = 'from_O_budget'`` and ``planet.elements.O_mode = 'ic_chemistry'``
an outgassing call of the start takes the free O (atmosphere and dissolved volatiles, in
atmodeller also condensates) that the planet holds at the fixed offset ``outgas.fO2_shift_IW``
as ``O_kg_seed`` [kg]. With ``planet.elements.O_seed_at = 'reference'`` (the default) that
seed is made on the start row at ``O_seed_T``, fully molten and without condensates; with
``'start'`` on the start row as it is. A new mantle mass in the start equilibration
(``interior_energetics.wrapper.equilibrate_initial_state``) and a new gas mass factor in the
init stage (``outgas.mass_factor``) clear the seed, and the next call makes it again. Every
later call takes the O budget as input: the seed less the O that the silicate gave
(``O_kg_seed_from_silicate``) and less the escaped O. The derived offset
``fO2_shift_IW_derived`` then moves as the planet cools, the melt freezes and the gas escapes.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from proteus.outgas.melt_oxygen import melt_silicate_oxygen

if TYPE_CHECKING:
    import pandas as pd

    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Warnings: O closure above this many solver bounds; offset of the init stage from the start
# above max(floor, factor * fO2_shift_uncertainty) [dex]; fO2_shift_uncertainty crossing [dex].
CLOSURE_WARN_FACTOR = 10.0
START_SHIFT_FLOOR_DEX = 1.0e-3
FO2_UNCERTAINTY_WARN_DEX = 0.1

# O of the volatiles [kg], O that the silicate gave [kg] and the temperature [K] of the seed
SEED_COLUMNS = ('O_kg_seed', 'O_kg_seed_from_silicate', 'T_O_seed')


def seeds_o_budget(config: Config) -> bool:
    """Whether the run starts at ``outgas.fO2_shift_IW`` and then conserves the O it held."""
    return (
        config.planet.fO2_source == 'from_O_budget'
        and config.planet.elements.O_mode == 'ic_chemistry'
    )


def seed_due(config: Config, hf_row: dict) -> bool:
    """Whether this call must make the seed: start mode, no finite positive ``O_kg_seed``."""
    return seeds_o_budget(config) and not 0.0 < float(hf_row.get('O_kg_seed', 0.0)) < np.inf


def call_fO2_source(config: Config, hf_row: dict) -> str:
    """Use user_constant for the seed call and the configured source otherwise."""
    return 'user_constant' if seed_due(config, hf_row) else config.planet.fO2_source


def refuse_late_seed(config: Config, hf_row: dict, *, initial: bool) -> None:
    """Raise RuntimeError when the seed is due on a resume or after the init stage."""
    if seed_due(config, hf_row) and (config.params.resume or not initial):
        raise RuntimeError(
            'The fO2 start mode finds no finite positive O seed (O_kg_seed) after the start of '
            'the run; a seed made now would hold the O of a later state. Start a new run. With '
            'planet.elements.O_mode = "kg", a resumed run keeps the O of its last row.'
        )


def check_resume_oxygen(
    config: Config, config_path: Path | str, output_dir: Path | str
) -> None:
    """Refuse an implicit change of oxygen law before any resume write.

    Parameters
    ----------
    config
        Requested configuration with defaults applied.
    config_path
        Input file that identifies the user's explicit choices.
    output_dir
        Run directory with the original configuration in init_coupler.toml.
    """
    from proteus.config import read_config

    try:
        requested = read_config(config_path).get('planet', {})
    except (OSError, ValueError):
        requested = {}
    if not isinstance(requested, dict) or not isinstance(requested.get('elements', {}), dict):
        raise ValueError(f'Expected planet and planet.elements tables in {config_path}.')
    explicit_source = 'fO2_source' in requested
    explicit_mode = 'O_mode' in requested.get('elements', {})

    record = Path(output_dir) / 'init_coupler.toml'
    try:
        saved = read_config(record)
    except (OSError, ValueError):
        saved = {}
    version = str(saved.get('config_version'))
    planet = saved.get('planet', {})
    elements = planet.get('elements', {}) if isinstance(planet, dict) else None
    default = source = mode = None
    if isinstance(planet, dict):
        if version in ('3.0', '3.1', '3.2'):
            default = 'user_constant'
        elif version in ('3.3', '3.4'):
            default = 'from_O_budget'
        source = planet.get('fO2_source', default)
        if isinstance(elements, dict):
            mode = elements.get('O_mode', 'ic_chemistry' if default else None)
    known_source = source in ('user_constant', 'from_O_budget', 'from_mantle_redox')
    known_mode = mode in (
        'ic_chemistry',
        'kg',
        'ppmw',
        'FeO_mantle_wt_pct',
    )
    if not (known_source or explicit_source) or not (known_mode or explicit_mode):
        raise ValueError(
            f'Cannot determine the oxygen law from {record}. Set the original '
            'planet.fO2_source and planet.elements.O_mode explicitly to resume.'
        )

    changes = []
    if not explicit_source and source != config.planet.fO2_source:
        changes.append(f'planet.fO2_source = "{source}"')
    if not explicit_mode and mode != config.planet.elements.O_mode:
        changes.append(f'planet.elements.O_mode = "{mode}"')
    if changes:
        raise ValueError(
            f'The requested defaults change the oxygen law in {record}. '
            'To retain the recorded settings, set ' + ' and '.join(changes) + '.'
        )

    if seeds_o_budget(config) and (
        (known_source and source != 'from_O_budget') or (known_mode and mode != 'ic_chemistry')
    ):
        raise ValueError(
            f'The oxygen law in {record} supplies no initial O_kg_seed. '
            'Start a new run to set it, or use planet.elements.O_mode = "kg" '
            'to keep the oxygen mass of the saved row.'
        )


def restore_seed(config: Config, hf_all: pd.DataFrame) -> None:
    """On resume, zero the seed columns in the last row outside the start mode (its O
    follows another rule); in the start mode, raise RuntimeError for a row without a seed."""
    last = hf_all.index[-1]
    if seeds_o_budget(config):
        refuse_late_seed(config, hf_all.loc[last].to_dict(), initial=False)
    else:
        hf_all.loc[last, list(SEED_COLUMNS)] = 0.0


def drop_seed(hf_row: dict) -> None:
    """Set the seed columns to 0, so the next call of the start mode makes a new seed."""
    hf_row['O_kg_seed'] = hf_row['O_kg_seed_from_silicate'] = hf_row['T_O_seed'] = 0.0


def check_resume_melt_oxygen(config: Config, output_dir: Path | str) -> None:
    """Refuse a resume with another ``outgas.calliope.melt_oxygen`` than the stored run.

    The O columns of a helpfile rest on 1 setting. The settings record names it. Where the record
    is damaged or has no such key, the rows of the helpfile show it
    (:func:`~proteus.outgas.melt_oxygen.settings_of_rows`). A helpfile without the column
    ``O_kg_from_silicate`` is a run without the terms.

    Parameters
    ----------
    config
        Requested configuration with defaults applied.
    output_dir
        Run directory with the original configuration in init_coupler.toml and the helpfile.

    Raises
    ------
    ValueError
        If the run has another setting, or its helpfile fits no setting.
    OSError
        If the record does not name the setting and the helpfile cannot be read.
    """
    from proteus.config import read_config
    from proteus.outgas.melt_oxygen import settings_of_rows
    from proteus.utils.coupler import helpfile_path, read_helpfile_table

    if config.outgas.module != 'calliope':
        return
    try:
        record = read_config(Path(output_dir) / 'init_coupler.toml')
        stored = [record['outgas']['calliope']['melt_oxygen']]
    except (OSError, ValueError, KeyError, TypeError):
        stored = []
    if stored not in (['none'], ['sulfide'], ['sulfide_nitride']):
        rows = read_helpfile_table(helpfile_path(str(output_dir)))
        stored = ['none']
        if 'O_kg_from_silicate' in rows:
            stored = settings_of_rows(rows.to_dict('records'))
    requested = config.outgas.calliope.melt_oxygen
    if not stored:
        raise ValueError(
            f'init_coupler.toml in {output_dir} does not give outgas.calliope.melt_oxygen, and '
            'the oxygen of the rows fits none of its values. Start a new run.'
        )
    if requested not in stored:
        names = ' or '.join(f'"{law}"' for law in stored)
        raise ValueError(
            f'The run in {output_dir} was made with outgas.calliope.melt_oxygen = {names}, '
            f'and the resume requests "{requested}". To continue it, set melt_oxygen = {names}; '
            'for the other setting, start a new run.'
        )


def _seed_mass(hf_row: dict) -> float:
    """O mass [kg] of a buffered seed solve; RuntimeError unless finite and positive."""
    O_kg = float(hf_row['O_kg_total'])
    if not (np.isfinite(O_kg) and O_kg > 0.0):
        raise RuntimeError(
            f'O_kg_seed must be finite and positive, the seed call gave {O_kg} kg'
        )
    return O_kg


def store_seed(hf_row: dict) -> None:
    """Store the solved O mass as O_kg_seed and the O that the silicate gave, both in kg.

    Raise RuntimeError before storing a non-finite or non-positive mass.
    """
    O_kg = _seed_mass(hf_row)
    hf_row['O_kg_seed'] = O_kg
    hf_row['O_kg_seed_from_silicate'] = float(hf_row.get('O_kg_from_silicate', 0.0))
    log.info('O budget seeded at the start offset: O_kg_seed = %.6e kg', O_kg)


def start_shift_limit(u: float) -> float:
    """Largest accepted distance [dex] of a derived offset from the start offset:
    ``START_SHIFT_FLOOR_DEX`` or ``CLOSURE_WARN_FACTOR`` times the uncertainty ``u`` [dex],
    whichever is larger; a NaN ``u`` leaves the floor, an infinite one no limit."""
    return max(START_SHIFT_FLOOR_DEX, CLOSURE_WARN_FACTOR * u if not np.isnan(u) else 0.0)


def speciation(hf_row: dict) -> str:
    """Short text of a solved state: surface pressure, O2 mass share of the O, and the
    H2/H2O and CO/CO2 partial-pressure ratios."""

    def ratio(num, den) -> float:
        return float(num) / float(den) if float(den) > 0.0 else np.nan

    O_kg = float(hf_row.get('O_kg_total', 0.0))
    o2 = float(hf_row.get('O2_kg_atm', 0.0)) / O_kg if O_kg > 0.0 else np.nan
    return (
        f'P_surf {float(hf_row.get("P_surf", np.nan)):.4g} bar, O2 {o2:.3g} of the O, '
        f'H2/H2O {ratio(hf_row.get("H2_bar", 0.0), hf_row.get("H2O_bar", 0.0)):.3g}, '
        f'CO/CO2 {ratio(hf_row.get("CO_bar", 0.0), hf_row.get("CO2_bar", 0.0)):.3g}'
    )


@contextmanager
def _condensates_off(config: Config):
    """Turn the atmodeller condensates off for the solves inside, and restore the flag after."""
    atm = config.outgas.atmodeller
    was = atm.include_condensates
    if config.outgas.module == 'atmodeller':
        atm.include_condensates = False
    try:
        yield
    finally:
        atm.include_condensates = was


def _seed_at_start(hf_row: dict, solve: Callable[[dict], None], T0: float) -> None:
    """Buffered solve of the row as it is; its O is the seed, made at ``T0`` [K]."""
    solve(hf_row)
    store_seed(hf_row)
    hf_row['T_O_seed'] = T0


def seed_call(config: Config, hf_row: dict, solve: Callable[[dict], None]) -> float | None:
    """Seed O using solve(row) in place.

    For a reference seed, solve a molten copy at O_seed_T [K] without condensates,
    check that its O budget recovers the offset within start_shift_limit, then solve
    the start row with that budget. Return the oxygen_budget [kg] and record T_O_seed [K].

    On RuntimeError, ValueError or a missed offset, warn and restore the start row.
    This fallback and the explicit start option seed there at the buffered offset,
    record T_O_seed as T_magma clipped to T_floor [K] and return None. If both
    attempts fail, raise RuntimeError with both errors.
    """
    offset = float(config.outgas.fO2_shift_IW)
    temperature = float(hf_row['T_magma'])
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise RuntimeError(
            f'T_magma must be finite and above 0 K to set the oxygen budget, got {temperature} K'
        )
    T0 = max(temperature, float(config.outgas.T_floor))
    if config.planet.elements.O_seed_at == 'start':
        _seed_at_start(hf_row, solve, T0)
        return None
    T_ref = float(config.planet.elements.O_seed_T)
    start, step, spec = dict(hf_row), 1, 'no seed state'
    molten = dict(start, T_magma=T_ref, Phi_global=1.0)
    try:
        with _condensates_off(config):
            seed = dict(molten, O_kg_seed=0.0)
            solve(seed)
            spec, O_kg = speciation(seed), _seed_mass(seed)
            given = float(seed.get('O_kg_from_silicate', 0.0))
            step, check = 2, dict(molten, O_kg_seed=O_kg, O_kg_total=O_kg)
            check['O_kg_from_silicate'] = given
            solve(check)
        shift = abs(float(check['fO2_shift_IW_derived']) - offset)
        if not shift <= start_shift_limit(float(check['fO2_shift_uncertainty'])):
            raise RuntimeError(f'the seed gives the start offset back to {shift:.3e} dex')
        step = 3
        hf_row['O_kg_seed'] = hf_row['O_kg_total'] = O_kg
        hf_row['O_kg_seed_from_silicate'] = hf_row['O_kg_from_silicate'] = given
        solve(hf_row)
    except (RuntimeError, ValueError) as err:
        hf_row.clear()
        hf_row.update(start)
        log.warning(
            'O seed at T_ref = %.1f K failed in solve %d of 3 (%s; %s): seeding at the start '
            'state, T = %.1f K, offset %+.3f',
            T_ref, step, err, spec, T0, offset,
        )  # fmt: skip
        try:
            _seed_at_start(hf_row, solve, T0)
        except (RuntimeError, ValueError) as err_start:
            raise RuntimeError(
                f'The O seed failed at T_ref = {T_ref} K (solve {step}: {err}) and at the '
                f'start state, T = {T0} K: {err_start}'
            ) from err_start
        return None
    hf_row['T_O_seed'] = T_ref
    moved = float(hf_row['fO2_shift_IW_derived']) - offset
    log.info(
        'O budget seeded at %+.3f at T_ref = %.1f K (%s): O_kg_seed = %.6e kg; the start '
        'state at T = %.1f K holds it at %+.3f dex from the start offset',
        offset, T_ref, spec, O_kg, T0, moved,
    )  # fmt: skip
    return O_kg - given


def closure_bound(config: Config, O_budget: float, from_silicate: float = 0.0) -> float:
    """Return the O closure warning bound [kg]: 10 times the CALLIOPE acceptance bound, which is
    ``solver_rtol`` times the O from the silicate plus an O budget above 0, both of the solve."""
    scale = from_silicate + max(O_budget, 0.0)
    return CLOSURE_WARN_FACTOR * config.outgas.solver_rtol * scale


def check_conserving_call(
    config: Config, hf_row: dict, *, initial: bool, prev_uncertainty: float, O_budget: float
) -> None:
    """Raise RuntimeError for negative or non-finite total O [kg].

    Warn if the residual exceeds closure_bound for the available O_budget [kg],
    if the initial offset misses start_shift_limit [dex], or if uncertainty crosses
    FO2_UNCERTAINTY_WARN_DEX since prev_uncertainty [dex].
    """
    O_kg = float(hf_row['O_kg_total'])
    if not (np.isfinite(O_kg) and O_kg >= 0.0):
        raise RuntimeError(f'O_kg_total of the conserving call is {O_kg} kg')
    res = abs(float(hf_row['O_res']))
    bound = closure_bound(config, O_budget, melt_silicate_oxygen(hf_row))
    if not res <= bound:
        log.warning('O closure |O_res| = %.3e kg is above %.3e kg', res, bound)
    u = float(hf_row['fO2_shift_uncertainty'])
    if initial:
        shift = abs(float(hf_row['fO2_shift_IW_derived']) - config.outgas.fO2_shift_IW)
        level = logging.INFO if shift <= start_shift_limit(u) else logging.WARNING
        log.log(level, 'Derived offset differs from the start offset by %.3e dex', shift)
    above = u > FO2_UNCERTAINTY_WARN_DEX
    if not np.isnan(u) and above != (prev_uncertainty > FO2_UNCERTAINTY_WARN_DEX):
        log.warning(
            'fO2_shift_uncertainty %s %.1f dex: %.3f dex at %.2e yr',
            'rises above' if above else 'falls below',
            FO2_UNCERTAINTY_WARN_DEX,
            u,
            float(hf_row['Time']),
        )
