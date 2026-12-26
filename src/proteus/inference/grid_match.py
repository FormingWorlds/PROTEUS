"""Comparison between the grid that `init_grid` names and the study that starts from it."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from attrs import fields, has

from proteus.config import Config, read_config, structure_config
from proteus.config._interior import _STEP_CAP_OFF
from proteus.inference.gen_D_init import grid_directory
from proteus.inference.objective import apply_nested_updates
from proteus.utils.coupler import variable_is_logarithmic
from proteus.utils.helper import recursive_get

NOT_COMPARED = (
    'params.out.',
    'params.offline',
    'params.resume',
    'atmos_clim.spectral_cache',
    'interior_energetics.aragog.allow_resume_law_change',
)


def leaves(config: Config) -> dict:
    """Value of each config field by dotted name, including whole chemistry schedules."""

    def walk(section, prefix):
        """Descend into config sections and preserve the values of their fields."""
        for field in fields(type(section)):
            key = prefix + field.name
            value = getattr(section, field.name)
            if has(type(value)):
                yield from walk(value, key + '.')
            else:
                yield key, value

    return dict(walk(config, ''))


def settings_in_use(raw: dict, path: str) -> dict:
    """Value in use of every compared setting of a raw config, by dotted name.

    Raises:
        ValueError: If the config is refused, for example because its format is too old.
    """
    config = structure_config(raw, path)
    values = leaves(config) | config.linked_defaults()
    # The implicit default and the explicit off sentinel disable the same cap.
    for field in ('phi_step_cap', 'temperature_step_cap', 'entropy_step_cap'):
        key = f'interior_energetics.aragog.{field}'
        if values[key] == 0.0:
            values[key] = _STEP_CAP_OFF
    return {k: v for k, v in values.items() if not k.startswith(NOT_COMPARED)}


def _coordinates(raw: dict, parameters: dict, record: str) -> dict:
    """Read the numeric coordinates that the sampler takes from the grid record."""
    values = {}
    for key in parameters:
        try:
            value = recursive_get(raw, key.split('.'))
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{record} lacks the inferred parameter {key}') from exc
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{record} needs a finite number for {key}, got {value!r}')
        if variable_is_logarithmic(key) and value <= 0:
            raise ValueError(f'{record} needs a positive value for {key}, got {value}')
        values[key] = value
    return values


def validate_grid_match(config: dict) -> None:
    """Refuse a grid whose cases are not runs that the study itself could have made.

    Each case with a helpfile is compared with the reference config at the inferred
    parameters of that case, so every setting outside the inferred parameters must agree.

    Parameters
    ----------
    - config (dict): Inference config with a valid `ref_config` and `parameters`.

    Raises:
        FileNotFoundError: If a case with a helpfile has no `init_coupler.toml`.
        ValueError: Naming each setting that differs, with the values of the grid and the study.
    """
    grid = grid_directory(config)
    if grid is None:
        return
    reference = read_config(config['ref_config'])
    differ = {}
    for helpfile in sorted(Path(grid).glob('case_*/runtime_helpfile.csv')):
        if not helpfile.is_file():
            continue
        record = str(helpfile.with_name('init_coupler.toml'))
        raw = read_config(record)
        inferred = _coordinates(raw, config['parameters'], record)
        case = settings_in_use(raw, record)
        candidate = apply_nested_updates(copy.deepcopy(reference), inferred)
        study = settings_in_use(candidate, config['ref_config'])
        for key in case:
            if case[key] != study[key]:
                found, expected = differ.setdefault(key, ({}, {}))
                found[str(case[key])] = None
                expected[str(study[key])] = None
    if differ:
        lines = [
            f'  {key}: grid {", ".join(found)}; study {", ".join(expected)}'
            for key, (found, expected) in differ.items()
        ]
        raise ValueError(
            f'init_grid: the grid {grid} was made with other settings than the study:\n'
            + '\n'.join(lines)
            + '\nInfer these settings too, set them in ref_config, or name another grid'
        )
