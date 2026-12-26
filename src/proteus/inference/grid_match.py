"""Comparison between the grid that `init_grid` names and the study that starts from it."""

from __future__ import annotations

import copy
from pathlib import Path

from attrs import asdict

from proteus.config import Config, read_config, structure_config
from proteus.inference.gen_D_init import grid_directory
from proteus.inference.objective import apply_nested_updates

# Settings that say where and how a run writes, or that `Proteus.start` records after the
# config is read: the step caps hold the value that the installed Aragog uses.
NOT_COMPARED = (
    'params.out.',
    'params.offline',
    'params.resume',
    'atmos_clim.spectral_cache',
    'interior_energetics.aragog.allow_resume_law_change',
    'interior_energetics.aragog.phi_step_cap',
    'interior_energetics.aragog.temperature_step_cap',
    'interior_energetics.aragog.entropy_step_cap',
    'interior_energetics.aragog.phase_boundary_cap',
)


def leaves(config: Config) -> dict:
    """Value of every field of a config by dotted name."""

    def walk(table: dict, prefix: str):
        for key, value in table.items():
            if isinstance(value, dict):
                yield from walk(value, f'{prefix}{key}.')
            else:
                yield prefix + key, value

    return dict(walk(asdict(config), ''))


def settings_in_use(raw: dict, path: str) -> dict:
    """Value in use of every compared setting of a raw config, by dotted name.

    Raises:
        ValueError: If the config is refused, for example because its format is too old.
    """
    config = structure_config(raw, path)
    values = leaves(config) | config.linked_defaults()
    return {k: v for k, v in values.items() if not k.startswith(NOT_COMPARED)}


def validate_grid_match(config: dict) -> None:
    """Refuse a grid whose cases are not runs that the study itself could have made.

    Each case with a helpfile is compared with the reference config at the inferred
    parameters of that case, so only settings that the study does not infer can differ.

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
        record = str(helpfile.with_name('init_coupler.toml'))
        case = settings_in_use(read_config(record), record)
        inferred = {k: case[k] for k in config['parameters'] if k in case}
        candidate = apply_nested_updates(copy.deepcopy(reference), inferred)
        study = settings_in_use(candidate, config['ref_config'])
        for key in case:
            if case[key] != study[key]:
                differ.setdefault(key, (study[key], []))[1].append(case[key])
    if differ:
        lines = [
            f'  {key}: grid {", ".join(dict.fromkeys(map(str, found)))}; study {value}'
            for key, (value, found) in differ.items()
        ]
        raise ValueError(
            f'init_grid: the grid {grid} was made with other settings than the study:\n'
            + '\n'.join(lines)
            + '\nInfer these settings too, set them in ref_config, or name another grid'
        )
