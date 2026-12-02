"""Real `Config` objects for unit tests, built from a config file under `input/`.

A test that needs a config calls `make_config` with the fields it cares about,
instead of building a `SimpleNamespace` that holds only those fields. The result
is a full `Config`: every other field has the value a real run would read, and
an override that the config refuses fails here, not later in the test.
"""

from __future__ import annotations

import copy
import functools
from pathlib import Path

INPUT_DIR = Path(__file__).parents[2] / 'input'


@functools.cache
def _raw_config(base: str) -> dict:
    from proteus.config import read_config

    return read_config(INPUT_DIR / f'{base}.toml')


def make_config(overrides: dict | None = None, base: str = 'dummy'):
    """Return the config of `input/<base>.toml` with dotted-key overrides.

    The overrides go into the TOML table before the config is built, so the
    result is the config of a file that holds them: the loader checks the keys,
    converts the values, runs every validator and derives the values that depend
    on other fields. The file is read once per test process; each call builds a
    new `Config`.

    Parameters
    ----------
    overrides : dict, optional
        Values by dotted key, for example
        ``{'interior_energetics.module': 'aragog', 'params.dt.maximum': 1e5}``.
    base : str
        Config file under ``input/``, without the ``.toml`` suffix.

    Returns
    -------
    Config
        The config with the overrides applied.

    Raises
    ------
    UnknownConfigKeyError
        An override names a key that the config does not have.
    ValueError
        A validator refuses the resulting config.
    """
    from proteus.config import (
        UnknownConfigKeyError,
        find_key_problems,
        format_orphan_message,
        structure_config,
    )

    raw = copy.deepcopy(_raw_config(base))
    for key, value in (overrides or {}).items():
        *parents, leaf = key.split('.')
        table = raw
        for name in parents:
            table = table.setdefault(name, {})
            if not isinstance(table, dict):
                raise UnknownConfigKeyError(f'{key}: {name} is a value, not a table')
        table[leaf] = value

    orphans, mistyped = find_key_problems(raw)
    if orphans or mistyped:
        raise UnknownConfigKeyError(format_orphan_message(orphans, base, mistyped))
    return structure_config(raw, f'make_config({base!r})')
