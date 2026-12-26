from __future__ import annotations

import dis
import json
import logging
import os
import tomllib
import traceback
import warnings
from functools import reduce
from pathlib import Path
from types import CodeType
from typing import Literal, Union

import attr
import cattrs
from cattrs.errors import AttributeValidationNote, IterableValidationNote

from ._config import Config, valid_config_version
from ._interior import _STEP_CAP_FIELDS
from .orphans import (
    UnknownConfigKeyError,
    field_path_kind,
    find_key_problems,
    format_orphan_message,
)

log = logging.getLogger('fwl.' + __name__)
_ATTR_DIR = os.path.join(os.path.dirname(attr.__file__), '')


def structure_k_val(val, _cls):
    if isinstance(val, bool) or not isinstance(val, (int, str)):
        raise ValueError(f'Expected int or "none", got {val!r}')
    if val == 'none':
        return 'none'
    return int(val)


def structure_bool(val, _cls):
    """Return a TOML boolean as it is; refuse any other value instead of casting it."""
    if not isinstance(val, bool):
        raise TypeError(f'must be true or false, got {val!r}')
    return val


def structure_optional_bool(val, _cls):
    """Return a TOML boolean, or None for the string "none"; refuse any other value."""
    if val == 'none':
        return None
    return structure_bool(val, _cls)


def structure_float_or_str(val, _cls):
    """Return a number or a string as it is; the field validator checks the value."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise TypeError(f'must be a number or a string, got {val!r}')
    return val


def structure_number(val, _cls):
    """Return an int or a float as it is; refuse a bool or a string, which float() would take."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f'must be a number, got {val!r}')
    return val


def structure_float(val, _cls):
    """Return a number as a float, and refuse a bool or a string, which float() would take.

    Without this, ``P_photo = true`` loads as 1.0 and passes a positivity check.
    """
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f'must be a number, got {val!r}')
    return float(val)


# PROTEUS's own converter, so importing PROTEUS leaves the global cattrs converter as it is
converter = cattrs.Converter()
converter.register_structure_hook(Union[int, Literal['none']], structure_k_val)
converter.register_structure_hook(bool, structure_bool)
converter.register_structure_hook(float, structure_float)
converter.register_structure_hook(bool | None, structure_optional_bool)
converter.register_structure_hook(float | str, structure_float_or_str)
converter.register_structure_hook(float | int, structure_number)


def _is_explicit_zero(value: object) -> bool:
    """True for a TOML int or float value of zero, false for a bool or 0.0."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0.0


def _check_step_cap_zeros(raw: dict, path: Path | str) -> None:
    """Reject an explicit 0.0 for an Aragog step-cap field.

    -1.0 is the canonical explicit off spelling for a step cap, so an explicit
    0.0 is refused and the user is pointed at -1.0. An absent key resolves to
    the schema default 0.0, which the wrapper reads as off, so only a value the
    file actually sets is checked here. Checked only when
    ``interior_energetics.module`` resolves to ``aragog`` (an absent module key
    included, since aragog is the schema default); for any other module the
    step-cap fields are inert.

    Parameters
    ----------
    raw:
        Raw TOML dict as returned by `read_config`.
    path:
        Config file the dict came from, quoted back in any error.

    Raises
    ------
    ValueError
        If a step-cap field is explicitly set to 0.0.
    """
    interior_energetics = raw.get('interior_energetics', {})
    if not isinstance(interior_energetics, dict):
        return
    if interior_energetics.get('module', 'aragog') != 'aragog':
        return
    aragog = interior_energetics.get('aragog', {})
    if not isinstance(aragog, dict):
        return
    zeroed = [f for f in _STEP_CAP_FIELDS if _is_explicit_zero(aragog.get(f))]
    if zeroed:
        names = ', '.join(f'interior_energetics.aragog.{f}' for f in zeroed)
        raise ValueError(
            f'Invalid configuration in {path}:\n'
            f'  {names} set to 0.0, which is ambiguous with the unset default.\n'
            f'  Omit the key to use the default, set it to -1.0 to disable the cap, '
            f'or set a positive value for a custom cap.'
        )


def none_warning(raw: dict, config: Config, path: Path | str) -> str:
    """Name the value that a setting given as "none" takes from the other settings.

    "none" reads as off, but for these settings it means unset, and their default can switch
    a process on, such as the tidal reduction of the escape barrier.

    Parameters
    ----------
    raw:
        Raw TOML dict as returned by `read_config`, with its keys checked.
    config:
        The configuration structured from it.
    path:
        Config file the dict came from, quoted in the warning.

    Returns
    -------
    str
        The warning, or '' when the file gives none of these settings as "none".
    """
    taken = []
    for key, value in config.linked_defaults().items():
        *parents, leaf = key.split('.')
        table = reduce(lambda t, name: t.get(name, {}), parents, raw)
        if table.get(leaf) == 'none' and value is not None:
            taken.append(f'{key} = {json.dumps(value)}')
    if not taken:
        return ''
    return (
        f'{path}: "none" does not switch these settings off, it takes the default that follows '
        f'the other settings: {", ".join(taken)}. Give a value to change it.'
    )


def _reads_instance(code: CodeType) -> bool:
    """Whether the validator with this code reads its first argument, the instance."""
    name = code.co_varnames[0]
    return name in code.co_cellvars or any(
        i.opname.startswith('LOAD_FAST')
        and name in (i.argval if isinstance(i.argval, tuple) else (i.argval,))
        for i in dis.get_instructions(code)
    )


def _checked_field(exc: BaseException) -> str:
    """Name of the one field *exc* is about, or '' when it can concern several.

    Parameters
    ----------
    exc:
        A leaf error that cattrs collected while it built an attrs class.

    Returns
    -------
    str
        The field whose converter raised, or whose validator raised without reading the
        instance (an attrs built-in, or a PROTEUS validator that checks only its value);
        '' for a validator that reads the instance and can so compare several fields, and for
        an error from __attrs_post_init__, which concerns the section.

    Notes
    -----
    The callee comes from the bytecode of the attrs-generated ``__init__`` at the call
    that raised, so it does not depend on the generated source being in linecache.
    """
    tb = exc.__traceback__
    while tb is not None and not tb.tb_frame.f_code.co_filename.startswith('<attrs generated'):
        tb = tb.tb_next
    if tb is None:
        return ''
    called = [
        i.argval
        for i in dis.get_instructions(tb.tb_frame.f_code)
        if i.offset <= tb.tb_lasti
        and str(i.argval).startswith(
            ('__attr_converter_', '__attr_validator_', '__attrs_post_init__')
        )
    ]
    if not called or called[-1] == '__attrs_post_init__':
        return ''
    kind, _, name = called[-1].removeprefix('__attr_').partition('_')
    own = (f.f_code for f, _ in traceback.walk_tb(tb.tb_next))
    validator = next((c for c in own if not c.co_filename.startswith(_ATTR_DIR)), None)
    return (
        name
        if kind == 'converter' or validator is None or not _reads_instance(validator)
        else ''
    )


def _error_lines(exc: BaseException, path: str = '') -> list[str]:
    """One ``key.path: reason`` line per leaf of a cattrs structuring error.

    Parameters
    ----------
    exc:
        The error cattrs raised, usually a nested exception group.
    path:
        Dotted key path of *exc* in the config.

    Returns
    -------
    list[str]
        The leaf errors in the order cattrs raised them.
    """
    if not isinstance(exc, cattrs.errors.BaseValidationError):
        reason = exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc)
        head = (reason.split() or [''])[0].rstrip(':')
        has_path = head == path or head.startswith(f'{path}.')
        return [f'{path}: {reason}' if path and not has_path else reason]
    lines = []
    for sub in exc.exceptions:
        notes = getattr(sub, '__notes__', ())
        step = next(
            (n.name for n in notes if isinstance(n, AttributeValidationNote)), ''
        ) or _checked_field(sub)
        index = next((n.index for n in notes if isinstance(n, IterableValidationNote)), None)
        sub_path = '.'.join(p for p in (path, step) if p)
        if index is not None:
            sub_path += f'[{index}]'
        lines += _error_lines(sub, sub_path)
    return lines


def read_config(path: Path | str) -> dict:
    """Read config file from path"""
    log.debug('Reading config from %s', path)
    with open(path, 'rb') as f:
        config = tomllib.load(f)
    log.debug('TOML sections loaded: %s', sorted(config.keys()))
    return config


def structure_config(raw: dict, path: Path | str) -> Config:
    """Structure a raw config dict into a Config object.

    This performs no key checking: cattrs discards anything the schema does not
    map, so a caller that uses this directly is responsible for having checked
    the keys itself. `read_config_object` is the checked entry point and is
    what almost every caller wants. The step is separate so the runner can
    obtain a configuration, resolve the output directory named inside it, and
    record a refusal there before raising.

    Parameters
    ----------
    raw:
        Raw TOML dict as returned by `read_config`.
    path:
        Config file the dict came from, quoted back in any error.

    Returns
    -------
    Config
        The structured configuration.

    Raises
    ------
    ValueError
        If a value fails validation, with one ``key.path: reason`` line per error. attrs
        stops at the first validator that fails in a section, so a section reports one
        validator error at a time.
    """

    # The version decides how the rest of the file reads, so a file of another
    # version is refused before any other check can report a symptom of it. A 3.0
    # file could leave the key out, so a file without it is read as 3.0.
    version = str(raw.get('config_version', '3.0'))
    try:
        valid_config_version(None, None, version)
    except ValueError as exc:
        missing = '' if 'config_version' in raw else 'no config_version, read as "3.0". '
        raise ValueError(
            f'Invalid configuration in {path}:\n  config_version: {missing}{exc}'
        ) from None

    _check_step_cap_zeros(raw, path)

    try:
        obj = converter.structure(raw, Config)
        if (
            obj.planet.fO2_source == 'from_O_budget'
            and obj.planet.elements.O_mode != 'ic_chemistry'
            and 'fO2_shift_IW' in raw.get('outgas', {})
            and obj.outgas.fO2_shift_IW != 0.0
        ):
            warnings.warn(
                f'outgas.fO2_shift_IW = {obj.outgas.fO2_shift_IW:.3f} is only the initial '
                'guess for the solver. With planet.fO2_source = "from_O_budget", '
                'the explicit oxygen budget determines the offset.',
                UserWarning,
                stacklevel=2,
            )
        log.debug(
            'Config structured: star.module=%s, interior_energetics.module=%s, '
            'outgas.module=%s, atmos_clim.module=%s, escape.module=%s',
            obj.star.module,
            obj.interior_energetics.module,
            obj.outgas.module,
            obj.atmos_clim.module,
            obj.escape.module,
        )
        return obj

    # Catch validation exceptions
    except cattrs.errors.ClassValidationError as e:
        detail = '\n  '.join(_error_lines(e))
        raise ValueError(
            f'Invalid configuration in {path}:\n  {detail}\n'
            f'See input/all_options.toml for the full parameter reference.'
        ) from None


def read_config_object(path: Path | str) -> Config:
    """Read and validate config into Config object.

    Parameters
    ----------
    path:
        Path to the TOML config file.

    Returns
    -------
    Config
        The structured configuration.

    Raises
    ------
    UnknownConfigKeyError
        If the file carries keys the schema cannot accept.
    ValueError
        If a value fails validation.
    """

    # Read config from TOML file in path as a raw dict.
    cfg = read_config(path)

    # Reject unusable keys before structuring, so that a typo is reported as a
    # typo rather than as whatever the resulting default happens to break
    # further downstream.
    orphans, mistyped = find_key_problems(cfg)
    if orphans or mistyped:
        raise UnknownConfigKeyError(format_orphan_message(orphans, path, mistyped))

    config = structure_config(cfg, path)
    if message := none_warning(cfg, config, path):
        log.warning(message)
    return config


__all__ = [
    'Config',
    'UnknownConfigKeyError',
    'read_config_object',
    'read_config',
    'structure_config',
    'none_warning',
    'field_path_kind',
    'find_key_problems',
    'format_orphan_message',
]
