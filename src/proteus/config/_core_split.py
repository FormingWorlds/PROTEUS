from __future__ import annotations

import math
import numbers

from attrs import define, field

from ._converters import none_if_none

SPLIT_ELEMENTS = ('H', 'C', 'N', 'S')


def _real(instance, attribute, value):
    """Refuse a value that is not a finite real number; a TOML boolean is not a number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f'core_split.{attribute.name} must be a finite number, got {value!r}')


def _positive(instance, attribute, value):
    """Refuse a value that is not a finite real number above zero."""
    _real(instance, attribute, value)
    if value <= 0:
        raise ValueError(f'core_split.{attribute.name} must be above 0, got {value!r}')


def _boolean(instance, attribute, value):
    """Refuse anything but true or false, an integer included."""
    if not isinstance(value, bool):
        raise ValueError(f'core_split.{attribute.name} must be true or false, got {value!r}')


def _elements(instance, attribute, value):
    """Refuse an element outside H, C, N and S, a repeated one, or a value that is not a list."""
    if not isinstance(value, list) or not all(isinstance(e, str) for e in value):
        raise ValueError(f'core_split.elements must be a list of element names, got {value!r}')
    unknown = [e for e in value if e not in SPLIT_ELEMENTS]
    if unknown or len(set(value)) != len(value):
        raise ValueError(
            f'core_split.elements must name each of {SPLIT_ELEMENTS} at most once, got {value!r}'
        )


def _laws(instance, attribute, value):
    """Refuse a law for an element the split does not hold, or a law name that is not text."""
    if not isinstance(value, dict):
        raise ValueError(
            f'core_split.laws must be a table of element to law name, got {value!r}'
        )
    for el, name in value.items():
        if el not in instance.elements:
            raise ValueError(
                f'core_split.laws names {el!r}, which is not in core_split.elements '
                f'{instance.elements}'
            )
        if not isinstance(name, str) or not name:
            raise ValueError(f'core_split.laws[{el!r}] must be a law name, got {name!r}')


def _law_file(instance, attribute, value):
    """Refuse a law file path that is not text."""
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f'core_split.law_file must be a path or "none", got {value!r}')


@define
class CoreSplit:
    """Split of the bulk volatile inventory between core and mantle at core formation.

    With ``enabled``, the element budgets of ``planet.elements`` are the bulk of the
    planet. CALLIOPE ``split_core_mantle`` puts the metal share of each element of
    ``elements`` into the core, which then holds it for the whole run; the rest is the
    budget of the mantle and atmosphere. The metal equilibrates with the silicate in one
    stage at (``P_eq``, ``T_eq``, ``dIW``). The structure solve uses the PALEOS iron EOS
    of the core as typed in ``interior_struct.zalmoxis.core_eos``.

    Attributes
    ----------
    enabled: bool
        Split the bulk inventory at the start of the run.
    elements: list[str]
        Elements split between core and mantle, a subset of H, C, N and S.
    P_eq: float
        Pressure of the metal-silicate equilibrium [GPa].
    T_eq: float
        Temperature of the metal-silicate equilibrium [K].
    dIW: float
        Oxygen fugacity of the metal-silicate equilibrium relative to the iron-wustite
        buffer [log10 units].
    laws: dict[str, str]
        Partition law of an element by its registered CALLIOPE name; an element not
        listed takes the CALLIOPE default law.
    law_file: str or None
        Partition table (CALLIOPE TOML) whose laws replace the default law of each split
        element it holds; ``laws`` takes precedence; "none" for the packaged laws only.
    """

    enabled: bool = field(default=False, validator=_boolean)
    elements: list = field(factory=lambda: list(SPLIT_ELEMENTS), validator=_elements)
    P_eq: float = field(default=60.0, validator=_positive)
    T_eq: float = field(default=4000.0, validator=_positive)
    dIW: float = field(default=-1.0, validator=_real)
    laws: dict = field(factory=dict, validator=_laws)
    law_file: str | None = field(default='none', converter=none_if_none, validator=_law_file)
