"""Check that a run with the equilibrium melting curve of the mantle reads no other curve.

The structure solve, the melt model, the rheology and the pressure-entropy tables each get the
curve in their own way. The published liquidus, which is the default of all of them, lies up to
942 K above the equilibrium curve, so one module that still reads it changes the melt fraction
without an error. The check compares each of them with the function of the curve in Zalmoxis.
"""

from __future__ import annotations

import logging

import numpy as np

from proteus.config import Config
from proteus.interior_struct.table_options import (
    AS_IN_FILE,
    MANTLE_MELTING_CURVE,
    selected_value,
)

log = logging.getLogger('fwl.' + __name__)

# Pressures of the mantle of 1 Earth mass, away from the joints at 21.64 and 150 GPa [Pa]
TABLE_PRESSURES = np.array([5.0e9, 25.0e9, 60.0e9, 135.0e9])
JOINTS = np.array([21.6e9, 21.7e9, 149.0e9, 151.0e9])  # both sides of the 2 joints [Pa]
CURVE_TOLERANCE = 0.01  # difference of a function from the curve [K]
TABLE_TOLERANCE = 5.0  # difference of the P-S tables from the curve [K]


def _compare(place: str, P, found, expected, tolerance: float) -> None:
    """Raise RuntimeError when ``found`` differs from ``expected`` [K] at a pressure ``P`` [Pa]."""
    off = np.abs(np.asarray(found, float) - expected)
    if (off <= tolerance).all():  # False for NaN
        return
    i = np.argmax(off)  # NaN counts as the largest
    raise RuntimeError(
        f'{place} does not follow the melting curve of the run at {P[i] / 1e9:.1f} GPa: '
        f'{np.asarray(found, float)[i]:.3f} K, not {expected[i]:.3f} K '
        "(interior_struct.zalmoxis.mantle_melting_curve = 'equilibrium')"
    )


def check_melting_curve(config: Config, eos_dir: str | None = None) -> None:
    """Raise RuntimeError when the process, a module or a table has another curve than the run.

    With the default curve it compares only the process with the config.

    Parameters
    ----------
    config : Config
        Model configuration.
    eos_dir : str, optional
        Folder with a complete set of pressure-entropy tables. At the first pressure of the
        tables above each of ``TABLE_PRESSURES``, the melt table at the liquidus entropy must
        have the temperature of the curve within ``TABLE_TOLERANCE``. The solidus is not compared,
        because a resumed run keeps the ``mushy_zone_factor`` of its tables. None for a run
        without these tables.
    """
    asked = config.interior_struct.zalmoxis.mantle_melting_curve
    if (held := selected_value(MANTLE_MELTING_CURVE)) != asked:
        raise RuntimeError(
            f'interior_struct.zalmoxis.mantle_melting_curve = {asked!r}, but Zalmoxis has {held!r}'
        )
    if held == AS_IN_FILE:
        return
    from zalmoxis.melting_curves import equilibrium_liquidus

    from proteus.interior_energetics import adiabat, common, rheology_prf
    from proteus.interior_struct import zalmoxis

    P = np.concatenate([TABLE_PRESSURES, JOINTS])
    liquidus, ratio = equilibrium_liquidus(P), config.interior_struct.zalmoxis.mushy_zone_factor
    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    curves = zalmoxis.load_zalmoxis_solidus_liquidus_functions(mantle_eos, config)
    if curves is None:
        raise RuntimeError('The structure has no melting curve of the mantle')
    for place, (solidus_of, liquidus_of) in (
        ('The structure', curves),
        ('The melt model', adiabat.load_melting_curves(config)),
    ):
        _compare(place, P, liquidus_of(P), liquidus, CURVE_TOLERANCE)
        _compare(f'{place} (solidus)', P, solidus_of(P), ratio * liquidus, CURVE_TOLERANCE)
    _compare('The rheology', P, rheology_prf.liquidus_temperature(P), liquidus, CURVE_TOLERANCE)

    if eos_dir is not None:
        eos = common._load_entropy_eos(eos_dir)
        nodes = eos.domain.melt.P  # between them the interpolation adds its own error
        P = nodes[np.searchsorted(nodes, TABLE_PRESSURES)]
        found = eos.temperature(P, eos.liquidus_entropy(P))
        place = f'The liquidus of the tables in {eos_dir}'
        _compare(place, P, found, equilibrium_liquidus(P), TABLE_TOLERANCE)
    log.info(
        'The structure, the melt model, the rheology%s follow the equilibrium melting curve',
        ' and the P-S tables' if eos_dir else '',
    )
