"""Warnings for a held fO2 that leaves its range of validity.

Both checks read the helpfile after a row is appended and change nothing.

- With ``planet.fO2_source = 'user_constant'`` or ``'from_mantle_redox'``, CALLIOPE and
  atmodeller derive the oxygen inventory from the fO2, and the Zalmoxis structure target
  does not keep it (``_structure_target_masses``): oxygen outside the structure leaves the
  mantle mass of the next structure solve. A rise of ``O_kg_total`` since the first finite row above
  ``O_RISE_WARN_FRAC`` of the mantle mass of that row warns once per crossing, when the
  structure is solved again during the run (``zalmoxis.update_interval > 0``, or an impact),
  with ``zalmoxis.dry_mantle = true`` only. The baseline structure solve of a start other than
  ``liquidus_super`` runs at the first evolution step and takes the rise since the first row
  (1.2e-6 of the mantle mass in a 1 M_E adiabatic start). Outside the guard: a wet mantle,
  oxygen derived before the first row and absent from its structure
  (``zalmoxis.equilibrate_init = false``), and oxygen that escape removes and the held fO2
  derives again, which leaves ``O_kg_total`` unchanged while ``M_volatile_change`` takes it
  from the structure.
- The buffer ``outgas.iw_buffer`` is evaluated at ``max(T_magma, outgas.T_floor)``. Among the
  rows whose step ran an outgassing solve (``outgas_called``), the first row below and the
  first row above its temperature range (``BUFFER_T_RANGE_K``) each warn once per run. The
  input configurations start above 3000 K, so the warning on the hot side is expected at the
  first outgassing step of most runs. O'Neill & Eggins (2002) give no range: ``oneill`` warns
  once, on the first row with an outgassing solve.
- With ``sastre27`` and ``hirschmann``, the atmodeller solve under ``user_constant`` below
  1000 K uses atmodeller's own buffer, built on the Fe-"FeO" data of O'Neill & Pownceby (1993,
  Contrib Mineral Petrol 114, 296) over 833-1184 K: from 833 to 1000 K only the reported
  ``fO2_shift_IW_derived`` is relative to an extrapolated buffer, below 833 K the fO2 of the
  solve too.

Each decision reads the rows of the helpfile only, so a run resumed from a written row warns
on the rows after it as an uninterrupted run. A warning first given on a row that was not
written, or in a helpfile without ``outgas_called`` (read as no call), can repeat once.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from proteus.config._outgas import H21_BUFFERS
from proteus.escape.common import mass_threshold

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Fraction of the mantle mass; the oxygen rise of an 8.6 M_E IW+2 case stays within 6e-5.
O_RISE_WARN_FRAC = 1e-3
# Temperature range [K] of each outgas.iw_buffer with a stated one, and its source: Hirschmann
# (2021) Sect. 5; Fischer et al. (2011) Table S2, with the text on p. 501 on solid B1 FeO.
_H21_RANGE = (1000.0, 3000.0, 'Hirschmann (2021, GCA 313, 74)')
BUFFER_T_RANGE_K = {
    **dict.fromkeys(H21_BUFFERS, _H21_RANGE),
    'fischer': (
        1000.0,
        2500.0,
        'Fischer et al. (2011, EPSL 304, 496), Table S2, for solid FeO',
    ),
}


def _column(col: pd.Series | None, n: int) -> np.ndarray:
    """``hf_all.get(name)`` as ``n`` floats, NaN where absent, not numeric or not finite."""
    if col is None:
        return np.full(n, np.nan)
    v = pd.to_numeric(col, errors='coerce').to_numpy(float)
    return np.where(np.isfinite(v), v, np.nan)


def _check_oxygen(config: Config, hf_all: pd.DataFrame) -> None:
    """Warn when the derived O crosses ``O_RISE_WARN_FRAC`` of the baseline-row mantle mass."""
    from proteus.outgas.wrapper import outgassing_derives_o_kg_total

    struct = config.interior_struct
    if struct.module != 'zalmoxis' or not struct.zalmoxis.dry_mantle:
        return
    if not outgassing_derives_o_kg_total(config):
        return
    if not (struct.zalmoxis.update_interval > 0 or config.accretion.module):
        return
    o, mantle = (
        _column(hf_all.get('O_kg_total'), len(hf_all)),
        _column(hf_all.get('M_mantle'), len(hf_all)),
    )
    base = np.isfinite(o).argmax()
    with np.errstate(all='ignore'):
        rise = (o - o[base]) / (mantle[base] if mantle[base] > 0 else np.nan)
        moved = rise[-1] * mantle[base]
    before = rise[:-1][np.isfinite(rise[:-1])]
    if not rise[-1] > O_RISE_WARN_FRAC or (before.size and before[-1] > O_RISE_WARN_FRAC):
        return
    if config.planet.fO2_source == 'from_mantle_redox':
        shift = _column(hf_all.get('fO2_shift_IW_mantle'), len(hf_all))
        shift = shift[np.isfinite(shift)]
        shown = '%+.2f' % shift[-1] if shift.size else 'unknown'
        source = 'last finite fO2_shift_IW_mantle = %s of the melt redox state' % shown
    else:
        source = 'outgas.fO2_shift_IW = %+.2f' % config.outgas.fO2_shift_IW
    log.warning(
        'Oxygen derived from the held fO2 (%s) rose by %.3e kg since '
        'the first finite row, %.2f %% of the mantle mass of that row (%.3e kg); with '
        'interior_struct.zalmoxis.dry_mantle = true all of it is outside the structure mass, '
        'and the mantle loses that mass at the next structure solve.',
        source,
        moved,
        100.0 * rise[-1],
        mantle[base],
    )


def _check_buffer(config: Config, hf_all: pd.DataFrame) -> None:
    """Warn on the first outgassed row below and the first above the buffer's temperature range,
    and on the first row whose O seed was made outside the data of its buffer. A buffer
    without a stated range warns on the first outgassed row."""
    module, buffer = config.outgas.module, config.outgas.iw_buffer
    if module not in ('calliope', 'atmodeller'):
        return
    called = _column(hf_all.get('outgas_called'), len(hf_all)) > 0
    if buffer == 'oneill':
        if called[-1] and not called[:-1].any():
            log.warning(
                "outgas.iw_buffer = 'oneill' is O'Neill & Eggins (2002, Chem. Geol. 186, 151), "
                'Table 6, for liquid FeO, which states no temperature range: no later warning '
                'says where the fO2 rests on an extrapolated buffer.'
            )
        return
    lo, hi, citation = BUFFER_T_RANGE_K[buffer]
    own_buffer = module == 'atmodeller' and buffer in H21_BUFFERS
    seed = _column(hf_all.get('T_O_seed'), len(hf_all))  # 0 without a seed
    seed_lo = 833.0 if own_buffer else lo  # a colder seed uses atmodeller's own buffer
    outside = (seed > 0.0) & ((seed < seed_lo) | (seed > hi))
    if outside[-1] and not outside[:-1].any():
        log.warning(
            'The O seed is made at %.10g K, outside %.0f-%.0f K: the O budget of the run rests '
            'on an extrapolated IW buffer.',
            seed[-1],
            seed_lo,
            hi,
        )
    T = np.maximum(_column(hf_all.get('T_magma'), len(hf_all)), config.outgas.T_floor)
    T = np.where(called, T, np.nan)
    source = config.planet.fO2_source
    own_below = own_buffer and source == 'user_constant'
    derived = 'the reported fO2_shift_IW_derived is relative to an extrapolated buffer'
    for outside, cold in ((T < lo, True), (T > hi, False)):
        if outside[-1] and not outside[:-1].any():
            subject, effect = f'IW buffer of {module}', 'its fO2 there is an extrapolation'
            if source == 'from_O_budget':
                effect = derived
            if cold and own_below:  # the solve holds atmodeller's own buffer, data from 833 K
                subject = 'CALLIOPE IW buffer of fO2_shift_IW_derived'
                effect = derived + (
                    '; below 833 K the fO2 of the solve also rests on an extrapolated buffer, '
                    "atmodeller's own after the 833-1184 K data of O'Neill & Pownceby (1993, "
                    'Contrib Mineral Petrol 114, 296)'
                )
            log.warning(
                'The %s is evaluated at %.1f K, outside the calibrated temperature range '
                '%.0f-%.0f K of %s; %s. This warning is given once per run.',
                subject,
                T[-1],
                lo,
                hi,
                citation,
                effect,
            )


def summarise_trace_oxygen(config: Config, hf_all: pd.DataFrame) -> None:
    """Warn once at the end of a run whose O budget fell to a trace constraint.

    Under :func:`proteus.outgas.common.o_is_trace_constraint` a row with an outgassing
    solve and ``O_kg_total`` at or below the mass threshold of that solve
    (:func:`proteus.escape.common.mass_threshold` with the ``M_atm`` of the row before) has its
    fO2 set by the volatile O alone. The warning gives the time of the first such row, their
    number and the lowest ``fO2_shift_IW_derived``, so a grid summary shows which runs ran on
    trace O. It reads the whole ``O_kg_total``; with trapped or held condensed O the solve sees
    less, and its trace rows start earlier than the warning says.
    """
    from proteus.outgas.common import o_is_trace_constraint

    if len(hf_all) == 0 or not o_is_trace_constraint(config):
        return
    n = len(hf_all)
    o = _column(hf_all.get('O_kg_total'), n)
    planet = hf_all.reindex(columns=['R_int', 'gravity', 'M_atm'])
    planet['M_atm'] = planet['M_atm'].shift(fill_value=0.0)  # the gas a solve starts from
    limit = np.array([mass_threshold(config, row) for row in planet.to_dict('records')])
    trace = (o <= limit) & (_column(hf_all.get('outgas_called'), n) > 0)
    if not trace.any():
        return
    diw = _column(hf_all.get('fO2_shift_IW_derived'), n)[trace]
    lowest = '%+.2f' % np.nanmin(diw) if np.isfinite(diw).any() else 'unknown'
    log.warning(
        'O_kg_total was at or below the mass threshold on %d solved rows from t = %.6e yr: '
        'fO2 there follows the volatile O alone, down to IW%s.',
        int(trace.sum()),
        float(_column(hf_all.get('Time'), n)[trace][0]),
        lowest,
    )


def check_fo2_warnings(config: Config, hf_all: pd.DataFrame) -> None:
    """Log the oxygen and buffer warnings due at the last row of ``hf_all``."""
    if len(hf_all) == 0:
        return
    _check_oxygen(config, hf_all)
    _check_buffer(config, hf_all)
