"""Unit tests for ``proteus.outgas.fo2_warnings``.

The warnings read the helpfile and never change it. Oxygen derived from a held fO2 leaves the
Zalmoxis structure mass; a rise of it above ``O_RISE_WARN_FRAC`` of the mantle since the first
finite row warns once per crossing. The IW buffer evaluated outside its calibrated temperature
range warns once per run on each side of the range.

Invariants tested:
  - the oxygen warning fires iff the rise crosses the threshold from below, on either side of it
  - the column the warning reads is the one the structure target removes
  - the buffer warning fires once per side, on the first row outside the range that ran an outgassing call
  - a run resumed from its helpfile warns as an uninterrupted one
  - non-finite or non-positive inputs never raise and never warn

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip('hypothesis')

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from proteus.outgas.fo2_warnings import (
    O_RISE_WARN_FRAC,
    check_fo2_warnings,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LOGGER = 'fwl.proteus.outgas.fo2_warnings'
O_MSG = 'Oxygen derived from the held fO2'
T_MSG = 'outside the calibrated temperature range'
M_MANTLE = 3.46e25  # kg, mantle of an 8.6 M_E planet
O0 = 1.6e23  # kg, derived O at the first row
QUICK = Path(__file__).parents[2] / 'input' / 'minimal_quick.toml'


def _config(
    module='calliope',
    source='user_constant',
    struct='zalmoxis',
    dry=True,
    T_floor=700.0,
    update=1e9,
    accretion=None,
    buffer='sastre27',
):
    return SimpleNamespace(
        outgas=SimpleNamespace(
            module=module,
            T_floor=T_floor,
            fO2_shift_IW=2.0,
            iw_buffer=buffer,
            mass_thresh=1e16,
        ),
        planet=SimpleNamespace(fO2_source=source),
        accretion=SimpleNamespace(module=accretion),
        interior_struct=SimpleNamespace(
            module=struct,
            zalmoxis=None
            if update is None
            else SimpleNamespace(dry_mantle=dry, update_interval=update),
        ),
        params=SimpleNamespace(
            stop=SimpleNamespace(escape=SimpleNamespace(enabled=True, p_stop=1.0e-3))
        ),
    )


def _rows(rises, T=2500.0, O_atm=None, o0=O0, mantle=M_MANTLE, called=None):
    """Helpfile with O_kg_total = o0 + rise * mantle per row, the given T_magma and outgas_called."""
    T = [T] * len(rises) if not isinstance(T, list) else T
    return pd.DataFrame(
        {
            'Time': [float(i) for i in range(len(rises))],
            'O_kg_total': [o0 + r * mantle for r in rises],
            'O_kg_atm': O_atm if O_atm is not None else [1e22] * len(rises),
            'M_mantle': [mantle] * len(rises),
            'T_magma': T,
            'outgas_called': called if called is not None else [1.0] * len(rises),
        }
    )


def _run(config, hf_all, caplog, start=1):
    """Call the check after each appended row from row ``start``, as the main loop does."""
    caplog.clear()
    with caplog.at_level('WARNING', logger=LOGGER):
        for k in range(start, len(hf_all) + 1):
            check_fo2_warnings(config, hf_all.iloc[:k])
    return caplog.text.count(O_MSG), caplog.text.count(T_MSG)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('last', 'n'),
    [(1.01 * O_RISE_WARN_FRAC, 1), (0.99 * O_RISE_WARN_FRAC, 0)],
    ids=['just_above', 'just_below'],
)
def test_oxygen_warning_fires_only_above_the_threshold(caplog, last, n):
    """The rise warns strictly above O_RISE_WARN_FRAC of the mantle, on both sides of it."""
    assert O_RISE_WARN_FRAC == pytest.approx(1e-3, rel=0)
    n_o, n_t = _run(_config(), _rows([0.0, 0.5 * O_RISE_WARN_FRAC, last]), caplog)
    assert n_o == n
    assert n_t == 0


@pytest.mark.physics_invariant
def test_oxygen_threshold_is_strict_at_the_exact_value(caplog):
    """A rise of exactly 1e-3 is quiet; a row above it after a row at it warns."""
    exact = _rows(
        [0.0, 0.001], o0=0.0, mantle=1000.0
    )  # O = 1.0 kg; 1.0 / 1000.0 is 1e-3 exactly
    assert exact['O_kg_total'].iloc[1] == pytest.approx(1.0, rel=0, abs=0)
    assert exact['O_kg_total'].iloc[1] / 1000.0 == O_RISE_WARN_FRAC
    assert _run(_config(), exact, caplog)[0] == 0
    assert _run(_config(), _rows([0.0, 0.001, 0.002], o0=0.0, mantle=1000.0), caplog)[0] == 1


@pytest.mark.physics_invariant
def test_oxygen_warning_once_per_crossing(caplog):
    """Rows above warn once; a fall below and a new rise warn again."""
    f = O_RISE_WARN_FRAC
    n_o, n_t = _run(_config(), _rows([0.0, 2 * f, 3 * f, 4 * f, 0.5 * f, 2 * f, 5 * f]), caplog)
    assert n_o == 2
    assert n_t == 0


@pytest.mark.physics_invariant
def test_oxygen_warning_names_values_and_the_mass_outside_the_structure(caplog):
    """The message gives the O_kg_total rise, its fraction of the mantle and the mass outside the structure."""
    assert _run(_config(), _rows([0.0, 0.02]), caplog)[0] == 1
    assert f'rose by {0.02 * M_MANTLE:.3e} kg' in caplog.text
    assert f'2.00 % of the mantle mass of that row ({M_MANTLE:.3e} kg)' in caplog.text
    assert 'outgas.fO2_shift_IW = +2.00' in caplog.text
    assert (
        'dry_mantle = true all of it is outside the structure mass, and the mantle loses'
        in caplog.text
    )


@pytest.mark.physics_invariant
def test_oxygen_warning_names_the_offset_of_the_melt_redox_source(caplog):
    """Under from_mantle_redox the held fO2 is the offset of the melt redox state in the
    last row (IW-1.50 here), not outgas.fO2_shift_IW (+2.00 in the config): the warning
    names that offset and its column, and the config value nowhere."""
    rows = _rows([0.0, 0.02])
    rows['fO2_shift_IW_mantle'] = [-0.75, -1.5]
    assert _run(_config(source='from_mantle_redox'), rows, caplog)[0] == 1
    assert 'fO2_shift_IW_mantle = -1.50' in caplog.text
    assert 'fO2_shift_IW = +2.00' not in caplog.text
    assert f'rose by {0.02 * M_MANTLE:.3e} kg' in caplog.text
    caplog.clear()
    assert _run(_config(), rows, caplog)[0] == 1
    assert 'outgas.fO2_shift_IW = +2.00' in caplog.text
    assert 'fO2_shift_IW_mantle' not in caplog.text


@pytest.mark.parametrize(
    'offsets, shown',
    [
        ([-0.75, float('nan')], '-0.75'),
        ([float('nan'), float('inf')], 'unknown'),
        (None, 'unknown'),
    ],
    ids=['last-not-finite', 'none-finite', 'column-absent'],
)
def test_oxygen_warning_names_the_last_finite_offset_of_the_melt_redox_source(
    caplog, offsets, shown
):
    """A non-finite offset on the last row gives the last finite one, and a column with no
    finite value gives 'unknown'; the warning never prints nan or inf."""
    rows = _rows([0.0, 0.02])
    if offsets is not None:
        rows['fO2_shift_IW_mantle'] = offsets
    assert _run(_config(source='from_mantle_redox'), rows, caplog)[0] == 1
    assert f'last finite fO2_shift_IW_mantle = {shown}' in caplog.text
    assert 'nan' not in caplog.text and 'inf' not in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'config',
    [
        _config(source='from_O_budget'),
        _config(module='dummy'),
        _config(struct='spider'),
        _config(update=0.0),
        _config(struct='spider', update=None),
    ],
    ids=[
        'o_budget_sets_fo2',
        'dummy_outgassing',
        'spider_structure',
        'structure_never_resolved',
        'no_zalmoxis_settings',
    ],
)
def test_no_oxygen_warning_when_no_derived_o_leaves_the_structure(caplog, config):
    """Without a fixed fO2, the Zalmoxis structure or a structure solve in the run, no mass leaves."""
    n_o, n_t = _run(config, _rows([0.0, 0.1, 0.2]), caplog)
    assert n_o == 0
    assert n_t == 0


@pytest.mark.physics_invariant
def test_an_impact_resolves_the_structure_without_update_interval(caplog):
    """With update_interval 0 an accretion module still re-solves the structure, so the rise warns."""
    assert _run(_config(update=0.0, accretion='dummy'), _rows([0.0, 0.01]), caplog)[0] == 1
    assert _run(_config(update=0.0, accretion=None), _rows([0.0, 0.01]), caplog)[0] == 0


@pytest.mark.physics_invariant
def test_wet_mantle_gives_no_oxygen_warning(caplog):
    """With dry_mantle off the guard does not apply, for a rise of O_kg_total and of O_kg_atm."""
    rows = _rows([0.0, 0.02], O_atm=[1e22, 1e22 + 0.02 * M_MANTLE])
    assert _run(_config(dry=False), rows, caplog)[0] == 0
    assert _run(_config(dry=True), rows, caplog)[0] == 1


@pytest.mark.physics_invariant
def test_rise_is_relative_to_the_mantle_mass_of_the_baseline_row(caplog):
    """An impact that doubles the mantle does not hide a rise above the threshold of the first row,
    and a mantle that halves does not raise one below it."""
    f = O_RISE_WARN_FRAC
    grown = _rows([0.0, 1.5 * f])
    grown.loc[1, 'M_mantle'] = 2 * M_MANTLE
    assert _run(_config(update=0.0, accretion='dummy'), grown, caplog)[0] == 1
    assert f'rose by {1.5 * f * M_MANTLE:.3e} kg' in caplog.text
    assert f'0.15 % of the mantle mass of that row ({M_MANTLE:.3e} kg)' in caplog.text
    shrunk = _rows([0.0, 0.75 * f])
    shrunk.loc[1, 'M_mantle'] = 0.5 * M_MANTLE
    assert _run(_config(update=0.0, accretion='dummy'), shrunk, caplog)[0] == 0


@pytest.mark.physics_invariant
def test_the_warned_column_is_the_one_the_structure_target_removes():
    """Mass added to O_kg_total leaves the dry structure target; mass in O_kg_atm alone does not."""
    from proteus.config import read_config_object
    from proteus.interior_struct.zalmoxis import _structure_target_masses

    config = read_config_object(QUICK)
    config.planet.fO2_source = 'user_constant'
    config.interior_struct.zalmoxis.dry_mantle = True
    col, other = 'O_kg_total', 'O_kg_atm'
    row = {'O_kg_total': 2e21, 'O_kg_atm': 1e21, 'H_kg_total': 3e20, 'H_kg_atm': 2e20}
    dm = 7e20
    base = _structure_target_masses(config, row)
    moved = _structure_target_masses(config, {**row, col: row[col] + dm})
    assert moved[1] - base[1] == pytest.approx(dm, rel=1e-12)
    assert moved[2] == base[2]  # the kept part holds no O
    assert _structure_target_masses(config, {**row, other: row[other] + 0.5 * dm})[1] == base[1]


@pytest.mark.physics_invariant
def test_real_config_reaches_both_warnings(caplog):
    """A config loaded from input/ has every setting the checks read, and both warnings fire."""
    from proteus.config import read_config_object

    config = read_config_object(QUICK)
    config.planet.fO2_source = 'user_constant'
    config.interior_struct.zalmoxis.update_interval = 1e9
    n_o, n_t = _run(config, _rows([0.0, 0.01], T=[2000.0, 3500.0]), caplog)
    assert (n_o, n_t) == (1, 1)
    assert 'calliope is evaluated at 3500.0 K' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resume_at', [2, 3, 5])
def test_resumed_run_warns_as_an_uninterrupted_run(caplog, resume_at):
    """A process that starts from a stored helpfile emits the warnings of the rows after it."""
    f = O_RISE_WARN_FRAC
    hf = _rows(
        [0.0, 2 * f, 3 * f, 0.5 * f, 0.4 * f, 2 * f], T=[3500.0, 3600, 2500, 2500, 3200, 900]
    )
    full = []
    with caplog.at_level('WARNING', logger=LOGGER):
        for k in range(1, len(hf) + 1):
            caplog.clear()
            check_fo2_warnings(_config(), hf.iloc[:k])
            full.append((caplog.text.count(O_MSG), caplog.text.count(T_MSG)))
    resumed = []
    with caplog.at_level('WARNING', logger=LOGGER):
        for k in range(resume_at + 1, len(hf) + 1):
            caplog.clear()
            check_fo2_warnings(_config(), hf.iloc[:k])
            resumed.append((caplog.text.count(O_MSG), caplog.text.count(T_MSG)))
    assert resumed == full[resume_at:]
    assert sum(o for o, _ in full) == 2
    assert sum(t for _, t in full) == 2


@pytest.mark.physics_invariant
def test_baseline_is_the_first_finite_row_and_a_gap_row_keeps_the_crossing(caplog):
    """A NaN first row does not silence the run; a NaN row between two rows above does not warn
    twice; a NaN, zero or negative mantle mass in the baseline row warns on no row."""
    hf = _rows([0.0, 0.0, 0.02])
    hf.loc[0, 'O_kg_total'] = math.nan
    assert _run(_config(), hf, caplog)[0] == 1
    hf = _rows([0.0, 0.02, 0.02, 0.03])
    hf.loc[2, 'O_kg_total'] = math.nan
    assert _run(_config(), hf, caplog)[0] == 1
    for bad in (math.nan, 0.0, -M_MANTLE):
        hf = _rows([0.0, 0.02])
        hf.loc[0, 'M_mantle'] = bad
        assert _run(_config(), hf, caplog)[0] == 0, bad


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('module', 'T', 'n'),
    [
        ('calliope', 3000.1, 1),
        ('calliope', 3000.0, 0),
        ('calliope', 999.9, 1),
        ('calliope', 1000.0, 0),
        ('atmodeller', 3000.1, 1),
        ('atmodeller', 3000.0, 0),
        ('atmodeller', 999.9, 1),
        ('atmodeller', 1000.0, 0),
    ],
    ids=lambda v: str(v),
)
def test_buffer_warning_at_the_range_edges(caplog, module, T, n):
    """The buffer warns outside 1000-3000 K for both modules; the edges are inside."""
    _, n_t = _run(_config(module=module), _rows([0.0, 0.0], T=[2000.0, T]), caplog)
    assert n_t == n
    if n:
        assert 'Hirschmann (2021, GCA 313, 74)' in caplog.text
        assert f'{max(T, 700.0):.1f} K' in caplog.text
        assert '1000-3000 K' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
@pytest.mark.parametrize(
    ('T', 'n'), [(2500.0, 0), (2500.1, 1), (1000.0, 0), (999.9, 1)], ids=lambda v: str(v)
)
def test_the_fischer_buffer_warns_outside_its_own_range(caplog, module, T, n):
    """fischer is a fit of solid FeO from 1000 to 2500 K (Fischer et al. 2011, Table S2). It
    holds in the atmodeller solve below 1000 K too, so the solve fO2 is the extrapolated one."""
    config = _config(module=module, buffer='fischer')
    assert _run(config, _rows([0.0, 0.0], T=[2000.0, T]), caplog)[1] == n
    assert ('1000-2500 K of Fischer et al. (2011' in caplog.text) is bool(n)
    assert ('Table S2, for solid FeO' in caplog.text) is bool(n)
    assert (f'IW buffer of {module} is evaluated at {T} K' in caplog.text) is bool(n)
    assert (_FIXED in caplog.text) is bool(n)
    assert 'Hirschmann' not in caplog.text and 'Pownceby' not in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
def test_the_oneill_buffer_warns_once_that_it_has_no_range(caplog, module):
    """Table 6 of O'Neill & Eggins (2002) is for liquid FeO and states no temperature range:
    the first outgassed row says so, inside or outside the range of the other buffers, and no
    later row does. The O seed has no range to leave either."""
    rows = _rows([0.0] * 4, T=[2000.0, 2000.0, 800.0, 3500.0], called=[0.0, 1.0, 1.0, 1.0])
    rows = rows.assign(T_O_seed=3500.0)
    config = _config(module=module, buffer='oneill')
    assert _run(config, rows.iloc[:1], caplog)[1] == 0
    assert "O'Neill" not in caplog.text
    assert _run(config, rows, caplog)[1] == 0
    assert caplog.text.count("O'Neill & Eggins (2002, Chem. Geol. 186, 151), Table 6") == 1
    assert 'liquid FeO' in caplog.text and 'no temperature range' in caplog.text
    assert 'The O seed is made' not in caplog.text


@pytest.mark.physics_invariant
def test_buffer_warns_once_per_side_of_the_range(caplog):
    """A hot start, a return inside, a second hot row and a cold row give 2 messages: hot, then cold."""
    _, n_t = _run(
        _config(), _rows([0.0] * 5, T=[3980.0, 4100.0, 2500.0, 3500.0, 800.0]), caplog
    )
    assert n_t == 2
    assert caplog.text.index('3980.0 K') < caplog.text.index('800.0 K')


@pytest.mark.physics_invariant
def test_buffer_warning_counts_only_rows_that_ran_an_outgassing_call(caplog):
    """Rows without an outgassing call are quiet and do not block the first outgassed row outside."""
    hf = _rows([0.0] * 4, T=[2500.0, 900.0, 850.0, 800.0], called=[1.0, 0.0, 0.0, 0.0])
    assert _run(_config(), hf, caplog)[1] == 0
    T = [2500.0, 900.0, 850.0, 3500.0, 3600.0]
    hf = _rows([0.0] * 5, T=T, called=[1.0, 0.0, 1.0, 0.0, 1.0])
    assert _run(_config(), hf, caplog)[1] == 2
    assert '850.0 K' in caplog.text
    assert '3600.0 K' in caplog.text
    hf = _rows([0.0] * 2, T=[2500.0, 900.0]).drop(columns='outgas_called')
    assert _run(_config(), hf, caplog)[1] == 0  # a row of an older run reads as no call


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
def test_the_library_default_does_not_change_the_buffer_warnings(caplog, monkeypatch, module):
    """The solves name their buffer: a CALLIOPE with Fischer (2011) as its default still warns
    for a row and for an O seed at 3500 K."""
    import calliope.oxygen_fugacity as fug

    monkeypatch.setattr(fug, 'DEFAULT_FO2_MODEL', 'fischer')
    rows = _rows([0.0, 0.0], T=[2000.0, 3500.0]).assign(T_O_seed=3500.0)
    assert _run(_config(module=module), rows, caplog)[1] == 1
    assert caplog.text.count('The O seed is made') == 1


_FIXED = 'its fO2 there is an extrapolation'
_OFFSET = 'the reported fO2_shift_IW_derived is relative to an extrapolated buffer'
_OWN = "below 833 K the fO2 of the solve also rests on an extrapolated buffer, atmodeller's own"


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('module', 'source', 'T', 'effect'),
    [
        ('calliope', 'user_constant', 3500.0, _FIXED),
        ('calliope', 'user_constant', 800.0, _FIXED),
        ('calliope', 'from_O_budget', 3500.0, _OFFSET),
        ('calliope', 'from_O_budget', 800.0, _OFFSET),
        ('atmodeller', 'user_constant', 800.0, _OWN),
        ('atmodeller', 'user_constant', 3500.0, _FIXED),
        ('atmodeller', 'from_mantle_redox', 800.0, _FIXED),
        ('atmodeller', 'from_O_budget', 800.0, _OFFSET),
    ],
)
def test_buffer_warning_names_what_the_extrapolation_affects(caplog, module, source, T, effect):
    """A fixed fO2 is itself extrapolated; under from_O_budget only the reported offset is.
    atmodeller under user_constant below 1000 K holds its own buffer, whose O'Neill & Pownceby
    (1993) data start at 833 K: the offset is extrapolated, below 833 K the solve fO2 too."""
    config = _config(module=module, source=source)
    assert _run(config, _rows([0.0, 0.0], T=[2000.0, T]), caplog)[1] == 1
    own = effect == _OWN
    subject = 'CALLIOPE IW buffer of fO2_shift_IW_derived' if own else f'IW buffer of {module}'
    assert f'{subject} is evaluated at {T} K' in caplog.text
    assert effect in caplog.text
    if own:
        assert "O'Neill & Pownceby (1993" in caplog.text and _OFFSET in caplog.text
    assert (_OFFSET if effect == _FIXED else _FIXED) not in caplog.text


@pytest.mark.parametrize(
    ('module', 'T_seed', 'named'),
    [
        ('calliope', 3000.001, '3000.001 K, outside 1000-3000 K'),
        ('calliope', 3000.0, None),
        ('calliope', 999.999, '999.999 K, outside 1000-3000 K'),
        ('atmodeller', 999.0, None),
        ('atmodeller', 832.9, '832.9 K, outside 833-3000 K'),
        ('calliope', 0.0, None),
        ('calliope', float('nan'), None),
    ],
)
@pytest.mark.parametrize('buffer', ['sastre27', 'hirschmann'])
def test_a_seed_outside_its_buffer_data_warns_once_at_the_first_row(
    caplog, module, T_seed, named, buffer
):
    """The O seed warns on its own, whatever the row temperature; below 1000 K atmodeller seeds
    at its own buffer, with data from 833 K. A seed of 0 K or NaN is none."""
    hf = _rows([0.0] * 3, T=2000.0).assign(T_O_seed=T_seed)
    config = _config(module=module, source='from_O_budget', buffer=buffer)
    assert _run(config, hf.iloc[:1], caplog)[1] == 0
    first = [m for m in caplog.messages if 'The O seed is made' in m]
    assert len(first) == (named is not None) and (named is None or named in first[0])
    _run(config, hf, caplog)
    assert [m for m in caplog.messages if 'The O seed is made' in m] == first


@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
@pytest.mark.parametrize('T_seed, n', [(999.9, 1), (1000.0, 0), (2500.0, 0), (2500.1, 1)])
def test_a_fischer_seed_warns_outside_the_range_of_fischer(caplog, module, T_seed, n):
    """With fischer both modules seed at that buffer at every temperature, so the seed warns
    outside 1000-2500 K and the 833 K of atmodeller's own buffer does not count."""
    hf = _rows([0.0, 0.0], T=2000.0).assign(T_O_seed=T_seed)
    config = _config(module=module, source='from_O_budget', buffer='fischer')
    assert _run(config, hf.iloc[:1], caplog)[1] == 0
    _run(config, hf, caplog)
    seeds = [m for m in caplog.messages if 'The O seed is made' in m]
    assert len(seeds) == n
    assert all(f'{T_seed} K, outside 1000-2500 K' in m for m in seeds)


@pytest.mark.physics_invariant
def test_buffer_temperature_is_the_floored_magma_temperature(caplog):
    """Both modules evaluate the buffer at max(T_magma, T_floor): a floor inside the range is quiet."""
    _, n_t = _run(_config(T_floor=1200.0), _rows([0.0, 0.0], T=[500.0, 600.0]), caplog)
    assert n_t == 0
    _, n_t = _run(_config(T_floor=700.0), _rows([0.0, 0.0], T=[500.0, 600.0]), caplog)
    assert n_t == 1
    assert '700.0 K' in caplog.text


@pytest.mark.physics_invariant
def test_empty_helpfile_missing_columns_and_unknown_module_are_quiet(caplog):
    """No rows, rows without the columns, and a module without a buffer range give no warning or error."""
    with caplog.at_level('WARNING', logger=LOGGER):
        check_fo2_warnings(_config(), pd.DataFrame())
        check_fo2_warnings(
            _config(), pd.DataFrame(columns=['T_magma', 'O_kg_total', 'M_mantle'])
        )
        check_fo2_warnings(_config(), pd.DataFrame({'Time': [0.0, 1.0]}))
        check_fo2_warnings(_config(module='lavatmos'), _rows([0.0, 0.0], T=[3500.0, 3600.0]))
    assert caplog.text.count(O_MSG) == 0
    assert caplog.text.count(T_MSG) == 0


_odd = st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.just(0.0), st.just(-1.0))


@pytest.mark.physics_invariant
@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(o_first=_odd, o_last=_odd, m_mantle=_odd, T=_odd)
@example(o_first=0.0, o_last=0.0, m_mantle=M_MANTLE, T=math.inf)
@example(o_first=math.nan, o_last=1e22, m_mantle=-1.0, T=2000.0)
def test_odd_row_values_never_raise_and_warn_only_on_finite_inputs(
    caplog, o_first, o_last, m_mantle, T
):
    """NaN, inf, 0 and negative values never raise; each warning needs finite inputs past its limit."""
    hf = pd.DataFrame(
        {
            'O_kg_total': [o_first, o_last],
            'O_kg_atm': [1e22, 1e22],
            'M_mantle': [M_MANTLE, m_mantle],
            'T_magma': [2000.0, T],
            'outgas_called': [1.0, 1.0],
        }
    )
    caplog.clear()
    with caplog.at_level('WARNING', logger=LOGGER):
        check_fo2_warnings(_config(), hf)  # a log-only check must not raise
    msgs = [r.getMessage() for r in caplog.records]
    base, m_base = (o_first, M_MANTLE) if math.isfinite(o_first) else (o_last, m_mantle)
    finite = all(math.isfinite(v) for v in (o_last, base, m_base))
    rise = (o_last - base) / m_base if finite and m_base > 0 else math.nan
    assert any(O_MSG in m for m in msgs) == (rise > O_RISE_WARN_FRAC)
    T_used = max(T, 700.0)
    assert any(T_MSG in m for m in msgs) == (
        math.isfinite(T) and not 1000.0 <= T_used <= 3000.0
    )


def test_run_outgassing_records_a_solve_that_runs(tmp_path):
    """A solve that runs leaves outgas_called at 1, also when the row arrived at 0."""
    from unittest.mock import MagicMock, patch

    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.constants import gas_list

    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'
    config.interior_struct.zalmoxis.global_miscibility = False
    config.outgas.h2_binodal = False
    config.outgas.fO2_shift_IW = 2.0
    hf_row = {f'{s}_{k}': 0.0 for s in gas_list for k in ('kg_atm', 'vmr', 'bar')}
    hf_row.update(P_surf=0.0, atm_kg_per_mol=0.018, outgas_called=0.0, outgas_converged=0.0)
    with patch('proteus.outgas.calliope.calc_surface_pressures') as solve:
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    solve.assert_called_once()
    assert hf_row['outgas_called'] == pytest.approx(1.0, rel=0, abs=0)
    assert hf_row['outgas_converged'] == 1
    assert hf_row['fO2_shift_IW_derived'] == pytest.approx(2.0, rel=0, abs=0)


@pytest.mark.physics_invariant
def test_resume_from_a_helpfile_without_outgas_called_repeats_the_buffer_warning_once(
    tmp_path, caplog
):
    """An older helpfile reads back with outgas_called zero-filled, so its hot rows read as no call
    and the first hot row after the resume warns once more."""
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ExtendHelpfile,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
    )

    rows = []
    for i, T in enumerate([3500.0, 3600.0, 3700.0]):
        row = ZeroHelpfileRow()
        row.update(
            Time=float(i), T_magma=T, M_mantle=M_MANTLE, O_kg_total=O0, outgas_called=1.0
        )
        rows.append(row)
    hf = CreateHelpfileFromDict(rows[0])
    for row in rows[1:]:
        hf = ExtendHelpfile(hf, row)
    assert _run(_config(), hf, caplog)[1] == 1  # uninterrupted: the first hot row only
    WriteHelpfileToCSV(str(tmp_path), hf.iloc[:2])
    csv = tmp_path / 'runtime_helpfile.csv'
    older = pd.read_csv(csv, sep=r'\s+').drop(columns='outgas_called')
    older.to_csv(csv, sep='\t', index=False)
    stored = ReadHelpfileFromCSV(str(tmp_path))
    assert stored['outgas_called'].tolist() == [0.0, 0.0]
    resumed = ExtendHelpfile(stored, rows[2])
    assert _run(_config(), resumed, caplog, start=3)[1] == 1
    assert 'evaluated at 3700.0 K' in caplog.text


@pytest.mark.physics_invariant
def test_a_skipped_atmodeller_solve_records_no_outgassing_call(caplog):
    """Under from_O_budget with a given O budget (no seed call) and no budget above the
    threshold in the init stage, atmodeller evaluates no buffer, so the row records no call
    and a hot temperature gives no buffer warning."""
    from proteus.config import read_config_object
    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.coupler import ZeroHelpfileRow

    pytest.importorskip('atmodeller')
    config = read_config_object(QUICK)
    object.__setattr__(config.outgas, 'module', 'atmodeller')
    object.__setattr__(config.planet, 'fO2_source', 'from_O_budget')
    object.__setattr__(config.planet.elements, 'O_mode', 'kg')
    row = ZeroHelpfileRow()
    row.update(T_magma=3500.0, outgas_called=1.0)
    run_outgassing({'output': ''}, config, row, initial=True)
    assert math.isnan(row['fO2_shift_IW_derived'])
    assert row['outgas_called'] == 0.0
    hf = pd.DataFrame([{**row, 'T_magma': 2000.0, 'outgas_called': 1.0}, row])
    assert _run(config, hf, caplog)[1] == 0


def test_the_end_of_run_summary_counts_the_solved_trace_rows(caplog):
    """The summary counts solved rows at or below mass_thresh, gives the first time and the
    lowest offset, and stays silent outside the trace rule or without such a row."""
    import pandas as pd

    from proteus.outgas.fo2_warnings import summarise_trace_oxygen

    hf_all = pd.DataFrame(
        {
            'Time': [1.0, 2.0, 3.0, 4.0, 5.0],
            'O_kg_total': [2e16, 9e15, 5e15, 1e15, 8e14],
            'outgas_called': [1.0, 1.0, 0.0, 1.0, 1.0],
            'fO2_shift_IW_derived': [-19.0, -20.2, -99.0, -23.7, -24.1],
        }
    )
    with caplog.at_level('WARNING'):
        summarise_trace_oxygen(_config('atmodeller', 'from_O_budget'), hf_all)
    assert '3 solved rows from t = 2.000000e+00 yr' in caplog.text
    assert 'IW-24.10' in caplog.text
    caplog.clear()
    summarise_trace_oxygen(_config('calliope', 'from_O_budget'), hf_all)
    summarise_trace_oxygen(_config('atmodeller', 'from_O_budget'), hf_all.iloc[:1])
    summarise_trace_oxygen(_config('atmodeller', 'from_O_budget'), hf_all.iloc[:0])
    assert caplog.text == ''
    # 1e18 kg of gas and a stop at 0.001 bar: the threshold is 1e15 kg, so 2 rows count.
    thin = hf_all.assign(M_atm=1.0e18, R_int=6.284777e6, gravity=10.091238)
    with caplog.at_level('WARNING'):
        summarise_trace_oxygen(_config('atmodeller', 'from_O_budget'), thin)
    assert 'mass threshold on 2 solved rows from t = 4.000000e+00 yr' in caplog.text
    # The solve of a row reads the gas of the row before: with 3e18 kg there, only row 2 counts.
    caplog.clear()
    gas = hf_all.assign(M_atm=[3.0e18, 5.0e17] + 3 * [5.0e17], R_int=6.284777e6, gravity=10.09)
    gas['O_kg_total'] = 2.0e15
    with caplog.at_level('WARNING'):
        summarise_trace_oxygen(_config('atmodeller', 'from_O_budget'), gas)
    assert 'mass threshold on 1 solved rows from t = 2.000000e+00 yr' in caplog.text


@pytest.mark.parametrize(
    ('initial', 'stop'), [(True, 'ValueError'), (False, 'OxygenTraceSpent')]
)
def test_an_o_budget_below_the_trace_minimum_stops_by_stage(initial, stop):
    """With H above mass_thresh and 5e5 kg of O, below O_TRACE_MIN_KG, the init stage
    refuses the budget and a later stage takes the trace stop."""
    from proteus.config import read_config_object
    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.coupler import ZeroHelpfileRow

    pytest.importorskip('atmodeller')
    config = read_config_object(QUICK)
    object.__setattr__(config.outgas, 'module', 'atmodeller')
    object.__setattr__(config.planet, 'fO2_source', 'from_O_budget')
    object.__setattr__(config.planet.elements, 'O_mode', 'kg')  # a given budget, no seed
    row = ZeroHelpfileRow()
    row.update(T_magma=3500.0, H_kg_total=1.2e17, O_kg_total=5.0e5)
    with pytest.raises(Exception) as caught:
        run_outgassing({'output': ''}, config, row, initial=initial)
    assert type(caught.value).__name__ == stop
    assert row['O_kg_total'] == pytest.approx(5.0e5, rel=1e-15)
