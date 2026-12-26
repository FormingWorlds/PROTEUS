"""Properties of the O that sulfide and nitride set free, on random planets with the real CALLIOPE.

Module under test: ``proteus.outgas.melt_oxygen`` with the start mode, the trapping, the escape
and the outgassing step. Every row that a run accepts closes the O budget by a count of the atoms
that uses no O column; a planet without a state stops with its cause.
"""

from __future__ import annotations

import logging
import tempfile

import pytest

pytest.importorskip('calliope')
pytest.importorskip('hypothesis')

from hypothesis import event, example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from ._melt_oxygen_path import PLANETS, Planet  # noqa: E402
from ._silicate_atoms import WEIGHT, nitride_kg, oxygen_of, silicate_oxygen  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

# CALLIOPE rounds the molar mass of SO2 apart from the sum of its atoms by 1.3e-4
SPECIES_REL = 2e-4
LAWS = ('none', 'sulfide', 'sulfide_nitride')
_PPMW = st.floats(0.0, 4.0).map(lambda x: 10.0**x)  # 1 to 10,000 ppmw of the mantle
_INPUTS = st.fixed_dictionaries(
    {
        'planet_mass': st.floats(0.3, 8.0),
        'core_frac': st.floats(0.1, 0.7),
        'dIW': st.floats(-6.0, 6.0),
        **{f'{e}_ppmw': _PPMW for e in 'HCNS'},
    }
)
_PHI = st.one_of(st.just(0.0), st.just(1.0), st.floats(0.0, 1.0))
_STEPS = st.lists(st.tuples(_PHI, st.floats(0.0, 0.2)), min_size=1, max_size=4)


def _check(planet):
    """Assert the O count, the budget and the signs in the newest row of ``planet``."""
    from proteus.outgas.melt_oxygen import assert_silicate_oxygen, oxygen_budget

    row, first = planet.rows[-1], planet.rows[0]
    assert_silicate_oxygen(planet.config, row)
    sulfide = row['S2_kg_liquid'] if planet.law != 'none' else 0.0
    nitride = nitride_kg(row) if planet.law == 'sulfide_nitride' else 0.0
    if planet.config.outgas.trap_mode != 'layers':  # there the melt of the solve is the ocean
        given = row['O_kg_from_silicate'] - row['O_kg_from_silicate_trapped']
        count = WEIGHT['O'] * silicate_oxygen(sulfide, nitride)
        size = row['O_kg_from_silicate'] + row['O_kg_total']
        assert given == pytest.approx(count, rel=1e-8, abs=1e-9 * size + 1.0)
    moved = oxygen_budget(row) - oxygen_budget(first) + sum(planet.escaped)
    size = first['O_kg_total'] + first['O_kg_from_silicate']
    assert abs(moved) <= 1e-9 * size
    held = WEIGHT['O'] * sum(oxygen_of(row, part) for part in ('atm', 'liquid', 'trapped'))
    assert row['O_kg_total'] == pytest.approx(held, rel=SPECIES_REL, abs=1e-6 * size)
    assert 0.0 <= row['O_kg_from_silicate_trapped'] <= row['O_kg_from_silicate'] * (1.0 + 1e-12)
    assert 0.0 <= row['N_kg_nitride'] <= row['N2_kg_liquid'] * (1.0 + 1e-9)
    if planet.law == 'none':
        assert row['O_kg_from_silicate'] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('trap_mode', ['none', 'front', 'layers'])
@settings(max_examples=25, deadline=None, derandomize=True)
@given(inputs=_INPUTS, law=st.sampled_from(LAWS), steps=_STEPS)
@example(PLANETS['c05'], 'sulfide_nitride', [(0.3, 0.1), (0.05, 0.1), (0.0, 0.0)])
@example(PLANETS['g8_a'], 'sulfide', [(0.3, 0.2), (0.0, 0.2), (1.0, 0.0)])
def test_a_random_planet_keeps_its_oxygen_or_stops_with_the_cause(
    trap_mode, inputs, law, steps
):
    """Any planet, setting, path of melt fractions and loss of gas: each row that comes back closes
    the O budget and counts 1 O per S and 1.5 O per nitride N; otherwise the run stops."""
    planet = Planet(inputs, tempfile.gettempdir(), law, trap_mode)
    _check(planet)
    for phi, lost in steps:
        try:
            planet.step(phi, 1600.0 + 1200.0 * phi, lost)
        except RuntimeError as err:
            cause = 'lacks' if 'kg of O' in str(err) else 'no solution'
            event(f'stop: {cause}')
            assert cause == 'lacks' or 'Could not find solution' in str(err), err
            assert law != 'none' or cause != 'lacks'
            return
        _check(planet)
    event('all steps')


def test_an_overfull_melt_marks_each_row_and_warns_once(tmp_path, monkeypatch, caplog):
    """1 wt% S and N in the mantle of c05 are more than a small melt holds: the rows below 30 %
    melt have the mark and the 2 contents above a limit, and the log names S once."""
    from calliope import solve

    monkeypatch.setattr(solve, '_OVERFULL_WARNED', set())
    planet = Planet(PLANETS['c05'], tmp_path)
    with caplog.at_level(logging.WARNING, logger='fwl.calliope.solve'):
        marks = [planet.step(phi, 1600.0 + 1200.0 * phi) for phi in (0.8, 0.1, 0.05, 0.02)]
    for row in marks:
        above = [row[f'{e}_ppmw_melt'] > row[f'{e}_ppmw_limit'] > 0.0 for e in 'SN']
        assert row['melt_overfull'] == float(any(above))
        melt = row['M_mantle'] * row['Phi_global']
        assert row['S_ppmw_melt'] == pytest.approx(1e6 * row['S2_kg_liquid'] / melt, rel=1e-9)
    assert [row['melt_overfull'] for row in marks][::3] == [0.0, 1.0]
    lines = [r.getMessage() for r in caplog.records if 'melt_overfull' in r.getMessage()]
    assert len([line for line in lines if '% S at' in line]) <= 1 and 1 <= len(lines) <= 2


@settings(max_examples=200, deadline=None)
@given(
    st.one_of(
        st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=20),
        st.sampled_from(('None', 'NONE', ' none', 'sulfide_nitride ', 'nitride', 'sulphide')),
        st.lists(st.sampled_from(LAWS), max_size=2),
    )
)  # fmt: skip
def test_the_setting_takes_its_3_names_and_nothing_else(value):
    """The names are exact strings; a TOML number, boolean or list is refused."""
    from proteus.config._outgas import Calliope

    if isinstance(value, str) and value in LAWS:
        assert Calliope(melt_oxygen=value).melt_oxygen == value
        return
    with pytest.raises((ValueError, TypeError), match='melt_oxygen'):
        Calliope(melt_oxygen=value)
