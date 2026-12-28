"""Unit tests of the silicate oxygen in trapped melt, for both trapping schemes.

Sources under test: ``proteus.outgas.trapping``, ``proteus.outgas.layer_trapping``,
``proteus.outgas.node_record``, ``proteus.outgas.node_record_io`` and
``proteus.outgas.trap_bookkeeping``.

Invariants: trapped melt keeps the O that its own sulfide and nitride set free, 1 O per S and
1.5 O per N; a move between melt and solid leaves the whole ``O_kg_from_silicate`` and the whole
nitride unchanged; a remelt gives back the nitride that went in, not the mean of the solid.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('calliope')
pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas import melt_oxygen  # noqa: E402
from proteus.outgas.compaction import BRANCH_DARCY  # noqa: E402
from proteus.outgas.trap_bookkeeping import TrappingStep, move_nitride  # noqa: E402
from proteus.outgas.trapping import run_trapping, trapped_mass_withheld  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Atoms, not the code: 1 O per S and 3 O per 2 N [kg/kg]
O_PER_S, O_PER_N = 15.999 / 32.06, 1.5 * 15.999 / 14.007
N_NODES, M_NODE = 8, 1.0e23  # mantle of 8 nodes [kg]
M_MANTLE = N_NODES * M_NODE
S_MELT, N_MELT = 4.0e20, 3.0e19  # S and N dissolved in the melt [kg]
F_TL = 0.3  # trapped melt fraction of the front stand-in


def _config(mode, law='sulfide_nitride', mixing=False):
    """Config double with the fields that both trapping schemes read; the melt cannot drain."""
    outgas = SimpleNamespace(
        trap_mode=mode, trap_phi_min=0.01, trap_mush_log10visc=-1.0, trap_mixing=mixing,
        D_const_H2O=0.0017, mass_thresh=1e16, module='calliope',
        calliope=SimpleNamespace(melt_oxygen=law),
    )  # fmt: skip
    interior = SimpleNamespace(
        rfront_loc=0.5, grain_size=1.0e-3, solid_log10visc=20.0,
        melt_viscosity='constant', melt_log10visc=30.0,
        aragog=SimpleNamespace(
            separation_buoyancy='mixture', rheology=SimpleNamespace(enabled=False)
        ),
    )  # fmt: skip
    return SimpleNamespace(outgas=outgas, interior_energetics=interior)


def _interior(x):
    """Aragog-like interior on 8 nodes with the melt fraction ``x``."""
    return SimpleNamespace(
        phi=np.asarray(x, dtype=float), radius=np.linspace(3.5e6, 6.3e6, N_NODES + 1),
        mass=np.full(N_NODES, M_NODE), density=np.full(N_NODES, 4000.0),
        rho_solid_b=np.linspace(4200.0, 3800.0, N_NODES + 1),
        rho_melt_b=np.linspace(3800.0, 3400.0, N_NODES + 1),
        g_b=np.linspace(10.5, 9.8, N_NODES + 1), trap_record=None,
        eddy_diff_b=np.full(N_NODES + 1, 1.0e-3), pres=np.linspace(1.3e11, 1.0e9, N_NODES),
        temp=np.linspace(4000.0, 2000.0, N_NODES), temp_melt=None,
    )  # fmt: skip


def _row(phi, share=0.8, law='sulfide_nitride', time=1.0e4):
    """Row with S and N in the melt alone; ``share`` of the N is nitride."""
    row = {'Time': time, 'M_mantle': M_MANTLE, 'Phi_global': phi, 'gravity': 9.8}
    for species, element, kg in (('S2', 'S', S_MELT), ('N2', 'N', N_MELT)):
        for name in (species, element):
            row |= {f'{name}_kg_liquid': kg, f'{name}_kg_solid': 0.0, f'{name}_kg_atm': 0.0}
            row[f'{name}_kg_total'] = kg
    row |= {'O_kg_total': 5.0e21, 'O_kg_atm': 5.0e21, 'N_kg_nitride': share * N_MELT}
    row['O_kg_from_silicate'] = _atoms(row, law)
    return row


def _atoms(row, law='sulfide_nitride', trapped=False):
    """O [kg] that the S and N of the melt and the solid replaced, counted from their masses."""
    ends = ('_trapped',) if trapped else ('_liquid', '_trapped')
    sulfur = sum(row.get(f'S2_kg{end}', 0.0) for end in ends)
    nitrogen = sum(row.get(f'N_kg_nitride{end.replace("_liquid", "")}', 0.0) for end in ends)
    return O_PER_S * sulfur + (O_PER_N * nitrogen if law == 'sulfide_nitride' else 0.0)


def _chemistry(row, share):
    """Stand-in for a solve: the melt keeps its N and holds the new ``share`` as nitride."""
    row['N_kg_nitride'] = share * row['N2_kg_liquid']
    row['O_kg_from_silicate'] = _atoms(row)


def _step(config, rows, x, interior=None):
    """Append the row after 1 trapping step to the node melt fractions ``x``."""
    row = dict(rows[-1], Time=rows[-1]['Time'] + 1.0e4, Phi_global=float(np.mean(x)))
    if interior is not None:
        interior.phi = np.asarray(x, dtype=float)
    step = run_trapping(config, row, pd.DataFrame(rows), interior)
    rows.append(row)
    return row, step


@pytest.fixture
def front():
    """Front scheme held at the trapped melt fraction ``F_TL``."""

    def held(*_args, **_kwargs):
        return TrappingStep('front', dm_rm=0.0, f_tl=F_TL, melt_mass=0.0, branch=BRANCH_DARCY)

    with patch('proteus.outgas.trapping._drainage_fraction', side_effect=held):
        yield


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', ['sulfide', 'sulfide_nitride'])
def test_buried_melt_keeps_the_silicate_oxygen_of_its_own_sulfur_and_nitrogen(front, law):
    """The melt of a mantle that freezes from 0.6 to 0.4 is buried with 10 % of its S and N. The
    solid then holds 10 % of the nitride and the O of both, and the whole of each stays."""
    rows = [_row(0.6, law=law)]
    row, step = _step(_config('front', law), rows, np.full(N_NODES, 0.4))
    part = F_TL * 0.2 / 0.6
    assert row['S2_kg_trapped'] == pytest.approx(part * S_MELT, rel=1e-12)
    assert row['N_kg_nitride_trapped'] == pytest.approx(part * 0.8 * N_MELT, rel=1e-12)
    assert row['N_kg_nitride'] == pytest.approx((1.0 - part) * 0.8 * N_MELT, rel=1e-12)
    whole = _atoms(rows[0], law)
    assert row['O_kg_from_silicate'] == pytest.approx(whole, rel=1e-15)
    assert row['O_kg_from_silicate_trapped'] == pytest.approx(part * whole, rel=1e-4)
    assert melt_oxygen.melt_silicate_oxygen(row) == pytest.approx(
        (1.0 - part) * whole, rel=1e-4
    )
    # The species sum of the step counts N once: nitride is a part of N2
    assert step.total_trapped == pytest.approx(part * (S_MELT + N_MELT), rel=1e-12)
    # Discrimination: S alone, 1 O per N, or the O of all N of the melt
    if law == 'sulfide_nitride':
        for wrong in (
            O_PER_S * S_MELT,
            O_PER_S * S_MELT + O_PER_N / 1.5 * 0.8 * N_MELT,
            O_PER_S * S_MELT + O_PER_N * N_MELT,
        ):
            assert abs(part * wrong / row['O_kg_from_silicate_trapped'] - 1.0) > 0.03


@pytest.mark.physics_invariant
def test_a_remelt_returns_the_nitride_that_went_in_last(front):
    """The mantle freezes to 0.5 with 80 % of the N as nitride, then the gas turns oxidised and
    it freezes to 0.4 with 20 %. A remelt to 0.5 gives back the second share alone; a scheme that
    keeps the mean share of the solid gives back 60 % more."""
    config, rows = _config('front'), [_row(0.6)]
    first, _ = _step(config, rows, np.full(N_NODES, 0.5))
    held = {k: first[k] for k in ('N_kg_nitride_trapped', 'O_kg_from_silicate_trapped')}
    _chemistry(first, 0.2)
    second, _ = _step(config, rows, np.full(N_NODES, 0.4))
    third, step = _step(config, rows, np.full(N_NODES, 0.5))
    assert step.remelted
    for key, value in held.items():
        assert third[key] == pytest.approx(value, rel=1e-12), key
    returned = second['N_kg_nitride_trapped'] - third['N_kg_nitride_trapped']
    back = second['N2_kg_trapped'] - third['N2_kg_trapped']
    assert returned == pytest.approx(0.2 * back, rel=1e-9)
    mean = second['N_kg_nitride_trapped'] / second['N2_kg_trapped']
    assert mean * back / returned > 1.6
    whole, _ = _step(config, rows, np.ones(N_NODES))
    assert whole['N_kg_nitride_trapped'] == whole['O_kg_from_silicate_trapped'] == 0.0
    assert whole['O_kg_from_silicate'] == pytest.approx(first['O_kg_from_silicate'], rel=1e-12)


@pytest.mark.physics_invariant
def test_the_solve_sees_the_melt_part_alone(front):
    """During a solve the row holds the O of the melt part, so the budget of the solve is the O
    that gas and melt share; after it the trapped part is back on what the solve wrote."""
    rows = [_row(0.6)]
    row, _ = _step(_config('front'), rows, np.full(N_NODES, 0.4))
    row |= {'O_kg_trapped': 1.0e20, 'O_kg_solid': 1.0e20}
    melt, trapped = melt_oxygen.melt_silicate_oxygen(row), row['O_kg_from_silicate_trapped']
    assert trapped > 1e19
    budget = melt_oxygen.oxygen_budget(row)
    with trapped_mass_withheld(row):
        assert row['O_kg_from_silicate'] == pytest.approx(melt, rel=1e-14)
        assert melt_oxygen.oxygen_budget(row) == pytest.approx(
            row['O_kg_total'] - melt, rel=1e-14
        )
        row['O_kg_total'] -= 0.25 * melt  # the solve gives a fourth of the O back
        row['O_kg_from_silicate'] = 0.75 * melt
    assert row['O_kg_from_silicate'] == pytest.approx(0.75 * melt + trapped, rel=1e-14)
    assert melt_oxygen.oxygen_budget(row) == pytest.approx(budget, rel=1e-13)


_X_FREEZE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.4])


@pytest.mark.physics_invariant
def test_each_node_returns_the_nitride_it_holds():
    """Node 6 and 7 enter the mush while 80 % of the N is nitride, node 5 while 20 % is. When
    node 5 melts again, it returns its own share, and nodes 6 and 7 keep theirs."""
    config, interior = _config('layers'), _interior(_X_FREEZE)
    rows = [_row(0.95)]
    first, step = _step(config, rows, _X_FREEZE, interior)
    record = interior.trap_record
    assert first['N2_kg_trapped'] > 0.0
    for node in (6, 7):
        assert record.species_profile('N_nitride')[node] == pytest.approx(
            0.8 * record.species_profile('N2')[node], rel=1e-12
        )
    assert step.total_trapped == pytest.approx(
        first['S2_kg_trapped'] + first['N2_kg_trapped'], rel=1e-12
    )
    assert first['O_kg_from_silicate_trapped'] == pytest.approx(
        _atoms(first, trapped=True), rel=1e-4
    )
    held = first['N_kg_nitride_trapped']
    _chemistry(first, 0.2)
    x = _X_FREEZE.copy()
    x[5] = 0.45
    second, _ = _step(config, rows, x, interior)
    node = interior.trap_record.species_profile('N2')[5]
    assert node > 0.0
    assert second['N_kg_nitride_trapped'] - held == pytest.approx(0.2 * node, rel=1e-6)
    third, step = _step(config, rows, _X_FREEZE, interior)
    assert step.remelted
    assert third['N_kg_nitride_trapped'] == pytest.approx(held, rel=1e-9)
    assert third['O_kg_from_silicate'] == pytest.approx(first['O_kg_from_silicate'], rel=1e-12)
    for name in ('buried_kg', 'returned_kg'):
        assert 'N_nitride' not in getattr(step, name, {})


@pytest.mark.physics_invariant
def test_a_layer_step_without_profiles_moves_the_nitride_with_its_nitrogen():
    """Without the interior profiles the crystals take N2 at its partition coefficient, and a
    remelt returns the share of the solid that melted; the nitride follows both."""
    config = _config('layers')
    config.outgas.D_const_N2 = config.outgas.D_const_S2 = 0.5
    rows = [_row(0.6)]
    row, step = _step(config, rows, np.full(N_NODES, 0.4))
    part = 0.5 * 0.2 / 0.6
    assert row['N_kg_nitride_trapped'] == pytest.approx(part * 0.8 * N_MELT, rel=1e-12)
    assert row['O_kg_from_silicate_trapped'] == pytest.approx(
        part * row['O_kg_from_silicate'], rel=1e-4
    )
    back, _ = _step(config, rows, np.full(N_NODES, 0.7))
    assert back['N_kg_nitride_trapped'] == pytest.approx(
        0.5 * row['N_kg_nitride_trapped'], rel=1e-12
    )
    assert back['N_kg_nitride'] + back['N_kg_nitride_trapped'] == pytest.approx(
        0.8 * N_MELT, rel=1e-12
    )


@pytest.mark.physics_invariant
def test_a_remelt_without_profiles_lowers_the_nitride_of_the_nodes_too():
    """A step that lost the interior profiles returns 1/4 of the trapped nitride. The nodes give
    up the same share, so the next step with profiles returns no nitride a second time."""
    config, interior = _config('layers'), _interior(_X_FREEZE)
    config.outgas.D_const_N2 = config.outgas.D_const_S2 = 0.5
    rows = [_row(0.95)]
    frozen, _ = _step(config, rows, _X_FREEZE, interior)
    held = frozen['N_kg_nitride_trapped']
    assert interior.trap_record.trapped('N_nitride') == pytest.approx(held, rel=1e-12)
    solid = 1.0 - frozen['Phi_global']
    rise, interior.radius = 1.0 - 0.75 * solid, None  # melt fraction after the remelt
    back, _ = _step(config, rows, np.full(N_NODES, rise), interior)
    assert held > 0.0
    assert back['N_kg_nitride_trapped'] == pytest.approx(0.75 * held, rel=1e-12)
    for species, column in (('N_nitride', 'N_kg_nitride'), ('N2', 'N2_kg'), ('S2', 'S2_kg')):
        assert interior.trap_record.trapped(species) == pytest.approx(
            back[f'{column}_trapped'], rel=1e-12
        )


def test_the_nitride_of_the_nodes_is_in_the_snapshot(tmp_path):
    """A resumed run reads the nitride of each node back. A snapshot without it, as a run without
    the terms leaves, reads as 0."""
    import netCDF4 as nc

    from proteus.outgas.node_record_io import read_record, write_record

    interior = _interior(_X_FREEZE)
    _step(_config('layers'), [_row(0.95)], _X_FREEZE, interior)
    path = str(tmp_path / '10000_int.nc')
    with nc.Dataset(path, 'w') as ds:
        ds.createDimension('staggered', N_NODES)
    write_record(path, interior.trap_record)
    back = read_record(path, N_NODES)
    assert back.trapped('N_nitride') > 0.0
    np.testing.assert_array_equal(
        back.species_profile('N_nitride'), interior.trap_record.species_profile('N_nitride')
    )
    with nc.Dataset(path, 'a') as ds:
        for store in ('crystal', 'pore'):
            ds.renameVariable(f'trap_{store}_N_nitride_s', f'old_{store}')
    assert read_record(path, N_NODES).trapped('N_nitride') == 0.0


@pytest.mark.parametrize('mode', ['front', 'layers'])
def test_a_run_without_the_terms_keeps_its_row(front, mode):
    """With the setting 'none' a trapping step leaves the columns of the terms alone."""
    row = _row(0.95, share=0.0, law='none')
    row['O_kg_from_silicate'] = 0.0
    config, interior = _config(mode, 'none'), _interior(_X_FREEZE)
    new, _ = _step(config, [row], _X_FREEZE, interior)
    assert new['S2_kg_trapped'] > 0.0
    for key in ('O_kg_from_silicate', 'O_kg_from_silicate_trapped', 'N_kg_nitride_trapped'):
        assert new.get(key, 0.0) == 0.0


_NODE_X = st.one_of(st.just(1.0), st.just(0.0), st.floats(0.0, 1.0, allow_nan=False, width=32))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mixing', [False, True], ids=['still', 'mixed'])
@pytest.mark.parametrize('mode', ['front', 'layers'])
@settings(max_examples=60, deadline=None)
@given(
    path=st.lists(
        st.tuples(st.lists(_NODE_X, min_size=8, max_size=8), st.floats(0.0, 1.0)),
        min_size=1,
        max_size=6,
    )
)
def test_any_path_of_freezing_and_remelting_conserves_the_oxygen(mode, mixing, path):
    """Over any path of node melt fractions, with a new nitride share after each step, the solid
    holds the O of its own S and nitride, a step changes no whole, and nitride is a part of N2."""

    def held(*_args, **_kwargs):
        return TrappingStep('front', dm_rm=0.0, f_tl=F_TL, melt_mass=0.0, branch=BRANCH_DARCY)

    config = _config(mode, mixing=mixing)
    config.outgas.D_const_N2, config.outgas.D_const_S2 = 0.01, 0.3
    interior, rows = _interior(np.ones(N_NODES)), [_row(1.0)]
    with patch('proteus.outgas.trapping._drainage_fraction', side_effect=held):
        for x, share in path:
            before = dict(rows[-1])
            row, _ = _step(config, rows, x, interior)
            scale = O_PER_S * S_MELT + O_PER_N * N_MELT
            assert row['O_kg_from_silicate'] == before['O_kg_from_silicate']
            assert row.get('O_kg_from_silicate_trapped', 0.0) == pytest.approx(
                _atoms(row, trapped=True), rel=1e-4, abs=1e-12 * scale
            )
            assert _atoms(row) == pytest.approx(_atoms(before), rel=1e-9)
            nitride, n2 = row.get('N_kg_nitride_trapped', 0.0), row.get('N2_kg_trapped', 0.0)
            assert 0.0 <= nitride <= n2 * (1.0 + 1e-9) + 1e-12 * N_MELT
            assert 0.0 <= row['N_kg_nitride'] <= row['N2_kg_liquid'] + 1e-9 * N_MELT
            assert 0.0 <= row.get('O_kg_from_silicate_trapped', 0.0)
            melt_oxygen.assert_silicate_oxygen(config, row)
            _chemistry(row, share)


@pytest.mark.physics_invariant
def test_a_capped_burial_takes_the_nitride_of_the_nitrogen_it_buries():
    """Node 7 melts again and returns N2 with 90 % nitride, while nodes 0 to 5 want more N2 than
    the ocean holds, of which 5 % is nitride. All N2 of the ocean goes into the mush, so all its
    nitride goes too, at 1 share for each node."""
    config, interior = _config('layers'), _interior(_X_FREEZE)
    rows = [_row(0.95, share=0.9)]
    first, _ = _step(config, rows, _X_FREEZE, interior)
    _chemistry(first, 0.05)
    returned = interior.trap_record.species_profile('N2')[7]
    n2, nitride = first['N2_kg_liquid'] + returned, first['N_kg_nitride'] + 0.9 * returned
    # Half of the melt freezes in; with this ocean its N2 is 1.1 times all that is there.
    first['trap_Phi_ocean'] *= 0.5 / 1.1 * first['N2_kg_liquid'] / n2
    x = np.where(np.arange(N_NODES) < 6, 0.45, [0, 0, 0, 0, 0, 0, 0.2, 1.0])
    row, step = _step(config, rows, x, interior)
    assert 'N2' in step.supply_capped
    assert row['N2_kg_liquid'] <= 1e-9 * n2
    assert row['N_kg_nitride'] <= 1e-9 * n2
    melt_oxygen.assert_silicate_oxygen(config, row)
    record = interior.trap_record
    share = record.species_profile('N_nitride')[:6] / record.species_profile('N2')[:6]
    np.testing.assert_allclose(share, nitride / n2, rtol=1e-9)
    # Discrimination: the share of the ocean before node 7 melted
    assert nitride / n2 > 1.2 * 0.05


@pytest.mark.physics_invariant
def test_melt_that_drains_back_takes_its_nitride_along():
    """Thin melt leaves the new mush within the step and returns to the ocean. Its N2 carries the
    30 % nitride of the melt, so the nodes and the row still hold the same nitride."""
    config, interior = _config('layers'), _interior(np.full(N_NODES, 0.95))
    config.interior_energetics.melt_log10visc = 0.0
    rows = [_row(0.95, share=0.3)]
    _step(config, rows, np.full(N_NODES, 0.95), interior)
    row, step = _step(config, rows, _X_FREEZE, interior)
    record = interior.trap_record
    assert step.returned['N2'] > 0.5 * record.trapped('N2') > 0.0
    assert record.trapped('N_nitride') == pytest.approx(0.3 * record.trapped('N2'), rel=1e-12)
    assert row['N_kg_nitride'] == pytest.approx(0.3 * row['N2_kg_liquid'], rel=1e-12)
    assert row['N_kg_nitride_trapped'] == pytest.approx(record.trapped('N_nitride'), rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mixing', [False, True], ids=['still', 'mixed'])
def test_the_nodes_take_up_no_more_nitride_than_nitrogen(mixing):
    """The row check allows 1 kg of nitride beyond the N2 of the melt. The nodes take up none of
    it, neither as buried melt nor where the mush mixes with the ocean in the second step."""
    config, interior = _config('layers', mixing=mixing), _interior(_X_FREEZE)
    rows = [_row(0.95)]
    rows[0].update(N2_kg_liquid=1.0, N_kg_nitride=1.5)
    for _ in range(2):
        row, _ = _step(config, rows, _X_FREEZE, interior)
        record = interior.trap_record
        assert record.trapped('N2') > 0.0
        assert record.trapped('N_nitride') == pytest.approx(record.trapped('N2'), rel=1e-12)
        assert row['N_kg_nitride_trapped'] == pytest.approx(row['N2_kg_trapped'], rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt, solid', [(1.0e19, 3.0e20), (2.293686110740076e19, 2.558e20)])
@given(extra=st.floats(1.0, 2.0), scale=st.floats(0.1, 10.0))
def test_a_full_burial_leaves_no_nitride_below_0(melt, solid, extra, scale):
    """The sum of 2 masses rounds, so the melt less the sum can come out thousands of kg below
    0. All nitride of the melt goes into the solid and none is left."""
    melt *= scale
    row = {'N_kg_nitride': melt, 'N_kg_nitride_trapped': solid, 'N2_kg_trapped': 1.0e22}
    move_nitride(row, extra * melt)
    assert 0.0 <= row['N_kg_nitride'] <= 1e-14 * solid
    assert row['N_kg_nitride_trapped'] == pytest.approx(solid + melt, rel=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('left_kg', [0.0, 131072.0, -131072.0])
def test_a_full_return_leaves_no_nitride_without_its_nitrogen(left_kg):
    """The sums of N2 and nitride over the nodes differ by round-off, here 3e-16 of the nitride.
    When all N2 is back in the melt no nitride stays in the solid, and the whole is as before."""
    row = {'N_kg_nitride': 1.0e20, 'N_kg_nitride_trapped': 4.0e20}
    row |= {'N2_kg_liquid': 1.3e22, 'N2_kg_solid': 0.0, 'N2_kg_trapped': 0.0}
    move_nitride(row, -(4.0e20 - left_kg))
    assert row['N_kg_nitride_trapped'] == 0.0
    assert row['N_kg_nitride'] == pytest.approx(5.0e20, rel=1e-15)
    # a move that leaves N2 in the solid leaves its nitride there too
    row |= {'N_kg_nitride': 1.0e20, 'N_kg_nitride_trapped': 4.0e20, 'N2_kg_trapped': 1.0e22}
    move_nitride(row, -1.0e20)
    assert (row['N_kg_nitride'], row['N_kg_nitride_trapped']) == (2.0e20, 3.0e20)
