"""Resume of the Aragog sub-grid lid: the snapshot stores the lid state and the resume restores it."""

from __future__ import annotations

import functools
import logging
import math
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import netCDF4 as nc
import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
T_SNAP = 30039.3583587
LIDS = {
    'live': (0.182886055149, -321606520.677, float('nan')),
    'handed-over': (0.0, 0.0, 41230.5),
    'handed-over-time-unknown': (0.0, 0.0, float('nan')),
}


def _output(lid=None, n=6):
    """SolverOutput stand-in for the snapshot writer, with the lid fields of ``lid`` or none."""
    r_b = np.linspace(3.5e6, 6.371e6, n + 1)
    out = SimpleNamespace(
        S_final=np.linspace(3100.0, 3000.0, n),
        T_stag=np.linspace(4200.0, 1500.0, n),
        phi_stag=np.ones(n),
        r_stag=0.5 * (r_b[:-1] + r_b[1:]),
        P_stag=np.linspace(135e9, 1e5, n),
        r_basic=r_b,
        visc_stag=np.full(n, 0.1),
        rho_stag=np.linspace(5000.0, 3000.0, n),
        heat_flux=np.full(n + 1, 1.0e4),
        heating=np.zeros(n),
        mass_stag=1.0e22 * np.arange(5.0, 5.0 + n),  # the top cell has 1e23 kg
        Phi_global=1.0,
    )
    if lid is not None:
        out.lid_delta, out.lid_E, out.lid_handover_time = lid
    return out


def _snapshot(tmp_path, lid=None, **raw):
    """Write the snapshot at T_SNAP with the real writer; ``raw`` sets lid variables directly."""
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.utils.helper import snapshot_path_for_time

    os.makedirs(tmp_path / 'data', exist_ok=True)
    AragogRunner._write_output_ncdf(str(tmp_path), T_SNAP, _output(lid))
    path = snapshot_path_for_time(str(tmp_path / 'data'), T_SNAP, '_int.nc')
    with nc.Dataset(path, mode='a') as ds:
        for name, value in raw.items():
            if name not in ds.variables:
                ds.createVariable(name, np.float64)
            ds[name][...] = value
    return str(tmp_path)


class _LidSolver:
    """Solver stand-in with the lid on or off whose ``set_initial_lid`` is aragog's own."""

    def __init__(self, n_lid=2):
        from aragog.solver.entropy_solver import EntropySolver

        self._n_lid, self._S0, self._n_stag = n_lid, None, 6
        self._r_basic_flat = np.linspace(3.5e6, 6.371e6, 7)  # the mesh of the snapshot
        self._lid_rho, self._lid_area = _top_cell(self._r_basic_flat)
        self._lid_delta_lo = 0.01
        self._lid_from_cell = functools.partial(EntropySolver._lid_from_cell, self)
        self._lid_init = self._lid_handover_time = None
        self._real = EntropySolver.set_initial_lid
        self.seen, self.calls = [], []

    def _n_core_state(self):
        return self._n_stag

    def set_initial_lid(self, delta, E_lid=None, handover_time=float('nan'), **kw):
        self._real(self, delta, E_lid, handover_time, **kw)
        self.seen.append((self._lid_init, self._lid_handover_time))
        self.calls.append('lid')

    # Resume calls of setup_or_update_solver that the lid does not need.
    def initialize(self):
        pass

    def set_initial_dSdr_cmb(self, value):
        pass

    def set_initial_entropy(self, S):
        self.calls.append('entropy')

    def check_new_lid_heat(self):
        """Record the initial heat check in the sequence of calls."""
        self.calls.append('heat')


def _top_cell(r_b):
    """Density [kg/m3] and surface area [m2] of the top cell of a mesh with the radii r_b [m]."""
    volume = 4.0 / 3.0 * np.pi * (r_b[-1] ** 3 - r_b[-2] ** 3)
    return 1.0e23 / volume, 4.0 * np.pi * r_b[-1] ** 2  # the top cell mass of _output


def _same(a, b):
    return all(x == y or (math.isnan(x) and math.isnan(y)) for x, y in zip(a, b))


@pytest.mark.parametrize('kind', sorted(LIDS))
def test_snapshot_stores_the_lid_state(tmp_path, kind, caplog):
    """The snapshot keeps the thickness, the energy and a known hand-over time of the lid; an
    unknown hand-over time is left out without a warning."""
    from proteus.interior_energetics.aragog import _snapshot_scalar

    delta, E, t_ho = LIDS[kind]
    with caplog.at_level('WARNING'):
        out = _snapshot(tmp_path, LIDS[kind])
    assert not [r for r in caplog.records if 'lid_' in r.getMessage()]
    got = [
        _snapshot_scalar(out, T_SNAP, f'lid_{n}_state') for n in ('delta', 'E', 'handover_time')
    ]
    assert got[:2] == [(delta, 'ok'), (E, 'ok')]
    assert got[2] == ((None, 'absent') if math.isnan(t_ho) else (t_ho, 'ok'))


def test_snapshot_without_the_lid_stores_no_lid_and_warns_nothing(tmp_path, caplog):
    """With the lid off (NaN thickness) or a solver output without lid fields, no lid is stored."""
    from proteus.interior_energetics.aragog import _snapshot_scalar

    for lid in (None, (float('nan'), float('nan'), float('nan'))):
        with caplog.at_level('WARNING'):
            out = _snapshot(tmp_path, lid)
        assert _snapshot_scalar(out, T_SNAP, 'lid_delta_state') == (None, 'absent')
        assert _snapshot_scalar(out, T_SNAP, 'lid_E_state') == (None, 'absent')
    assert not [r for r in caplog.records if 'lid' in r.getMessage()]


@pytest.mark.parametrize('kind', [*sorted(LIDS), 'new', 'new-pending'])
def test_resume_hands_the_snapshot_lid_to_the_solver(tmp_path, kind, caplog):
    """Only a new lid needs the heat check after the entropy restore."""
    from proteus.interior_energetics.aragog import AragogRunner

    out = _snapshot(tmp_path, LIDS.get(kind))
    interior_o = MagicMock()
    interior_o.aragog_solver = None
    solver = _LidSolver()

    def _setup(config, hf_row, interior_o, outdir, **kw):
        interior_o.aragog_solver = solver

    cover = 0.97 if kind == 'live' else 0.0
    row = {'Time': T_SNAP, 'lid_weight': cover, 'lid_weight_max': 1.0}
    row['lid_remnant_heat'] = 3.0e7
    rows = object()
    got_rows = []

    def _update(dt, hf_row, interior_o, output_dir=None, hf_all=None, atmosphere=None):
        got_rows.append(hf_all)
        interior_o._last_entropy = np.linspace(3100.0, 3000.0, 6)

    pending = (MagicMock(), 'mesh.dat') if kind == 'new-pending' else None
    config = MagicMock()
    config.params.resume = True
    config.interior_energetics.aragog.core_bc = 'quasi_steady'
    with (
        patch.object(AragogRunner, 'setup_solver', side_effect=_setup),
        patch.object(AragogRunner, 'update_solver', side_effect=_update),
        patch.object(AragogRunner, '_pending_structure_update', return_value=pending),
        patch.object(
            AragogRunner,
            '_replay_structure_update',
            side_effect=lambda *args, **kwargs: solver.calls.append('replay'),
        ),
        patch.object(AragogRunner, '_maybe_install_jax_cvode_factory'),
        patch('proteus.interior_energetics.aragog._maybe_log_solver_environment'),
        patch('proteus.interior_energetics.aragog.check_solver_buoyancy'),
        caplog.at_level('WARNING'),
    ):
        AragogRunner.setup_or_update_solver(
            config, row, interior_o, 100.0, {'output': out}, hf_all=rows
        )
    assert got_rows == [rows]
    if kind not in LIDS:
        expected = ['entropy', 'replay', 'heat'] if pending else ['entropy', 'heat']
        assert solver.calls == expected
        assert not solver.seen
        return
    assert (solver._lid_start_cover, solver._lid_start_remnant) == (cover, 3.0e7)
    delta, E, t_ho = LIDS[kind]
    assert len(solver.seen) == 1
    assert solver.seen[0][0] == (delta, E)
    assert _same([solver.seen[0][1]], [t_ho])
    assert not [r for r in caplog.records if 'phantom lid' in r.getMessage()]
    # a new solver builds its lid start in set_initial_entropy, so the stored lid comes first
    assert solver.calls == ['lid', 'entropy']


def _raw_fields(draw, st):
    """Lid variables of a snapshot: each absent, NaN, infinite, or a value in or out of range."""
    value = st.one_of(
        st.just(float('nan')),
        st.sampled_from([float('inf'), -float('inf'), 0.0, -1.0e-9, -0.5, 4.9e-6, 5.1e-6]),
        st.floats(min_value=-1.0e9, max_value=1.0e9, allow_nan=False),
    )
    raw = {}
    for name in ('lid_delta_state', 'lid_E_state', 'lid_handover_time_state'):
        if draw(st.booleans()):
            raw[name] = draw(value)
    return raw


def _expected(raw):
    """What the restore does with the raw variables: 'phantom', 'refuse', or the lid it sets."""
    finite = {k: v for k, v in raw.items() if math.isfinite(v)}
    if 'lid_delta_state' not in finite or 'lid_E_state' not in finite:
        return 'phantom'
    d, E = finite['lid_delta_state'], finite['lid_E_state']
    t_ho = finite.get('lid_handover_time_state', float('nan'))
    if not (math.isnan(t_ho) or t_ho >= 0.0):
        return 'refuse'
    if d == 0.0 and E == 0.0:
        return ((0.0, 0.0), t_ho)
    if d < 5.0e-6 or not math.isnan(t_ho):  # half the conduction floor of the lid [m]
        return 'refuse'
    return ((d, E), float('nan'))


def test_restore_of_missing_nan_and_out_of_range_lid_fields(tmp_path):
    """Property: a missing or non-finite thickness or energy starts the phantom lid with one
    warning; a value aragog refuses stops the resume with the snapshot named; any other set is
    restored as stored; a solver with the lid off takes nothing and logs nothing."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    from proteus.interior_energetics.aragog import restore_lid_start

    counter = iter(range(10**6))

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=200)
    @hypothesis.given(st.data())
    def check(data):
        raw = _raw_fields(data.draw, st)
        out = _snapshot(tmp_path / str(next(counter)), **raw)
        want = _expected(raw)
        log = logging.getLogger('fwl.proteus.interior_energetics.aragog')
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        log.addHandler(handler)
        try:
            off = _LidSolver(n_lid=0)
            assert restore_lid_start(off, out, T_SNAP) is False
            assert off.seen == [] and records == []
            solver = _LidSolver()
            if want == 'refuse':
                with pytest.raises(
                    ValueError, match=r'Resume: the lid of the snapshot at t = '
                ):
                    restore_lid_start(solver, out, T_SNAP)
            else:
                new_lid = restore_lid_start(solver, out, T_SNAP)
                assert new_lid is (want == 'phantom')
            warned = [r for r in records if r.levelno == logging.WARNING]
            if want == 'phantom':
                assert solver.seen == []
                assert len(warned) == 1 and 'phantom lid' in warned[0].getMessage()
            elif want != 'refuse':
                assert len(solver.seen) == 1 and solver.seen[0][0] == want[0]
                assert _same([solver.seen[0][1]], [want[1]]) and warned == []
        finally:
            log.removeHandler(handler)

    check()


def test_a_resume_on_another_mesh_stops_before_the_restore(tmp_path):
    """A solver built on other radii than the snapshot's is refused before the stored lid or
    the snapshot entropy reach it."""
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.interior_energetics.resume_laws import ResumeSeparationLawError

    out = _snapshot(tmp_path, LIDS[sorted(LIDS)[0]])
    interior_o = MagicMock()
    interior_o.aragog_solver = None
    solver = _LidSolver()
    solver._r_basic_flat = np.linspace(3.5e6, 6.371e6, 7)
    solver._r_basic_flat[1] = 3.5e6 + 3000.0  # the bounds of the snapshot, a 3000 m CMB cell

    def _setup(config, hf_row, interior_o, outdir, **kw):
        interior_o.aragog_solver = solver

    def _update(dt, hf_row, interior_o, output_dir=None, hf_all=None, atmosphere=None):
        interior_o._last_entropy = np.linspace(3100.0, 3000.0, 6)

    config = MagicMock()
    config.params.resume = True
    config.interior_energetics.aragog.core_bc = 'quasi_steady'
    with (
        patch.object(AragogRunner, 'setup_solver', side_effect=_setup),
        patch.object(AragogRunner, 'update_solver', side_effect=_update),
        patch.object(AragogRunner, '_pending_structure_update', return_value=None),
        patch.object(AragogRunner, '_maybe_install_jax_cvode_factory'),
        patch('proteus.interior_energetics.aragog._maybe_log_solver_environment'),
        patch('proteus.interior_energetics.aragog.check_solver_buoyancy'),
        pytest.raises(ResumeSeparationLawError, match='bottom cell 478500.0 m'),
    ):
        AragogRunner.setup_or_update_solver(
            config, {'Time': T_SNAP}, interior_o, 100.0, {'output': out}, hf_all=object()
        )
    assert solver.calls == []


@pytest.mark.physics_invariant
@pytest.mark.parametrize('kind', ['live', 'handed-over'])
@pytest.mark.parametrize('shift', [0.0, -32.754, 250.0])
def test_a_lid_of_an_older_structure_keeps_its_mass_and_heat(tmp_path, kind, shift):
    """The snapshot is older than the structure of the row, whose surface lies ``shift`` [m]
    higher. The lid keeps its total mass and heat, not its thickness and heat per area. On the
    structure of the snapshot the stored values return bit for bit."""
    from proteus.interior_energetics.aragog import restore_lid_start

    out = _snapshot(tmp_path, LIDS[kind])
    delta, E, _ = LIDS[kind]
    solver = _LidSolver()
    old_rho, old_area = solver._lid_rho, solver._lid_area
    r_b = solver._r_basic_flat
    r_b[-1] += shift
    solver._lid_rho, solver._lid_area = rho, area = _top_cell(r_b)
    restore_lid_start(solver, out, T_SNAP, cover=0.97 if kind == 'live' else 0.0)
    got = solver._lid_init
    if shift == 0.0 or kind == 'handed-over':
        assert got == (delta, E)
        return
    assert got[0] * rho * area == pytest.approx(delta * old_rho * old_area, rel=1e-12)
    assert got[1] * area == pytest.approx(E * old_area, rel=1e-12)
    assert abs(E * area / (E * old_area) - 1.0) > 1.0e-5  # the stored values miss the heat


def test_a_lid_of_a_snapshot_without_cell_masses_keeps_its_thickness(tmp_path, caplog):
    """Without the masses the old cell is not known: the stored lid stays, with a warning."""
    from proteus.interior_energetics.aragog import restore_lid_start
    from proteus.utils.helper import snapshot_path_for_time

    out = _snapshot(tmp_path, LIDS['live'])
    with nc.Dataset(snapshot_path_for_time(out + '/data', T_SNAP, '_int.nc'), mode='a') as ds:
        ds.renameVariable('mass_s', 'other')
    solver = _LidSolver()
    with caplog.at_level(logging.WARNING):
        restore_lid_start(solver, out, T_SNAP, cover=0.97)
    assert solver._lid_init == LIDS['live'][:2]
    assert 'mass of the top cell' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('cover', 'want'), [(None, 1.0), (0.0, 0.0), (0.94, 0.94)])
def test_a_resume_hands_the_cover_of_the_row_to_the_solver(tmp_path, cover, want):
    """The cover selects the branch of the surface. A live lid whose cover is not known counts as
    closed."""
    from proteus.interior_energetics.aragog import restore_lid_start

    solver = _LidSolver()
    restore_lid_start(solver, _snapshot(tmp_path, LIDS['live']), T_SNAP, cover=cover)
    assert solver._lid_start_cover == pytest.approx(want, abs=1e-15)
    assert solver._lid_init == LIDS['live'][:2]


@pytest.mark.physics_invariant
def test_a_resume_hands_the_remnant_heat_of_the_row_to_the_solver(tmp_path):
    """The solver goes on from the heat of the remnant, so a resumed run counts it once, as the
    uninterrupted run. A row without the column gives 0, and a heat that is negative or not
    finite is refused with the time of the snapshot."""
    from proteus.interior_energetics.aragog import restore_lid_start

    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    out = _snapshot(tmp_path, LIDS['live'])
    solver = _LidSolver()
    restore_lid_start(solver, out, T_SNAP, cover=5.0e-4)
    assert solver._lid_start_remnant == 0.0

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=60)
    @hypothesis.given(st.floats())
    @hypothesis.example(3.0e7)
    @hypothesis.example(-0.0)
    def check(heat):
        solver = _LidSolver()
        if 0.0 <= heat < math.inf:
            restore_lid_start(solver, out, T_SNAP, cover=5.0e-4, remnant=heat)
            assert solver._lid_start_remnant == heat
        else:
            with pytest.raises(
                ValueError, match='Resume: the lid of the snapshot at t = .*remn'
            ):
                restore_lid_start(solver, out, T_SNAP, cover=5.0e-4, remnant=heat)
            assert solver._lid_init is None

    check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [0.0, -1.0e23, float('nan')])
def test_a_snapshot_with_a_wrong_mass_of_the_top_cell_is_refused(tmp_path, mass):
    """A wrong mass would move the stored lid to the melt-back stop with all its heat."""
    from proteus.interior_energetics.aragog import restore_lid_start
    from proteus.utils.helper import snapshot_path_for_time

    out = _snapshot(tmp_path, LIDS['live'])
    with nc.Dataset(snapshot_path_for_time(out + '/data', T_SNAP, '_int.nc'), mode='a') as ds:
        ds['mass_s'][-1] = mass
    solver = _LidSolver()
    with pytest.raises(ValueError, match=r'Resume: the lid of the snapshot at t = .* refused'):
        restore_lid_start(solver, out, T_SNAP, cover=0.97)
    assert solver._lid_init is None and solver.seen == []
