"""Unit tests for termination logic in `proteus.utils.terminate`.

Exercises convergence/termination criteria for solidification, energy balance,
volatile escape, disintegration, time/iteration limits, and keepalive guard.
Follows PROTEUS testing standards (see docs/How-to/testing.md).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

import proteus.utils.terminate as terminate
from proteus.utils.constants import R_earth

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _cfg(**kwargs: Any) -> Any:
    """Build a minimal config-like namespace with defaults and overrides."""

    def ns(**kw):
        return SimpleNamespace(**kw)

    stop = ns(
        solid=ns(enabled=True, phi_crit=0.3),
        radeqm=ns(enabled=True, rtol=0.1, atol=1.0),
        escape=ns(enabled=True, p_stop=1.0),
        disint=ns(
            enabled=True,
            roche_enabled=True,
            spin_enabled=True,
            offset_roche=0.0,
            offset_spin=0.0,
        ),
        disint_sat=ns(
            enabled=False,
            roche_enabled=True,
            spin_enabled=True,
            offset_roche=0.0,
            offset_spin=0.0,
        ),
        satellite=ns(enabled=False, sma_max=0.0),
        time=ns(enabled=True, maximum=100.0, minimum=0.0),
        iters=ns(enabled=True, total_loops=5, total_min=1),
        clock=ns(enabled=True, maximum=600.0),
        strict=False,
    )
    params = ns(stop=stop)
    return ns(params=params, planet=ns(prevent_warming=False), **kwargs)


def _handler(cfg: Any, *, phi_global: float = 0.4) -> Any:
    """Create a minimal handler stub with hf_row/loops flags."""

    hf_row = {
        'Phi_global': phi_global,
        'F_atm': 1000.0,
        'F_tidal': 0.0,
        'F_radio': 0.0,
        'F_cmb': 0.0,
        'R_core': 3.5e6,
        'R_int': 6.4e6,
        'interior_converged': 1.0,
        'P_surf': 10.0,
        'separation': 2.0,
        'roche_limit': 1.0,
        'axial_period': 10.0,
        'breakup_period': 5.0,
        'runtime': 10.0,
        'Time': 0.0,
        'M_vaps': 1.0e18,
        'M_int': 1.0e24,
    }

    loops = {
        'total': 0,
        'total_loops': cfg.params.stop.iters.total_loops,
        'total_min': cfg.params.stop.iters.total_min,
    }
    handler = SimpleNamespace(
        hf_row=hf_row,
        config=cfg,
        directories=Path('/tmp'),
        lockfile='/tmp/keepalive.lock',
        loops=loops,
        finished_prev=False,
        finished_both=False,
    )
    return handler


@pytest.fixture(autouse=True)
def patch_statusfile(monkeypatch):
    """Patch UpdateStatusfile to avoid filesystem writes and capture calls."""

    calls: list[tuple[Path, int]] = []

    def _fake_update(path: Path, code: int, *, reason=None):
        calls.append((Path(path), code))

    monkeypatch.setattr(terminate, 'UpdateStatusfile', _fake_update)
    return calls


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('phi_prev', [0.4, 0.3, 0.2])
def test_failed_interior_preserves_melt_and_cannot_complete_solidification(
    tmp_path, patch_statusfile, phi_prev
):
    """The first eligible stop can follow a solved row below the melt limit."""
    from proteus.interior_energetics.wrapper import run_interior
    from tests.interior_energetics.test_wrapper import (
        _make_run_interior_config,
        _make_run_interior_state,
        _mock_interior_o,
    )

    h = _handler(_cfg())
    h.lockfile = tmp_path / 'keepalive'
    h.lockfile.touch()
    h.loops['total'] = 3
    h.config.params.stop.time.minimum = 40.0
    h.hf_row.update(Time=20.0, Phi_global=phi_prev, interior_converged=1.0)
    assert not terminate.check_termination(h)
    patch_statusfile.clear()

    history, row = _make_run_interior_state()
    row.update(Time=20.0, Phi_global=phi_prev)
    history.loc[0, ['Time', 'Phi_global']] = [20.0, phi_prev]
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    interior = _mock_interior_o()
    interior.aragog_fail_count = 0
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner') as runner,
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
    ):
        runner.return_value.run_solver.side_effect = RuntimeError('interior solve failed')
        run_interior({'output': str(tmp_path)}, config, history, row, interior)
    assert row['interior_converged'] == -1.0
    assert row['Phi_global'] == phi_prev
    solved = dict(h.hf_row)
    h.hf_row.update(row)
    h.hf_row['Time'] += interior.dt
    h.hf_all = pd.DataFrame([solved, h.hf_row])  # not strict: the solved row does not count
    h.loops['total'] += 1
    if phi_prev > h.config.params.stop.solid.phi_crit:
        assert not terminate.check_termination(h)
        assert patch_statusfile == []
    else:
        assert terminate.check_termination(h)
        assert [code for _, code in patch_statusfile] == [21]


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'solves, phi_first, codes',
    [
        ((1.0, -1.0), 0.2, [10, 10]),
        ((1.0, -1.0), 0.3, [10, 10]),
        ((1.0, 1.0), 0.2, [10, 10]),
        ((-1.0, 1.0), 0.2, [21, 10]),
        ((-1.0, -1.0), 0.2, [21, 21]),
        ((1.0, -1.0), 0.4, [14, 21]),
    ],
    ids=[
        'solved-failed',
        'solved-at-the-limit',
        'solved',
        'failed-solved',
        'failed',
        'solved-above-the-limit',
    ],
)
def test_a_strict_solidification_stop_keeps_the_status_of_a_solved_first_row(
    tmp_path, patch_statusfile, solves, phi_first, codes
):
    """A solved first row at the melt limit decides, also if the second solve fails. A first row
    that met another criterion shows no solid mantle. The run starts molten."""
    h = _handler(_cfg())
    h.config.params.stop.strict = True
    h.lockfile = tmp_path / 'keepalive'
    h.lockfile.touch()
    h.loops['total'] = 3
    rows = [dict(h.hf_row, interior_converged=1.0, Phi_global=1.0)]
    for solve, phi in zip(solves, (phi_first, 0.2)):
        # Above the melt limit a zero flux meets the energy balance instead (status 14).
        F_atm = 1000.0 if phi <= h.config.params.stop.solid.phi_crit else 0.0
        h.hf_row.update(interior_converged=solve, Phi_global=phi, F_atm=F_atm)
        rows.append(dict(h.hf_row))
        h.hf_all = pd.DataFrame(rows)
        assert terminate.check_termination(h) is (len(rows) == 3)
    assert [code for _, code in patch_statusfile] == codes


@pytest.mark.usefixtures('real_statusfile')
@pytest.mark.parametrize('criterion', ['time', 'solid'])
def test_stop_after_a_failed_interior_solve_records_the_reason(tmp_path, criterion):
    """The status file identifies the failed solve and the requested stop."""
    h = _handler(_cfg())
    h.directories = {'output': str(tmp_path)}
    h.hf_row.update(Time=101.0, Phi_global=0.1, interior_converged=-1.0)
    check = terminate._check_maxtime if criterion == 'time' else terminate._check_solid
    assert check(h)
    code, reason = (tmp_path / 'status').read_text().splitlines()
    assert int(code) == 21
    assert criterion in reason.lower()
    assert 'failed interior solve' in reason


@pytest.mark.unit
def test_check_solid_triggers_when_phi_below_crit(monkeypatch, patch_statusfile):
    """Solidification: phi_global below threshold should terminate with code 10."""
    cfg = _cfg()
    h = _handler(cfg, phi_global=0.2)
    assert terminate._check_solid(h) is True
    assert patch_statusfile[-1][1] == 10


@pytest.mark.unit
def test_check_solid_skips_when_above_crit(patch_statusfile):
    """Solidification: above threshold keeps simulation running."""
    cfg = _cfg()
    h = _handler(cfg, phi_global=0.5)
    assert terminate._check_solid(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_clock_skips_when_below_max(patch_statusfile):
    """Clock: below maximum keeps simulation running."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['runtime'] = 500.0
    assert terminate._check_clock(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_clock_hits_when_above_max(patch_statusfile):
    """Clock: above maximum stops simulation."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['runtime'] = 1e99
    assert terminate._check_clock(h) is True
    assert patch_statusfile[-1][1] == 11  # stop code 11


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_equilibrium_requires_the_radiogenic_flux(patch_statusfile):
    """A 0.06 W/m² shortfall in the interior source exceeds the absolute tolerance."""
    cfg = _cfg()
    cfg.params.stop.radeqm.rtol = 0.0
    cfg.params.stop.radeqm.atol = 0.01
    h = _handler(cfg)
    h.hf_row.update(F_atm=0.3, F_tidal=0.04, F_radio=0.2)
    assert not terminate._check_radeqm(h)
    h.hf_row['F_radio'] = 0.26
    assert terminate._check_radeqm(h)
    assert patch_statusfile[-1][1] == 14


@pytest.mark.unit
def test_check_radeqm_hits_energy_balance(patch_statusfile):
    """Energy balance: F_atm == F_tidal yields convergence with status 14."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['F_atm'] = 1.0
    h.hf_row['F_tidal'] = 1.0
    h.hf_row['F_radio'] = 0.0
    assert terminate._check_radeqm(h) is True
    assert patch_statusfile[-1][1] == 14


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_flux_that_follows_the_surface_is_balanced_by_its_step_mean(patch_statusfile):
    """The mean loss F_int of the step meets the heat sources, while F_atm at the start of the
    next step is 50 W/m2 above them, which is 0.8 K of T_magma at 60 W/m2/K. With the held flux
    the same row goes on."""
    h = _handler(_cfg())
    h.hf_row.update(F_atm=70.0, F_int=20.0, F_tidal=15.0, F_radio=5.0, F_atm_slope=60.0)
    assert terminate._check_radeqm(h) is False
    h.hf_row['F_atm_T_magma'] = 2000.0
    assert terminate._check_radeqm(h) is True
    h.hf_row['F_int'] = 70.0
    assert terminate._check_radeqm(h) is False
    assert [code for _, code in patch_statusfile] == [14]


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_still_layer_above_a_cooling_mantle_shows_no_balance(patch_statusfile):
    """A row of a coupled run at 22 % melt. More star light has warmed the top of the melt, which
    then stops the convection below it: the surface loses the 0.125 W/m2 of the heat sources, and
    F_atm is within 1 K of them. The core still gives 40 W/m2, and 5,800 yr later the mantle loses
    87 W/m2. Without heat from the core, or with the held flux, the same row is in balance."""
    h = _handler(_cfg())
    h.hf_row.update(F_int=0.1144, F_atm=0.9319, F_radio=0.12495, F_atm_slope=66.82)
    h.hf_row.update(F_atm_T_magma=2047.65, F_cmb=40.39, R_core=3.96321e6, R_int=5.20214e6)
    assert terminate._check_radeqm(h) is False and patch_statusfile == []
    # 1.72 W/m2 at the core is 1.0 W/m2 at the surface; the limit is 1 + 0.1 * 0.1144 W/m2
    for F_cmb, stops in ((1.72, True), (1.76, False), (-1.76, False), (0.0, True)):
        h.hf_row['F_cmb'] = F_cmb
        assert terminate._check_radeqm(h) is stops
    h.hf_row.update(F_cmb=40.39, F_atm_T_magma=0.0)
    assert terminate._check_radeqm(h) is True


@pytest.mark.unit
def test_a_row_without_an_interior_step_shows_no_balance(patch_statusfile):
    """A row whose interior step failed keeps the F_int of the row before. It shows no balance
    when the flux follows the surface; with the held flux F_atm decides, as in each row."""
    h = _handler(_cfg())
    h.hf_row.update(F_int=20.0, F_atm=20.0, F_tidal=15.0, F_radio=5.0, F_atm_slope=60.0)
    h.hf_row.update(F_atm_T_magma=2000.0, interior_converged=-1.0)
    assert terminate._check_radeqm(h) is False and patch_statusfile == []
    h.hf_row['interior_converged'] = 1.0
    assert terminate._check_radeqm(h) is True
    h.hf_row.update(interior_converged=-1.0, F_atm_T_magma=0.0)
    assert terminate._check_radeqm(h) is True


@pytest.mark.unit
@pytest.mark.parametrize('F_int, F_atm, stops', [(200.0, 70.0, True), (70.0, 200.0, False)])
def test_the_relative_tolerance_belongs_to_the_step_mean(patch_statusfile, F_int, F_atm, stops):
    """With rtol 0.5 a loss of 200 W/m2 balances sources of 110 W/m2, and one of 70 W/m2 does
    not. The step mean sets this limit, not F_atm."""
    cfg = _cfg()
    cfg.params.stop.radeqm.rtol = 0.5
    h = _handler(cfg)
    h.hf_row.update(F_int=F_int, F_atm=F_atm, F_tidal=110.0, F_radio=0.0)
    h.hf_row.update(F_atm_T_magma=2000.0, F_atm_slope=60.0)
    assert terminate._check_radeqm(h) is stops
    assert [code for _, code in patch_statusfile] == ([14] if stops else [])


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'F_atm, slope', [(1.0e5, 60.0), (70.0, 40.0), (-30.0, 40.0), (25.0, 0.0)]
)
def test_a_step_mean_of_an_older_mantle_shows_no_balance(patch_statusfile, F_atm, slope):
    """F_int balances the sources, but the mantle after the step is more than 1 K away from its
    balance: a giant impact melted it, or the slope of the step was wrong. A flux that does not
    change with the surface has to balance the sources itself, within 1 + 0.1 * 20 = 3 W/m2."""
    h = _handler(_cfg())
    h.hf_row.update(F_int=20.0, F_tidal=15.0, F_radio=5.0, F_atm_T_magma=2000.0)
    h.hf_row.update(F_atm=F_atm, F_atm_slope=slope)
    assert terminate._check_radeqm(h) is False
    h.hf_row['F_atm'] = 22.0
    assert terminate._check_radeqm(h) is True
    assert [code for _, code in patch_statusfile] == [14]


@pytest.mark.unit
def test_check_radeqm_prevent_warming_triggers(monkeypatch, patch_statusfile):
    """Energy balance: prevent_warming=True exits when cooling stops (status 14)."""
    cfg = _cfg()
    cfg.planet.prevent_warming = True
    h = _handler(cfg)
    h.hf_row['F_atm'] = 0.0
    h.hf_row['F_tidal'] = 1.0
    h.hf_row['F_radio'] = 0.0
    assert terminate._check_radeqm(h) is True
    assert patch_statusfile[-1][1] == 14


@pytest.mark.unit
@pytest.mark.parametrize('prevent_warming', [False, True])
@pytest.mark.parametrize(
    ('flags', 'stops'),
    [
        ({'atm_converged': -1.0, 'atm_fluxes_carried': 1.0}, False),
        ({'atm_converged': -1.0, 'atm_fluxes_carried': 0.0}, False),
        ({'atm_converged': 1.0, 'atm_fluxes_carried': 0.0}, True),
        ({'atm_converged': 1.0, 'atm_mass_unsettled': 1.0}, False),
        ({'atm_converged': 1.0, 'atm_mass_unsettled': 0.0}, True),
        ({'atm_converged': 0.0}, True),
        ({}, True),
    ],
    ids=[
        'fluxes-carried',
        'rejected-own-fluxes',
        'converged',
        'gas-off-the-shell',
        'gas-of-the-shell',
        'no-solve',
        'no-column',
    ],
)
def test_check_radeqm_needs_a_converged_atmosphere(
    patch_statusfile, prevent_warming, flags, stops
):
    """A row with a rejected atmosphere solve, or with a gas mass that does not fit the shell of
    its column, ends the run neither as balanced nor as no longer cooling: the next column has
    another pressure. A row of a file without the flags is checked."""
    cfg = _cfg()
    cfg.planet.prevent_warming = prevent_warming
    h = _handler(cfg)
    # F_atm - F_tidal is 0 (balance) or -50 W m-2 (no longer cooling)
    h.hf_row.update({'F_atm': 1e-8 if prevent_warming else 50.0, 'F_tidal': 50.0, **flags})
    assert terminate._check_radeqm(h) is stops
    assert [code for _, code in patch_statusfile] == ([14] if stops else [])


@pytest.mark.unit
def test_check_radeqm_on_any_flux(patch_statusfile):
    """For any fluxes and tolerances, a rejected row never stops the run, and every other
    row stops it exactly where |F_atm - F_tidal - F_radio| meets the tolerance or, under
    prevent_warming, where the net loss is negative."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    flux = st.one_of(st.floats(-1e7, 1e7), st.sampled_from([0.0, 1e-8, float('nan')]))
    seen = set()

    @settings(max_examples=300, deadline=None, derandomize=True)
    @given(
        flux,
        flux,
        st.floats(0, 1e3),
        st.floats(0, 1),
        st.floats(0, 1e3, exclude_min=True),
        st.booleans(),
        st.sampled_from([-1.0, 0.0, 1.0, None]),
    )
    def check(F_atm, F_tidal, F_radio, rtol, atol, prevent_warming, flag):
        cfg = _cfg()
        cfg.params.stop.radeqm.rtol, cfg.params.stop.radeqm.atol = rtol, atol
        cfg.planet.prevent_warming = prevent_warming
        h = _handler(cfg)
        h.hf_row.update(F_atm=F_atm, F_tidal=F_tidal, F_radio=F_radio)
        if flag is not None:
            h.hf_row['atm_converged'] = flag
        loss = F_atm - F_tidal - F_radio
        balanced = abs(loss) <= rtol * abs(F_atm) + atol or (prevent_warming and loss < 0)
        patch_statusfile.clear()
        stopped = terminate._check_radeqm(h)
        assert stopped is (balanced and flag != -1.0)
        assert [code for _, code in patch_statusfile] == ([14] if stopped else [])
        seen.add((balanced, flag == -1.0))

    check()
    assert seen == {(True, True), (True, False), (False, True), (False, False)}


@pytest.mark.unit
@pytest.mark.parametrize(
    ('row', 'code'),
    [
        ({'Time': 100.0}, 13),
        ({'Phi_global': 0.1}, 10),
        ({'P_surf': 0.5}, 15),
        ({'separation': 0.5}, 16),
        ({'runtime': 600.0}, 11),
    ],
    ids=['maximum-time', 'solid', 'escaped', 'roche-limit', 'clock'],
)
def test_other_stops_still_end_a_run_with_a_rejected_solve(
    monkeypatch, patch_statusfile, row, code
):
    """Balanced fluxes of a rejected solve do not end the run; a stop that reads no
    atmosphere flux still does, on the same row, with its own status."""
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)
    h = _handler(_cfg())
    h.loops['total'] = 3
    h.hf_row.update({'F_atm': 0.5, 'atm_converged': -1.0})
    assert terminate.check_termination(h) is False
    assert patch_statusfile == []
    h.hf_row.update(row)
    assert terminate.check_termination(h) is True
    assert [c for _, c in patch_statusfile] == [code]


@pytest.mark.unit
def test_check_escape_triggers_when_pressure_low(patch_statusfile):
    """Escape: surface pressure below stop threshold exits with status 15."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['P_surf'] = 0.5
    assert terminate._check_escape(h) is True
    assert patch_statusfile[-1][1] == 15


@pytest.mark.unit
def test_check_escape_not_triggered_when_pressure_high(patch_statusfile):
    """Escape: high surface pressure keeps simulation running."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['P_surf'] = 5.0
    assert terminate._check_escape(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_separation_triggers_roche_limit(patch_statusfile):
    """Disintegration: separation below Roche limit exits with status 16."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['separation'] = 0.9
    h.hf_row['roche_limit'] = 1.0
    assert terminate._check_separation(h) is True
    assert patch_statusfile[-1][1] == 16


@pytest.mark.unit
def test_check_spinrate_triggers_breakup(patch_statusfile):
    """Disintegration: spin faster than breakup exits with status 16."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['axial_period'] = 4.0
    h.hf_row['breakup_period'] = 5.0
    assert terminate._check_spinrate(h) is True
    assert patch_statusfile[-1][1] == 16


@pytest.mark.unit
def test_check_satellite_triggers_escape_sma(patch_statusfile):
    """Satellite escape: semimajor axis at/above sma_max exits with status 17."""
    cfg = _cfg()
    cfg.params.stop.satellite.enabled = True
    cfg.params.stop.satellite.sma_max = 10.0
    h = _handler(cfg)
    h.hf_row['semimajorax_sat'] = 10.0 * R_earth
    assert terminate._check_satellite(h) is True
    assert patch_statusfile[-1][1] == 17


@pytest.mark.unit
def test_check_satellite_not_triggered_below_escape_sma(patch_statusfile):
    """Satellite escape: semimajor axis comfortably below sma_max keeps the
    simulation running -- edge case for the >= boundary above."""
    cfg = _cfg()
    cfg.params.stop.satellite.enabled = True
    cfg.params.stop.satellite.sma_max = 10.0
    h = _handler(cfg)
    h.hf_row['semimajorax_sat'] = 5.0 * R_earth
    assert terminate._check_satellite(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_satellite_separation_triggers_roche_limit(patch_statusfile):
    """Satellite disintegration: the satellite's own time-averaged
    separation from the planet, below the satellite's own Roche limit,
    exits with status 18.
    """
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['separation_sat'] = 0.9
    h.hf_row['roche_limit_sat'] = 1.0
    assert terminate._check_satellite_separation(h) is True
    assert patch_statusfile[-1][1] == 18


@pytest.mark.unit
def test_check_satellite_separation_not_triggered_outside_roche_limit(patch_statusfile):
    """Edge case for the boundary above: satellite separation comfortably
    outside the satellite's Roche limit keeps the simulation running."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['separation_sat'] = 5.0
    h.hf_row['roche_limit_sat'] = 1.0
    h.hf_row['separation'] = 1.5e11  # ~1 AU; must not leak into this check
    assert terminate._check_satellite_separation(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_satellite_spinrate_triggers_breakup(patch_statusfile):
    """Satellite disintegration: spinning faster than its own breakup
    rate exits with status 18."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['axial_period_sat'] = 4.0
    h.hf_row['breakup_period_sat'] = 5.0
    assert terminate._check_satellite_spinrate(h) is True
    assert patch_statusfile[-1][1] == 18


@pytest.mark.unit
def test_check_satellite_spinrate_not_triggered_above_breakup_period(patch_statusfile):
    """Edge case for the boundary above: satellite spin period
    comfortably longer than its breakup period keeps the simulation
    running."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['axial_period_sat'] = 20.0
    h.hf_row['breakup_period_sat'] = 5.0
    assert terminate._check_satellite_spinrate(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_termination_dispatches_satellite_disintegration_checks(
    monkeypatch, patch_statusfile
):
    """``check_termination`` must actually reach the satellite
    disintegration checks when ``stop.disint_sat.enabled`` is True.
    """
    cfg = _cfg()
    cfg.params.stop.disint_sat.enabled = True
    h = _handler(cfg)
    # Roche check runs first (roche_enabled defaults True); keep it safely
    # unmet so the spin-rate trigger below is what's actually observed.
    h.hf_row['separation_sat'] = 5.0
    h.hf_row['roche_limit_sat'] = 1.0
    h.hf_row['axial_period_sat'] = 4.0
    h.hf_row['breakup_period_sat'] = 5.0
    h.loops['total'] = 5  # satisfy min_iter so exit is allowed
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is True
    assert patch_statusfile[-1][1] == 18


@pytest.mark.unit
def test_check_termination_skips_satellite_roche_check_when_disabled(
    monkeypatch, patch_statusfile
):
    """``disint_sat.roche_enabled=False`` must skip the satellite Roche
    check entirely -- a satellite well within its Roche limit (which
    would otherwise terminate the run) must NOT trigger termination while
    the gate is off.
    """
    cfg = _cfg()
    cfg.params.stop.disint_sat.enabled = True
    cfg.params.stop.disint_sat.roche_enabled = False
    h = _handler(cfg)
    # Deep within the Roche limit -- would trigger if the check ran.
    h.hf_row['separation_sat'] = 0.5
    h.hf_row['roche_limit_sat'] = 1.0
    # Spin safely unmet, so it is not what keeps this from terminating.
    h.hf_row['axial_period_sat'] = 10.0
    h.hf_row['breakup_period_sat'] = 5.0
    h.loops['total'] = 5
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_termination_skips_satellite_spinrate_check_when_disabled(
    monkeypatch, patch_statusfile
):
    """``disint_sat.spin_enabled=False`` must skip the satellite spin-rate
    check entirely -- a satellite spinning faster than its breakup rate
    (which would otherwise terminate the run) must NOT trigger termination
    while the gate is off.
    """
    cfg = _cfg()
    cfg.params.stop.disint_sat.enabled = True
    cfg.params.stop.disint_sat.spin_enabled = False
    h = _handler(cfg)
    # Roche safely unmet, so it is not what keeps this from terminating.
    h.hf_row['separation_sat'] = 5.0
    h.hf_row['roche_limit_sat'] = 1.0
    # Spinning faster than breakup -- would trigger if the check ran.
    h.hf_row['axial_period_sat'] = 4.0
    h.hf_row['breakup_period_sat'] = 5.0
    h.loops['total'] = 5
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_termination_wires_up_satellite_escape_check(monkeypatch, patch_statusfile):
    """The satellite-escape criterion must actually be reachable through
    the top-level ``check_termination`` orchestrator when enabled, not
    just callable in isolation (see ``test_check_satellite_triggers_escape_sma``
    above)."""
    cfg = _cfg()
    cfg.params.stop.satellite.enabled = True
    cfg.params.stop.satellite.sma_max = 10.0
    h = _handler(cfg)
    h.hf_row['semimajorax_sat'] = 10.0 * R_earth
    h.loops['total'] = 5  # satisfy min_iter so exit is allowed
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is True
    assert patch_statusfile[-1][1] == 17


@pytest.mark.unit
def test_check_maxtime_triggers(patch_statusfile):
    """Time limit: exceeding maximum time exits with status 13."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['Time'] = 200.0
    assert terminate._check_maxtime(h) is True
    assert patch_statusfile[-1][1] == 13


@pytest.mark.unit
@pytest.mark.parametrize(
    ('outcome', 'code'),
    [(None, 13), (1.0, 13), (0.0, 13), (-1.0, 21)],
    ids=['no-record', 'solved', 'no-outcome', 'failed'],
)
def test_the_stop_time_in_a_row_with_a_failed_interior_solve_is_an_error(
    monkeypatch, patch_statusfile, outcome, code
):
    """A run stops at its stop time in any case. It is complete only when the interior solved the
    last step; after a failed solve that row holds the interior of an earlier time."""
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)
    h = _handler(_cfg())
    h.loops['total'] = 3
    h.hf_row.pop('interior_converged')
    if outcome is not None:
        h.hf_row['interior_converged'] = outcome
    h.hf_row['Time'] = 99.0
    assert terminate.check_termination(h) is False
    assert patch_statusfile == []
    h.hf_row['Time'] = 100.0
    assert terminate.check_termination(h) is True
    assert [c for _, c in patch_statusfile] == [code]


@pytest.mark.unit
def test_check_mintime_blocks_until_min_elapsed(patch_statusfile):
    """Minimum time: exit is blocked and status 1 written if finished early."""
    cfg = _cfg()
    cfg.params.stop.time.minimum = 10.0
    h = _handler(cfg)
    h.hf_row['Time'] = 5.0
    assert terminate._check_mintime(h, finished=True) is False
    assert patch_statusfile[-1][1] == 1


@pytest.mark.unit
def test_check_mintime_allows_when_above_min(patch_statusfile):
    """Minimum time: when above minimum, allow exit without touching statusfile."""
    cfg = _cfg()
    cfg.params.stop.time.minimum = 1.0
    h = _handler(cfg)
    h.hf_row['Time'] = 2.0
    assert terminate._check_mintime(h, finished=True) is True
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_maxiter_triggers_when_exceeding_limit(patch_statusfile):
    """Iteration cap: exceeding loop limit exits with status 12."""
    cfg = _cfg()
    h = _handler(cfg)
    h.loops['total'] = 6
    assert terminate._check_maxiter(h) is True
    assert patch_statusfile[-1][1] == 12


@pytest.mark.unit
def test_check_miniter_blocks_when_below_minimum(patch_statusfile):
    """Iteration floor: block exit and write status 1 when below minimum loops."""
    cfg = _cfg()
    h = _handler(cfg)
    h.loops['total'] = 1
    assert terminate._check_miniter(h, finished=True) is False
    assert patch_statusfile[-1][1] == 1


@pytest.mark.unit
def test_check_miniter_allows_when_above_minimum(patch_statusfile):
    """Iteration floor: allow exit silently once minimum loop count reached."""
    cfg = _cfg()
    h = _handler(cfg)
    h.loops['total'] = 3
    assert terminate._check_miniter(h, finished=True) is True
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_keepalive_triggers_when_file_missing(monkeypatch, patch_statusfile):
    """Keepalive: missing lockfile forces termination with status 25."""
    cfg = _cfg()
    h = _handler(cfg)
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: False)
    assert terminate._check_keepalive(h) is True
    assert patch_statusfile[-1][1] == 25


@pytest.mark.unit
def test_check_keepalive_returns_false_when_present(monkeypatch, patch_statusfile):
    """Keepalive: existing lockfile leaves simulation running."""
    cfg = _cfg()
    h = _handler(cfg)
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)
    assert terminate._check_keepalive(h) is False
    assert patch_statusfile == []


@pytest.mark.unit
def test_check_termination_non_strict_exits_on_first_success(monkeypatch, patch_statusfile):
    """Non-strict: any single criterion triggers immediate exit and flags."""
    cfg = _cfg()
    h = _handler(cfg)
    h.hf_row['Time'] = 200.0  # triggers max time
    h.loops['total'] = 5  # satisfy min_iter
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)
    assert terminate.check_termination(h) is True
    assert h.finished_both is True
    assert h.finished_prev is True
    assert patch_statusfile[-1][1] == 13


@pytest.mark.unit
def test_check_termination_strict_requires_two_iterations(monkeypatch, patch_statusfile):
    """Strict mode: requires two consecutive satisfied iterations to exit."""
    cfg = _cfg()
    cfg.params.stop.strict = True
    h = _handler(cfg)
    h.loops['total'] = 5  # satisfy min_iter
    h.hf_row['Time'] = 200.0
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    # First pass sets finished_prev but does not exit
    assert terminate.check_termination(h) is False
    assert h.finished_prev is True
    # Second pass with same condition should exit
    assert terminate.check_termination(h) is True
    assert h.finished_both is True
    assert patch_statusfile[-1][1] == 13


@pytest.mark.unit
def test_check_termination_strict_resets_if_condition_lost(monkeypatch, patch_statusfile):
    """Strict mode: losing condition resets finished_prev and continues run."""
    cfg = _cfg()
    cfg.params.stop.strict = True
    h = _handler(cfg)
    h.loops['total'] = 5  # satisfy min_iter
    h.hf_row['Time'] = 200.0
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is False
    # Condition removed
    h.hf_row['Time'] = 0.0
    assert terminate.check_termination(h) is False
    assert h.finished_prev is False
    # No new statusfile entries added beyond initial attempt
    assert patch_statusfile[-1][1] == 13


@pytest.mark.unit
def test_check_termination_maxtime_vs_escape(monkeypatch, patch_statusfile):
    """When volatile escape and the maximum-time limit are both satisfied on
    the same iteration, the recorded status is the maximum simulation time.

    Here, we check that time limit (code 13) outranks escape (code 15).
    """
    cfg = _cfg()  # strict=False
    h = _handler(cfg)
    h.hf_row['P_surf'] = 0.5  # below p_stop=1.0 -> escape fires (code 15)
    h.hf_row['Time'] = 200.0  # above maximum=100.0 -> max time fires (code 13)
    h.loops['total'] = 5  # satisfy min_iter so exit is allowed
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is True
    codes = [code for _, code in patch_statusfile]
    assert codes[-1] == 13
    assert 15 not in codes


@pytest.mark.unit
def test_check_termination_maxtime_vs_solid(monkeypatch, patch_statusfile):
    """When solidification and the maximum-time limit are both satisfied on
    the same iteration, the recorded status is the maximum simulation time.

    Here, we check that time limit (code 13) outranks solidification (code 10)
    """
    cfg = _cfg()  # strict=False
    h = _handler(cfg, phi_global=0.2)  # below phi_crit=0.3 -> solid fires (10)
    h.hf_row['P_surf'] = 50.0  # keep escape from firing
    h.hf_row['Time'] = 200.0  # above maximum -> max time would fire (13)
    h.loops['total'] = 5
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is True
    codes = [code for _, code in patch_statusfile]
    assert codes[-1] == 13
    assert 10 not in codes


@pytest.mark.unit
def test_check_termination_radeqm_vs_escape(monkeypatch, patch_statusfile):
    """When volatile escape and the energy-balance criterion are both satisfied on
    the same iteration, the recorded status is the energy-balance code.

    Here, we check that radeqm (code 14) outranks escape (code 15).
    """
    cfg = _cfg()  # strict=False
    h = _handler(cfg)
    h.hf_row['F_atm'] = 1.0
    h.hf_row['F_tidal'] = 1.0  # radeqm fires (14)
    h.hf_row['P_surf'] = 0.5  # below p_stop=1.0 -> escape fires (15)
    h.loops['total'] = 5
    monkeypatch.setattr(terminate.os.path, 'exists', lambda _: True)

    assert terminate.check_termination(h) is True
    codes = [code for _, code in patch_statusfile]
    assert codes[-1] == 14
    assert 15 not in codes


class TestPrintTerminationCriteria:
    """print_termination_criteria: summary logging of active stop conditions."""

    def test_logs_active_criteria_and_warns_on_prevent_warming(self, caplog):
        """The summary lists every stop criterion and, when
        planet.prevent_warming is set, re-emits the monotonic-cooling advisory
        into the run log (where the config-load advisory would otherwise be
        missed)."""
        import logging

        cfg = _cfg()
        cfg.planet.prevent_warming = True
        with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.terminate'):
            terminate.print_termination_criteria(cfg)
        text = caplog.text
        assert 'Active termination criteria' in text
        # Each configured criterion is named in the summary.
        assert 'Solidification' in text and 'Maximum loops' in text
        # prevent_warming=True must surface the advisory.
        assert 'prevent_warming = true' in text

    def test_no_prevent_warming_advisory_when_disabled(self, caplog):
        """With prevent_warming False (the default), the advisory is suppressed
        while the criteria summary is still emitted."""
        import logging

        cfg = _cfg()  # planet.prevent_warming defaults to False
        with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.terminate'):
            terminate.print_termination_criteria(cfg)
        text = caplog.text
        assert 'Active termination criteria' in text
        # Discrimination: the advisory is gated on the flag, not always emitted.
        assert 'prevent_warming = true' not in text


@pytest.fixture
def real_statusfile(patch_statusfile, monkeypatch):
    """Write the real status file; the stop tests read it back."""
    from proteus.utils.helper import UpdateStatusfile

    monkeypatch.setattr(terminate, 'UpdateStatusfile', UpdateStatusfile)


def _stop_case(tmp_path, hf_all, hf_row, module='dummy'):
    """A handler whose helpfile ends on hf_all and holds hf_row, and its data folder."""
    import pandas as pd

    data = tmp_path / 'data'
    data.mkdir()
    handler = SimpleNamespace(
        config=SimpleNamespace(interior_energetics=SimpleNamespace(module=module)),
        hf_all=pd.DataFrame(hf_all),
        hf_row=hf_row,
        directories={'output': str(tmp_path), 'output/data': str(data)},
        finished_prev=False,
        finished_both=False,
    )
    return handler, data


@pytest.mark.usefixtures('real_statusfile')
def test_the_stop_returns_to_the_last_row_and_names_its_cause(tmp_path, caplog):
    """The stop writes status 19, puts the last helpfile row back as hf_row, marks the run
    so its interior state is not written, moves aside the interior snapshot the dropped
    step wrote, and logs the O the solve sees and its threshold."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.helper import ReadStatus, format_subyear_time
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(
        tmp_path,
        dict(Time=[1.0, 2.0], O_kg_total=[5e7, 2e6]),
        dict(Time=3.0, O_kg_total=9.99e5),
        'aragog',
    )
    kept, ahead = (data / (format_subyear_time(t) + '_int.nc') for t in (2.0, 3.0))
    kept.write_bytes(b'kept')
    ahead.write_bytes(b'ahead')
    for t in (-1, 2, 3):
        (data / f'{t}.sflux').write_text(str(t))
    with caplog.at_level('WARNING'):
        stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert ReadStatus(tmp_path) == 19
    assert handler.finished_both and handler.finished_prev and handler.o_trace_stop
    assert handler.hf_row == dict(Time=2.0, O_kg_total=2e6)
    assert kept.read_bytes() == b'kept' and not ahead.exists()
    assert (data / (ahead.name + '.incomplete')).read_bytes() == b'ahead'
    assert sorted(f.name for f in data.glob('*sflux*')) == [
        '-1.sflux',
        '2.sflux',
        '3.sflux.incomplete',
    ]
    text = caplog.text
    assert 'the solve sees' in text and 'from_O_budget' in text and '9.990e+05' in text
    assert 'prevent_desaturation' in text
    assert '1.0e+06' in text


@pytest.mark.usefixtures('real_statusfile')
def test_a_failed_move_does_not_hide_the_stop(tmp_path, caplog):
    """A snapshot that cannot be moved aside is logged; status 19 and the finished flags
    are still written."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.helper import ReadStatus, format_subyear_time
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(
        tmp_path, dict(Time=[2.0], O_kg_total=[2e6]), dict(Time=3.0), 'aragog'
    )
    (data / (format_subyear_time(3.0) + '_int.nc')).write_bytes(b'ahead')
    with patch('os.rename', side_effect=OSError('read-only')), caplog.at_level('WARNING'):
        stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert ReadStatus(tmp_path) == 19
    assert handler.finished_both and handler.o_trace_stop
    assert 'read-only' in caplog.text


@pytest.mark.usefixtures('real_statusfile')
def test_the_stop_moves_aside_a_spectrum_newer_than_the_kept_one(tmp_path):
    """The kept row reads the spectrum of its star_spec_time (400.6996 yr, a name rounded up to
    400.7); a spectrum the dropped step wrote in the same whole year (400.9 yr) moves aside."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(
        tmp_path,
        dict(Time=[400.8], star_spec_time=[400.6996], star_spec_dist=[1.5e11]),
        dict(Time=400.9, star_spec_time=400.9, star_spec_dist=1.5e11),
    )
    for t in (-1, 400, '400p700', '400p900'):
        (data / f'{t}.sflux').write_text(str(t))
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert sorted(f.name for f in data.iterdir()) == [
        '-1.sflux',
        '400.sflux',
        '400p700.sflux',
        '400p900.sflux.incomplete',
    ]
    assert handler.hf_row['star_spec_time'] == pytest.approx(400.6996)


@pytest.mark.usefixtures('real_statusfile')
def test_the_stop_after_a_resume_of_an_older_run_keeps_its_spectra(tmp_path):
    """A helpfile of an older run has no time of the spectrum; a resume reads its columns as 0.
    The stop then counts from the time of the kept row (400.8 yr): the spectra of 10 and 400 yr
    stay, and that of the dropped step (400.9 yr) moves aside."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(
        tmp_path,
        dict(Time=[10.0, 400.8], star_spec_time=[0.0, 0.0], star_spec_dist=[0.0, 0.0]),
        dict(Time=400.9, star_spec_time=400.9, star_spec_dist=1.5e11),
    )
    for t in (10, 400, '400p900'):
        (data / f'{t}.sflux').write_text(str(t))
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    left = sorted(f.name for f in data.iterdir())
    assert left == ['10.sflux', '400.sflux', '400p900.sflux.incomplete']
    assert handler.hf_row['Time'] == pytest.approx(400.8)  # the kept row, not the dropped step


@pytest.mark.usefixtures('real_statusfile')
def test_a_stop_in_the_first_loops_keeps_the_spectrum_of_the_start(tmp_path):
    """The rows of the first loops have the time 0 and read the spectrum of 1 yr. A stop in the
    first step after them (1 yr) leaves the file of that spectrum in place."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    spectrum = dict(star_spec_time=1.0, star_spec_dist=1.5e11)
    handler, data = _stop_case(
        tmp_path, [dict(Time=0.0, **spectrum)] * 3, dict(Time=1.0, **spectrum)
    )
    (data / '1p000.sflux').write_text('kept')
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert [f.name for f in data.iterdir()] == ['1p000.sflux']
    assert handler.hf_row == dict(Time=0.0, **spectrum)


@pytest.mark.usefixtures('real_statusfile')
def test_the_stop_moves_aside_a_tides_file_of_the_dropped_step(tmp_path):
    """Obliqua names its file by the whole year of the step (%.0f): the kept row at 500.6
    yr owns 501_obliqua.nc, and the dropped step at 501.6 yr wrote 502_obliqua.nc, which
    moves aside; older files stay."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(tmp_path, dict(Time=[500.6]), dict(Time=501.6))
    for t in (499, 501, 502):
        (data / f'{t}_obliqua.nc').write_text(str(t))
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert sorted(f.name for f in data.iterdir()) == [
        '499_obliqua.nc',
        '501_obliqua.nc',
        '502_obliqua.nc.incomplete',
    ]
    assert (data / '502_obliqua.nc.incomplete').read_text() == '502'


@pytest.mark.usefixtures('real_statusfile')
def test_a_tides_file_of_the_same_whole_year_as_the_kept_row_stays(tmp_path):
    """A dropped step at 500.9 yr after the kept row at 500.6 yr writes 501_obliqua.nc, the
    name of the kept row, over it: the stop leaves the file, which holds the dropped state."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    handler, data = _stop_case(tmp_path, dict(Time=[500.6]), dict(Time=500.9))
    (data / '499_obliqua.nc').write_text('499')
    (data / '501_obliqua.nc').write_text('dropped')
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert sorted(f.name for f in data.iterdir()) == ['499_obliqua.nc', '501_obliqua.nc']
    assert (data / '501_obliqua.nc').read_text() == 'dropped'
