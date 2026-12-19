"""Slow test: a run stopped on a giant impact resumes without losing the re-melt.

The interior writes its snapshot while a step is solved, which is before the
impacts falling in that step are applied at the end of it. A run stopped on
such a step leaves a snapshot of the mantle from before the re-melt beside a
helpfile row that already carries the impact's mass and orbit. Resuming from
that pair would restore a mantle the impact had melted while treating the
impact as already applied, so the stale snapshot is discarded and the resume
walks back to the last step that has a complete pair, applying the impact
again in full.

Nothing lighter reaches this. Only Aragog writes an interior snapshot, so on
the dummy interior the discard returns immediately and
``select_resumable_snapshot`` has no interior half to walk back over: the
whole mechanism is invisible. This file therefore runs the real Aragog
interior across a scheduled impact, stops on it, and resumes, with nothing in
the resume path mocked. That is what puts it in the slow tier.

Contract clauses exercised:

- The step that lands the impact leaves no interior snapshot of its own,
  while the snapshot from the previous step survives to be resumed from.
- The resume is not told where to land. ``select_resumable_snapshot`` runs
  unmocked, finds the trailing row unbacked, and truncates the helpfile to
  the last complete pair.
- The impact is applied exactly once across the two legs, in the ledger the
  resume reads back and in the planet mass the configuration carries.
- The mantle the resumed run carries forward is the one the impact melted,
  not the cooler one the discarded snapshot held.

Aragog starts with a uniform mantle temperature and uses a coarse EOS table.
The oxygen test uses CALLIOPE to set the initial oxygen inventory. It checks
that the resumed run and an uninterrupted run each add the delivered oxygen
once. The dummy atmosphere writes no ``_atm.nc``, so the interior snapshot
determines which step the run can resume from.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config._interior import default_rtol
from proteus.utils.constants import M_earth
from proteus.utils.data import download_sufficient_data

# Slow integration tier: two consecutive Aragog simulation legs testing
# accretion resume behavior within the 3600 s timeout.
pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

CONFIG = PROTEUS_ROOT / 'input' / 'dummy.toml'

# Time of the single scheduled impact [yr]. The first leg stops here, so the
# impact lands on the last step the run takes and its snapshot is the one a
# resume would otherwise reach for.
IMPACT_TIME = 3.0e2

# Mass the impactor delivers [M_earth]. A dry impactor carries no volatiles,
# so all of it is rock and the expected ledger value is exact.
DELIVERED = 0.1

# Stop time for the resumed leg [yr]. Far enough past the impact for the
# mantle it melted to be carried forward over several steps, close enough to
# keep the second leg to a handful of Aragog solves.
LEG2_STOP_TIME = 5.0e2

# Step limits [yr]. The ceiling is a third of the impact time, so the run
# takes several steps to reach the impact and the step before it carries a
# snapshot of its own for the resume to land on.
DT_INITIAL = 1.0e2
DT_MINIMUM = 1.0e1
DT_MAXIMUM = 1.0e2

# Melting-curve folder in FWL_DATA. Required because the dummy structure
# module selects the shipped EOS rather than the PALEOS tables Zalmoxis
# generates, and Aragog refuses to guess a melting curve for it.
MELTING_DIR = 'Monteux-600'

# Initial mantle temperature [K]. Hot enough that the whole mantle starts
# molten on this planet, which the run itself confirms below, and hot enough
# that re-applying it at the impact adds heat rather than removing it.
TSURF_INIT = 4000.0

# Interior EOS table resolution. Coarse on purpose: the table is regenerated
# for the grown planet at the impact, and this test reads which snapshot a
# resume takes rather than the table's own accuracy.
LOOKUP_NP = 150
LOOKUP_NS = 60


def _config_with_output_path(output_dir):
    """Write a copy of the dummy config that already names its output path.

    Building the runner from a config that carries the run directory avoids a
    second ``init_directories`` call.
    """
    text = CONFIG.read_text()
    patched = text.replace('path = "auto"', f'path = "{output_dir}"', 1)
    assert patched != text, 'dummy config no longer carries the auto output path'
    destination = output_dir.parent / f'{output_dir.name}_config.toml'
    destination.write_text(patched)
    return destination


def _make_runner(output_dir, stop_time):
    """Build an Aragog runner with one giant impact scheduled.

    Parameters
    ----------
    output_dir : pathlib.Path
        Run directory, shared by both legs so the second resumes the first.
    stop_time : float
        Maximum simulation time for this leg [yr].

    Returns
    -------
    Proteus
        Configured runner; the caller starts it.
    """
    runner = Proteus(config_path=_config_with_output_path(output_dir))

    runner.config.interior_energetics.module = 'aragog'
    runner.config.interior_energetics.rtol = default_rtol('aragog')
    runner.config.interior_struct.melting_dir = MELTING_DIR
    # Use isothermal initial temperature profile at TSURF_INIT to ensure
    # the mantle is fully molten upon impact remelt without iterative root-finding.
    runner.config.planet.temperature_mode = 'isothermal'
    runner.config.planet.tsurf_init = TSURF_INIT

    # Use coarse EOS lookup grid to accelerate interior table generation across
    # post-impact planet mass changes while preserving trajectory invariants.
    runner.config.interior_struct.zalmoxis.lookup_nP = LOOKUP_NP
    runner.config.interior_struct.zalmoxis.lookup_nS = LOOKUP_NS

    runner.config.params.stop.solid.enabled = False
    runner.config.params.stop.time.minimum = 0.0
    runner.config.params.stop.time.maximum = stop_time
    runner.config.params.stop.iters.minimum = 1
    runner.config.params.stop.iters.maximum = 200

    runner.config.params.dt.initial = DT_INITIAL
    runner.config.params.dt.minimum = DT_MINIMUM
    runner.config.params.dt.maximum = DT_MAXIMUM

    # A snapshot on every iteration, so the impact step writes one and the
    # step before it leaves the pair the resume falls back to.
    runner.config.params.out.write_mod = 1
    runner.config.params.out.dt_write_rel = 0.0
    # None, not 0: the schema reads 0 as "plot once at completion", and the
    # end-of-run block only skips plotting when this is None.
    runner.config.params.out.plot_mod = None
    # Loose files, not tar archives, so the snapshots this test reads stay
    # where the interior wrote them.
    runner.config.params.out.archive_mod = 'none'

    runner.config.accretion.module = 'dummy'
    runner.config.accretion.dummy.num_impacts = 1
    runner.config.accretion.dummy.mass_accreted = DELIVERED
    runner.config.accretion.dummy.time_last = IMPACT_TIME
    runner.config.accretion.dummy.timescale = 3.0e3
    runner.config.accretion.dummy.eccentricity = 0.05
    runner.config.accretion.impactor_volatiles = 'dry'

    return runner


def _snapshot_times(output_dir):
    """Simulation times of the interior snapshots on disk [yr], ascending."""
    times = []
    for path in (output_dir / 'data').glob('*_int.nc'):
        stem = path.name.split('_int.nc')[0]
        try:
            times.append(round(float(stem.replace('p', '.'))))
        except ValueError:
            continue
    return sorted(times)


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_a_run_stopped_on_an_impact_resumes_from_before_it(tmp_path):
    """A resumed run re-applies the impact its last snapshot no longer described.

    Physical scenario: a magma-ocean planet takes one giant impact, which
    delivers rock and re-melts the mantle, and the run stops on that step. A
    second process resumes the run from the output directory, as
    ``proteus start -r`` does.

    Verifies, on the leg that stops on the impact:
    - The last stored row is the impact row, carrying the delivered rock.
    - No interior snapshot remains for that time, because the one the step
      wrote describes the mantle from before the re-melt.
    - An earlier snapshot survives, so the run is left resumable rather than
      stripped of its interior state.
    - The re-melt heated the mantle, which is what makes the discarded
      snapshot stale rather than merely redundant.

    Verifies, on the resumed leg:
    - The run advances past the impact time and stores no duplicate times, so
      the truncated rows were recomputed rather than appended alongside.
    - The impact is applied exactly once across both legs, in the accreted
      rock ledger and in the planet mass the configuration carries.
    - The mantle starts fully molten, so re-applying the initial condition at
      the impact is a re-melt rather than a cooling reset.
    - The mantle carried past the impact is hotter than the mantle before it,
      in a run that cools on every other step. A resume that had loaded the
      discarded snapshot would continue from the cooler pre-re-melt state
      while the helpfile row claimed the impact had landed, so this is the
      check that the walk-back happened.
    - The resumed leg discards its own impact-step snapshot in turn, so the
      behaviour is a property of the step rather than of the first run.
    """
    outdir = tmp_path / 'accretion_resume'
    outdir.mkdir()

    leg1 = _make_runner(outdir, IMPACT_TIME)
    mass_before = float(leg1.config.planet.mass_tot)

    # Aragog needs its lookup tables and melting curves. Fetch them here
    # rather than during the run, which is started offline so a slow network
    # cannot stall the solve.
    leg1.config.params.offline = False
    try:
        download_sufficient_data(leg1.config)
    finally:
        leg1.config.params.offline = True

    leg1.start(resume=False, offline=True)
    stored = leg1.hf_all.copy()

    # The first leg stopped on the impact, so the impact row is the last one
    # and the snapshot beside it is the stale one. Without this the checks
    # below would be about an ordinary trailing row.
    assert float(stored.iloc[-1]['Time']) == pytest.approx(IMPACT_TIME, rel=0, abs=1.0), (
        f'first leg ended at {float(stored.iloc[-1]["Time"]):.6e} yr, not on the '
        f'impact at {IMPACT_TIME:.6e} yr; the resume would not start from an impact step'
    )
    delivered_kg = DELIVERED * M_earth
    assert float(stored.iloc[-1]['M_accreted_rock']) == pytest.approx(delivered_kg, rel=1e-6), (
        'the last stored row does not carry the impactor rock, so the impact '
        'did not land on the step the run stopped on'
    )

    # A resumable history needs more rows than the initialisation loops write.
    assert len(stored) > leg1.loops['init_loops'] + 1, (
        f'first leg produced only {len(stored)} rows, too short to resume from'
    )

    # Ensure no snapshot was retained on the impact step and an earlier
    # pre-impact snapshot remains available for resume.
    impact_step_key = round(float(stored.iloc[-1]['Time']))
    snapshots = _snapshot_times(outdir)
    assert impact_step_key not in snapshots, (
        f'the impact step kept its interior snapshot (times on disk: {snapshots}); '
        'a resume would load a mantle the impact had already melted'
    )
    assert any(time < IMPACT_TIME for time in snapshots), (
        f'no interior snapshot older than the impact survived (times on disk: '
        f'{snapshots}); the run has nothing to walk back to'
    )

    # Verify the initial condition starts with a fully molten mantle (Phi_global = 1)
    # so the subsequent impact remelt injects heat.
    assert float(stored.iloc[0]['Phi_global']) == pytest.approx(1.0, rel=1e-9), (
        f'the mantle starts at melt fraction {float(stored.iloc[0]["Phi_global"]):.4f}, '
        f'so {TSURF_INIT:.0f} K is not molten for this planet and the impact would '
        'reset it to a state that is not a magma ocean'
    )

    # Verify the mantle cools prior to the impact and experiences a temperature
    # jump upon impact remelt across the last pre-impact steps.
    t_magma = stored['T_magma'].to_numpy()
    cooling_before = t_magma[len(stored) - 4 : len(stored) - 1]
    assert np.all(np.diff(cooling_before) < 0.0), (
        f'the mantle was not cooling into the impact (last pre-impact values '
        f'{np.round(cooling_before, 1).tolist()} K), so a warming step is not '
        'the anomaly this test reads it as'
    )
    assert t_magma[-1] > t_magma[-2], (
        f'the impact step ended at {t_magma[-1]:.1f} K against {t_magma[-2]:.1f} K '
        'before it, so the re-melt added no heat and the resume checks below '
        'could not tell the two mantles apart'
    )
    pre_impact_T = float(t_magma[-2])

    # The impact row keeps the landing step's non-zero energy increments and
    # unclipped molten melt-state values from the re-melt.
    impact_row = stored.iloc[-1]
    assert float(impact_row['step_dE_state_heat_J']) != 0.0, (
        'step_dE_state_heat_J was zeroed by the structure solve'
    )
    assert float(impact_row['step_dE_F_int_J']) != 0.0, (
        'step_dE_F_int_J was zeroed by the structure solve'
    )
    assert float(impact_row['step_dE_F_cmb_J']) != 0.0, (
        'step_dE_F_cmb_J was zeroed by the structure solve'
    )
    assert np.isfinite(float(impact_row['step_solver_residual_J'])), (
        'step_solver_residual_J is not finite'
    )
    assert float(impact_row['Phi_global']) == pytest.approx(1.0, rel=1e-6)
    assert float(impact_row['T_magma']) == pytest.approx(TSURF_INIT, abs=1.0)

    # Resume. Nothing in the resume path is mocked: the walk-back is
    # select_resumable_snapshot reading what the first leg left on disk.
    leg2 = _make_runner(outdir, LEG2_STOP_TIME)
    leg2.start(resume=True, offline=True)
    resumed = leg2.hf_all

    times = resumed['Time'].to_numpy()
    assert times.max() > IMPACT_TIME, (
        f'the resumed run ended at {times.max():.6e} yr, no further than the '
        'impact; nothing was carried past the re-melt'
    )
    # The truncated rows were recomputed in place. A resume that appended
    # instead would leave two rows at the same time.
    evolution = times[times > 0.0]
    assert len(np.unique(evolution)) == len(evolution), (
        'the resumed helpfile stores a simulation time twice, so the rows the '
        'resume walked back over were appended rather than recomputed'
    )

    # The impact landed exactly once across both legs.
    ledger = resumed['M_accreted_rock'].fillna(0.0).to_numpy()
    assert np.all(np.diff(ledger) >= 0.0), 'the accreted-rock ledger must not decrease'
    assert ledger[-1] == pytest.approx(delivered_kg, rel=1e-6), (
        f'the run ended with {ledger[-1]:.6e} kg of accreted rock against the '
        f'{delivered_kg:.6e} kg one impact delivers; the resume applied it '
        'twice or not at all'
    )
    # Discrimination: applying it on both legs would double the ledger, which
    # is five orders of magnitude outside the tolerance above.
    assert abs(2.0 * delivered_kg - ledger[-1]) > 0.5 * delivered_kg
    assert float(leg2.config.planet.mass_tot) == pytest.approx(
        mass_before + DELIVERED, rel=1e-6
    ), (
        f'the resumed run carries {float(leg2.config.planet.mass_tot):.6f} M_earth '
        f'against the {mass_before + DELIVERED:.6f} M_earth one impact grows the '
        'planet to; the restored mass and the re-applied impact do not agree'
    )

    # Verify that the post-impact evolution evolves from the re-melted mantle,
    # exceeding the pre-impact temperature throughout the post-impact phase.
    post_impact = resumed[resumed['Time'] >= IMPACT_TIME]
    assert len(post_impact) > 1, (
        'the resumed run stored no row past the impact step, so nothing was '
        'evolved from the mantle the impact melted'
    )
    warmest_after = float(post_impact['T_magma'].max())
    assert warmest_after > pre_impact_T, (
        f'the mantle never rose above {pre_impact_T:.1f} K after the impact '
        f'(warmest row {warmest_after:.1f} K), so the resumed run kept cooling '
        'the mantle from before the re-melt instead of the one the impact melted'
    )

    # Verify the resumed run discards its own impact-step snapshot when landing
    # an impact during the resumed leg.
    resumed_impact_row = int(np.argmax(np.diff(ledger) > 0.0)) + 1
    resumed_impact_key = round(float(times[resumed_impact_row]))
    resumed_snapshots = _snapshot_times(outdir)
    assert resumed_impact_key not in resumed_snapshots, (
        f'the resumed run left a snapshot at the impact time (times on disk: '
        f'{resumed_snapshots}); a second restart would resume from a stale mantle'
    )
    assert any(time > IMPACT_TIME for time in resumed_snapshots), (
        f'the resumed run wrote no snapshot past the impact (times on disk: '
        f'{resumed_snapshots}), so a further restart would have to recompute '
        'the impact a third time'
    )


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_accretion_resume_matches_uninterrupted_run(tmp_path):
    """A run stopped and resumed past an impact reproduces the uninterrupted state.

    Contract clause: resuming a run that experienced an impact restores the
    consistent post-impact state by walking back over the stale pre-impact
    snapshot and re-applying the impact. At the end of the simulation, the
    resumed run must match an uninterrupted run across its interior mass,
    planet mass, magma temperature, and delivered impact count.

    Verifies:
    - The dummy structure mass M_int_struct grows by the impactor rock and
      matches across the resume.
    - M_int in the resumed run matches the uninterrupted run.
    - M_planet in the resumed run matches the uninterrupted run.
    - T_magma in the resumed run matches the uninterrupted run within 2 K.
    - Accreted rock mass and impact count match across both runs.
    """
    dir_uninterrupted = tmp_path / 'uninterrupted'
    dir_uninterrupted.mkdir()

    runner_a = _make_runner(dir_uninterrupted, LEG2_STOP_TIME)
    runner_a.config.params.offline = False
    try:
        download_sufficient_data(runner_a.config)
    finally:
        runner_a.config.params.offline = True
    runner_a.start(resume=False, offline=True)

    dir_resumed = tmp_path / 'resumed'
    dir_resumed.mkdir()

    runner_b1 = _make_runner(dir_resumed, IMPACT_TIME)
    runner_b1.start(resume=False, offline=True)

    runner_b2 = _make_runner(dir_resumed, LEG2_STOP_TIME)
    runner_b2.start(resume=True, offline=True)

    row_a = runner_a.hf_all.iloc[-1]
    row_b = runner_b2.hf_all.iloc[-1]

    # Simulation times match
    assert float(row_b['Time']) == pytest.approx(float(row_a['Time']), abs=1.0)

    # Interior and planet mass match within machine precision
    assert float(row_b['M_int']) == pytest.approx(float(row_a['M_int']), rel=1e-9)
    assert float(row_b['M_planet']) == pytest.approx(float(row_a['M_planet']), rel=1e-9)

    # Magma temperature matches uninterrupted cooling trajectory within 2 K
    assert float(row_b['T_magma']) == pytest.approx(float(row_a['T_magma']), abs=2.0)

    # Exactly one impact landed in both runs with identical delivered rock mass
    delivered_kg = DELIVERED * M_earth
    assert float(row_a['M_accreted_rock']) == pytest.approx(delivered_kg, rel=1e-6)
    assert float(row_b['M_accreted_rock']) == pytest.approx(delivered_kg, rel=1e-6)

    impacts_a = int((runner_a.hf_all['M_accreted_rock'].diff() > 0.0).sum())
    impacts_b = int((runner_b2.hf_all['M_accreted_rock'].diff() > 0.0).sum())
    assert impacts_a == 1
    assert impacts_b == 1

    # The dummy structure grows by the rock alone, though Aragog sets M_int; the resume keeps it
    hf_a, init = runner_a.hf_all, runner_a.loops['init_loops']
    d_struct = hf_a['M_int_struct'].iloc[-1] - hf_a['M_int_struct'].iloc[init]
    d_rock = hf_a['M_accreted_rock'].iloc[-1] - hf_a['M_accreted_rock'].iloc[init]
    assert d_struct == pytest.approx(d_rock, rel=1e-12)
    assert float(row_b['M_int_struct']) == pytest.approx(
        float(row_a['M_int_struct']), rel=1e-12
    )


@pytest.mark.slow
def test_accretion_resume_with_sparse_snapshots_completes_past_impact(tmp_path, caplog):
    """Resumed run with write_mod=2 completes past an impact on a non-snapshot step.

    When write_mod > 1, the step landing the impact does not write an interior
    snapshot. A resumed run must not attempt to load a missing snapshot at the
    impact time during structure solving.
    """
    outdir = tmp_path / 'sparse_resume'
    outdir.mkdir()

    # Configure write_mod=2 so odd steps write no snapshot.
    # Leg 1 stops at 200 yr; resumed leg 2 lands the impact at 250 yr on an odd step.
    impact_time = 2.5e2
    leg1_stop_time = 2.0e2
    leg1 = _make_runner(outdir, leg1_stop_time)
    leg1.config.accretion.dummy.time_last = impact_time
    leg1.config.params.out.write_mod = 2
    leg1.config.params.offline = False
    try:
        download_sufficient_data(leg1.config)
    finally:
        leg1.config.params.offline = True
    leg1.start(resume=False, offline=True)

    assert leg1.hf_all['Time'].max() < impact_time, (
        f'Leg 1 was expected to stop before impact at {impact_time:.0f} yr'
    )

    # Resume past the impact on a non-snapshot step; verify the impact is applied without error.
    leg2 = _make_runner(outdir, LEG2_STOP_TIME)
    leg2.config.accretion.dummy.time_last = impact_time
    leg2.config.params.out.write_mod = 2
    caplog.clear()
    leg2.start(resume=True, offline=True)

    assert 'discarded the interior snapshot' not in caplog.text, (
        'Expected non-snapshot impact step: discard_preimpact_snapshot must not be called'
    )

    assert leg2.hf_all['M_accreted_rock'].iloc[-1] > 0.0, (
        'Expected impact to land in resumed leg 2 with M_accreted_rock > 0'
    )
    snapshots = _snapshot_times(outdir)
    assert round(impact_time) not in snapshots, (
        f'expected no snapshot at {impact_time:.0f} yr with write_mod=2 (found {snapshots})'
    )

    times = leg2.hf_all['Time'].to_numpy()
    assert times.max() > impact_time, (
        f'Resumed run failed to advance past impact at {impact_time:.1f} yr'
    )


def test_aragog_refuses_archived_impact_snapshot_without_earlier_state(tmp_path):
    """The first usable row lands an impact after the archive takes the initial state."""
    import tarfile

    output = tmp_path / 'landing'
    output.mkdir()
    run = _make_runner(output, LEG2_STOP_TIME)
    run.config.params.out.write_mod = 3
    run.config.params.out.archive_mod = 4
    run.config.params.stop.iters.maximum = 6
    run.config.accretion.dummy.time_last = 200.0
    download_sufficient_data(run.config)
    run.start(resume=False, offline=True)

    assert run.hf_all.iloc[-1]['Time'] == pytest.approx(200)
    assert run.hf_all.iloc[-1]['step_dE_impact_J'] > 0
    with tarfile.open(output / 'data/data.tar') as archive:
        assert {n for n in archive.getnames() if n.endswith('_int.nc')} == {
            '0p000_int.nc',
            '200p000_int.nc',
        }

    history = output / 'runtime_helpfile.csv'
    before = history.read_bytes()
    resumed = _make_runner(output, LEG2_STOP_TIME)
    resumed.config.accretion.dummy.time_last = 200.0
    with pytest.raises(RuntimeError, match='200.*re-melt.*earlier'):
        resumed.start(resume=True, offline=True)
    assert history.read_bytes() == before
    assert (output / 'data/200p000_int.nc').is_file()


def _oxygen_runner(output_dir, stop_time):
    """Use a seeded oxygen budget with one oxygen-bearing impact and no atmospheric loss."""
    runner = _make_runner(output_dir, stop_time)
    cfg = runner.config
    cfg.outgas.module = 'calliope'
    cfg.planet.fO2_source = 'from_O_budget'
    cfg.planet.elements.O_mode = 'ic_chemistry'
    cfg.planet.elements.O_seed_at = 'reference'
    cfg.planet.elements.H_mode = 'oceans'
    cfg.planet.elements.H_budget = 0.5
    cfg.planet.elements.C_mode = 'kg'
    cfg.planet.elements.C_budget = 2.73e20
    cfg.planet.elements.N_budget = 0.0
    cfg.planet.elements.S_budget = 0.0
    cfg.accretion.dummy.mass_accreted = 0.01
    cfg.accretion.impactor_volatiles = 'ppmw'
    cfg.accretion.impactor_O_ppmw = 100.0
    cfg.accretion.atmloss_module = None
    cfg.escape.dummy.rate = 0.0
    return runner


def _check_oxygen_rows(rows, seed, delivered):
    """Check the oxygen mass in kg on each side of the impact at IMPACT_TIME in yr."""
    time = rows['Time'].to_numpy()
    landed = time >= IMPACT_TIME
    assert (time == IMPACT_TIME).sum() == 1
    assert (time < IMPACT_TIME).any()
    assert np.isfinite(seed) and seed > 0.0 and delivered > 1e-10 * seed
    np.testing.assert_array_equal(rows['n_impacts_applied'], landed.astype(float))
    np.testing.assert_allclose(rows['O_kg_seed'], seed, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        rows['O_kg_total'], seed + delivered * landed, rtol=1e-12, atol=0
    )


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_replayed_impact_adds_oxygen_once_to_the_seeded_budget(tmp_path):
    """A restart must restore the pre-impact oxygen total and credit one delivery."""
    output = tmp_path / 'resumed'
    first = _oxygen_runner(output, IMPACT_TIME)
    download_sufficient_data(first.config)
    first.start(resume=False, offline=True)
    assert first.hf_all['Time'].iloc[-1] == pytest.approx(IMPACT_TIME)
    seed = float(first.hf_all['O_kg_seed'].iloc[-2])
    delivered = 0.01 * M_earth * 100.0 / 1e6
    _check_oxygen_rows(first.hf_all, seed, delivered)

    resumed = _oxygen_runner(output, LEG2_STOP_TIME)
    resumed.start(resume=True, offline=True)
    log = (output / 'proteus_01.log').read_text()
    assert log.count('to replay impacts at') == 1
    assert log.count('Giant impact at t =') == 1
    whole = _oxygen_runner(tmp_path / 'whole', LEG2_STOP_TIME)
    whole.start(resume=False, offline=True)
    for run in (resumed, whole):
        assert (run.hf_all['Time'] > IMPACT_TIME).any()
        _check_oxygen_rows(run.hf_all, seed, delivered)
    for key in ('Time', 'O_kg_seed', 'O_kg_total', 'n_impacts_applied'):
        np.testing.assert_allclose(resumed.hf_all[key], whole.hf_all[key], rtol=1e-12, atol=0)
