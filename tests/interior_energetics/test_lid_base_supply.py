"""The supply law of the lid base: ``lid_base_supply`` and ``lid_crystal_retention``.

Invariants: Aragog gets the two options if and only if the law is on, a config that Aragog
would refuse at setup is refused at load, a resume keeps the law of the run, and
``lid_stop_with_melt`` is 0 or 1 in every row.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import tomlkit

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.config._interior import Aragog, Interior, Rheology  # noqa: E402
from proteus.interior_energetics.aragog import AragogRunner, _lid_out  # noqa: E402
from proteus.interior_energetics.resume_laws import (  # noqa: E402
    ResumeSeparationLawError,
    check_resume_separation_laws,
)
from proteus.utils.coupler import GetHelpfileKeys  # noqa: E402
from tests.interior_energetics.test_aragog import (  # noqa: E402
    _make_aragog_config,
    _spider_fallback_scaffold,
)
from tests.interior_energetics.test_aragog_lid_surface import (  # noqa: E402
    _lid_out_row,
    _resumed_row,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

MINIMAL = Path(__file__).parents[2] / 'input' / 'minimal.toml'
AR = 'interior_energetics.aragog'


def _interior(interior=None, **aragog):
    """An Aragog interior with the lid and its supply law on, changed by the arguments."""
    options = {
        'lid_mush_base': True,
        'lid_base_supply': True,
        'separation_viscosity': 'melt',
        'rheology': Rheology(enabled=True),
        **aragog,
    }
    return Interior(
        **{'module': 'aragog', 'surface_bc_mode': 'flux', **(interior or {})},
        aragog=Aragog(**options),
    )


def test_the_supply_law_is_off_and_keeps_all_crystals_by_default():
    """A config that names neither option runs without the law."""
    assert Aragog().lid_base_supply is False
    assert Aragog().lid_crystal_retention == pytest.approx(1.0, rel=1e-15)


@pytest.mark.parametrize(
    ('interior', 'aragog', 'match'),
    [
        ({}, {'lid_mush_base': False}, f'{AR}.lid_mush_base = true'),
        ({}, {'separation_viscosity': 'mixture'}, f"{AR}.separation_viscosity = 'melt'"),
        ({'trans_grav_sep': False}, {}, 'interior_energetics.trans_grav_sep = true'),
        ({'kappah_floor': math.inf}, {}, 'interior_energetics.kappah_floor'),
    ],
    ids=['no lid', 'mixture viscosity', 'no separation', 'infinite floor'],
)
def test_the_supply_law_is_refused_where_aragog_refuses_it(interior, aragog, match):
    """The error names the option and the setting that it needs; the same config with that
    setting loads."""
    with pytest.raises(ValueError, match=match) as err:
        _interior(interior, **aragog)
    assert f'{AR}.lid_base_supply = true' in str(err.value)
    assert _interior().aragog.lid_base_supply is True


def test_the_default_drag_viscosity_is_refused_with_the_supply_law():
    """The default separation_viscosity is 'mixture', so the law needs an explicit 'melt'."""
    with pytest.raises(ValueError, match='separation_viscosity'):
        Interior(
            module='aragog',
            aragog=Aragog(
                lid_mush_base=True, lid_base_supply=True, rheology=Rheology(enabled=True)
            ),
        )
    assert Aragog().separation_viscosity == 'mixture'


def test_only_the_supply_law_runs_the_lid_without_a_diffusivity_floor():
    """kappah_floor = 0 stops the lid without the law, whose base flux is the floor flux."""
    assert _interior({'kappah_floor': 0.0}).kappah_floor == 0.0
    with pytest.raises(ValueError, match='kappah_floor > 0'):
        _interior({'kappah_floor': 0.0}, lid_base_supply=False)


@settings(max_examples=200, deadline=None)
@given(st.floats(allow_nan=True, allow_infinity=True) | st.integers())
@example(-0.0)
@example(-5e-324)
@example(1.0 + 2.3e-16)
@example(math.nan)
def test_the_retention_is_a_number_from_0_to_1(value):
    """Exactly the numbers from 0 to 1 load, also with the law off."""
    if 0 <= value <= 1:
        assert Aragog(lid_crystal_retention=value).lid_crystal_retention == value
    else:
        with pytest.raises(ValueError, match='lid_crystal_retention'):
            Aragog(lid_crystal_retention=value)


@pytest.mark.parametrize('value', [True, False, '1.0', None, [1.0]])
def test_the_retention_refuses_every_other_type(value):
    """A TOML true is no retained fraction of 1."""
    with pytest.raises(TypeError, match='`lid_crystal_retention` must be a number'):
        Aragog(lid_crystal_retention=value)
    assert [Aragog(lid_crystal_retention=n).lid_crystal_retention for n in (0, 1)] == [0, 1]


@pytest.mark.parametrize('value', ['true', 1, 0, 1.0, None])
def test_the_supply_law_switch_refuses_every_other_type(value):
    """A direct build of the config section takes a bool only, as the loader does."""
    with pytest.raises(TypeError, match='`lid_base_supply` must be a bool'):
        Aragog(lid_base_supply=value)
    assert Aragog(lid_base_supply=True).lid_base_supply is True


def _config_file(folder, name='user.toml', **aragog):
    """A config file with the lid on and the given Aragog options; returns (Config, path)."""
    doc = tomlkit.parse(MINIMAL.read_text())
    doc['interior_energetics'] = {
        'module': 'aragog',
        'mixing_length': 'constant',
        'aragog': {
            'lid_mush_base': True,
            'separation_viscosity': 'melt',
            'separation_buoyancy': 'mixture',
            'rheology': {'enabled': True},
            **aragog,
        },
    }
    path = Path(folder) / name
    path.write_text(tomlkit.dumps(doc))
    return read_config_object(path), path


@settings(max_examples=25, deadline=None)
@given(supply=st.booleans(), kept=st.floats(0.0, 1.0))
def test_both_options_survive_the_config_record(tmp_path_factory, supply, kept):
    """A written config gives the same switch and the same fraction, to the last bit."""
    folder = tmp_path_factory.mktemp('record')
    config, _ = _config_file(folder, lid_base_supply=supply, lid_crystal_retention=kept)
    config.write(folder / 'init_coupler.toml')
    again = read_config_object(folder / 'init_coupler.toml').interior_energetics.aragog
    assert again.lid_base_supply is supply
    assert again.lid_crystal_retention == kept


class _WithLaw:
    """Boundary conditions of an Aragog that has the supply law; keeps its arguments."""

    def __init__(self, *, lid_base_supply=False, lid_crystal_retention=1.0, **rest):
        self.kwargs = {
            'lid_base_supply': lid_base_supply,
            'lid_crystal_retention': lid_crystal_retention,
            **rest,
        }


class _WithoutLaw:
    """Boundary conditions of an Aragog without the supply law; fails on its options."""

    def __init__(self, *, lid_mush_base=False, subgrid_lid=False, lid_delta_on=0.02, **rest):
        assert not {'lid_base_supply', 'lid_crystal_retention'} & rest.keys()
        self.kwargs = {'lid_mush_base': lid_mush_base, 'subgrid_lid': subgrid_lid, **rest}


def _setup(tmp_path, boundary, supply, kept=0.25, ic=1, floor=1.0e-6):
    """Run setup_solver with the given boundary conditions class, for a new run (``ic`` 1) or a
    resume (2); returns the arguments of the boundary conditions it built."""
    config = _make_aragog_config(struct_module='zalmoxis')
    aragog = config.interior_energetics.aragog
    aragog.lid_mush_base, aragog.lid_delta_on = True, 0.02
    aragog.lid_base_supply, aragog.lid_crystal_retention = supply, kept
    config.interior_energetics.solid_cond = 2.0
    config.interior_energetics.kappah_floor = floor
    config.atmos_clim.surface_d, config.atmos_clim.surface_k = 0.01, 1.0
    hf_row, interior_o = _spider_fallback_scaffold(tmp_path)
    hf_row.update(R_core=3.48e6, F_atm=1.45e7, T_surf=1712.0)
    interior_o.ic = ic
    built = []

    class Recorder(boundary):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            built.append(self)

    Recorder.__signature__ = inspect.signature(boundary)
    module = 'proteus.interior_energetics.aragog'
    with (
        patch(f'{module}.FWL_DATA_DIR', tmp_path),
        patch(f'{module}._BoundaryConditionsParameters', Recorder),
        patch(f'{module}.Parameters'),
        patch(f'{module}.EntropySolver'),
        patch(f'{module}._cached_entropy_eos'),
    ):
        AragogRunner.setup_solver(config, hf_row, interior_o, str(tmp_path))
    return built[0].kwargs


def test_aragog_gets_the_law_and_the_retention_when_the_law_is_on(tmp_path):
    """The retained fraction of the config reaches Aragog, not its default of 1."""
    kwargs = _setup(tmp_path, _WithLaw, supply=True, kept=0.25)
    assert (kwargs['lid_base_supply'], kwargs['lid_crystal_retention']) == (True, 0.25)
    assert kwargs['lid_mush_base'] is True


@pytest.mark.parametrize('ic', [1, 2], ids=['new run', 'resume'])
def test_the_solver_is_set_up_with_the_flux_of_the_row(tmp_path, ic):
    """A resume with the law starts from the flux of its last row, not from 0. The 0 of a new run
    is in the row itself."""
    kwargs = _setup(tmp_path, _WithLaw, supply=True, ic=ic)
    assert kwargs['outer_boundary_value'] == pytest.approx(1.45e7, rel=1e-15)
    assert kwargs['surface_temperature'] == pytest.approx(1712.0, rel=1e-15)


@pytest.mark.parametrize(
    ('supply', 'floor', 'warns'),
    [
        (True, 10.0, True),
        (True, 1.0, True),
        (True, 0.1, False),
        (True, 1.0e-6, False),
        (False, 10.0, False),
    ],
)
def test_a_large_diffusivity_floor_under_the_supply_law_gives_a_warning(
    tmp_path, caplog, supply, floor, warns
):
    """The default floor of 10 m2/s makes a late lid 12 percent thinner under the law. Without the
    law the floor is the heat into the base, so the default stays without a warning."""
    _setup(tmp_path, _WithLaw, supply=supply, floor=floor)
    lines = [r.getMessage() for r in caplog.records if 'kappah_floor' in r.getMessage()]
    assert len(lines) == warns
    assert all(f'{floor:.3g} m2/s' in line and '= 1e-6' in line for line in lines)


def test_an_aragog_without_the_law_runs_when_the_law_is_off(tmp_path):
    """With the law off no option of it is passed, so every Aragog with the lid works."""
    assert _setup(tmp_path, _WithoutLaw, supply=False)['lid_mush_base'] is True
    off = _setup(tmp_path / 'with', _WithLaw, supply=False, kept=0.25)
    assert (off['lid_base_supply'], off['lid_crystal_retention']) == (False, 1.0)


def test_an_aragog_without_the_law_stops_the_run_when_the_law_is_on(tmp_path):
    """The stop names the setting. It is no RuntimeError, which the step wrapper would absorb."""
    with pytest.raises(ValueError, match=f'{AR}.lid_base_supply = true') as err:
        _setup(tmp_path, _WithoutLaw, supply=True)
    assert 'fwl-aragog' in str(err.value)


@pytest.mark.parametrize(
    ('supply', 'start'), [(True, 0.0), (False, 1.45e7)], ids=['law on', 'law off']
)
def test_the_initial_calls_keep_the_flux_of_the_setup(supply, start):
    """The melt stays bare until the first step in time. The flux of a cool skin, 8.0e4 W/m2 at
    1367 K, would cover melt of 1767 K in a call of 0 yr and hand the atmosphere 1545 K."""
    bc = SimpleNamespace(outer_boundary_value=start, surface_temperature=None)
    solver, seen = MagicMock(solution=None, lid_structure_change=(0.25, -0.5)), []
    solver.parameters.boundary_conditions = bc
    solver.reset.side_effect = lambda: seen.append(
        (bc.outer_boundary_value, bc.surface_temperature)
    )
    interior_o = SimpleNamespace(
        ic=1, aragog_solver=solver, tides=None, _last_entropy=None, remelt_pending_reset=False
    )
    config = MagicMock()
    aragog = config.interior_energetics.aragog
    aragog.lid_base_supply, aragog.lid_mush_base, aragog.core_bc = supply, True, 'quasi_steady'
    with (
        patch.object(AragogRunner, 'update_structure'),
        patch.object(AragogRunner, '_refresh_entropy_eos'),
    ):
        row = {'F_atm': 8.0e4, 'T_surf': 1367.0}
        AragogRunner._apply_structure_update(config, row, interior_o, 0.0)
    assert seen == [(start, None)]
    assert (bc.outer_boundary_value, bc.surface_temperature) == (start, None)
    assert (row['lid_struct_dP'], row['lid_struct_dF']) == (0.25, -0.5)


@pytest.mark.parametrize(
    ('stop', 'want'), [(None, 0.0), (False, 0.0), (True, 1.0)], ids=['no law', 'free', 'held']
)
def test_the_row_says_if_the_thickness_limit_held_the_lid_over_melt(stop, want):
    """``lid_stop_with_melt`` is 1 for a held lid and 0 for a free lid and without the law."""
    out = _lid_out_row()
    out.lid_stop_with_melt = stop
    row = AragogRunner._build_helpfile_output(
        out, {'F_atm': 15000.0, 'Time': 3.0e4}, surface_bc_mode='flux', t_end=30025.0
    )
    assert row['lid_stop_with_melt'] == want
    assert isinstance(row['lid_stop_with_melt'], float)


def test_an_output_without_the_field_reads_as_0():
    """An Aragog without the law has no such output field; a missing lid value is 0 as well."""
    assert _lid_out(SimpleNamespace(lid_delta=0.2), 'lid_stop_with_melt') == 0.0
    assert _lid_out(SimpleNamespace(), 'lid_delta') == 0.0


def test_a_helpfile_without_the_column_resumes_with_0(tmp_path):
    """A run written before the column existed reads it as 0 and keeps the other columns."""
    assert 'lid_stop_with_melt' in GetHelpfileKeys()
    row = _resumed_row(tmp_path, ['lid_stop_with_melt'], lid_delta=12.5)
    assert (row['lid_stop_with_melt'], row['lid_delta']) == (0.0, 12.5)


LAW_OFF = {'lid_base_supply': False}


@pytest.mark.parametrize(
    ('stored', 'new', 'field', 'old'),
    [
        (LAW_OFF, {'lid_base_supply': True}, 'lid_base_supply', False),
        ({}, {'lid_base_supply': True}, 'lid_base_supply', False),
        ({'lid_base_supply': True}, LAW_OFF, 'lid_base_supply', True),
        (
            {'lid_base_supply': True, 'lid_crystal_retention': 0.0},
            {'lid_base_supply': True},
            'lid_crystal_retention',
            0.0,
        ),
        (
            {'lid_base_supply': True},
            {'lid_base_supply': True, 'lid_crystal_retention': 0.5},
            'lid_crystal_retention',
            1.0,
        ),
        (
            {**LAW_OFF, 'lid_crystal_retention': 0.3},
            {'lid_base_supply': True, 'lid_crystal_retention': 0.6},
            'lid_base_supply',
            False,
        ),
        (
            {'lid_base_supply': True, 'lid_crystal_retention': 0.3},
            {**LAW_OFF, 'lid_crystal_retention': 0.6},
            'lid_base_supply',
            True,
        ),
    ],
    ids=[
        'switch on',
        'no field in the record',
        'switch off',
        'keep more',
        'keep less',
        'on with another fraction',
        'off with another fraction',
    ],
)
@pytest.mark.parametrize('allow', [False, True])
def test_a_resume_keeps_the_supply_law_of_the_run(tmp_path, stored, new, field, old, allow):
    """A changed law or fraction refuses the resume, or is one reported switch when allowed. The
    fraction counts only when both runs use the law."""
    config, path = _config_file(tmp_path, allow_resume_law_change=allow, **new)
    _record(tmp_path, stored)
    if allow:
        value = getattr(config.interior_energetics.aragog, field)
        assert check_resume_separation_laws(config, path, tmp_path) == [(field, old, value)]
        return
    with pytest.raises(ResumeSeparationLawError, match=f'{AR}.{field}') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert f'written with {old!r}' in str(err.value)


def _record(folder, options):
    """Write init_coupler.toml of a run with ``options``; a law that they omit is no field."""
    _config_file(folder, 'stored.toml', **options)[0].write(folder / 'init_coupler.toml')
    doc = tomlkit.parse((folder / 'init_coupler.toml').read_text())
    for key in {'lid_base_supply', 'lid_crystal_retention'} - options.keys():
        doc['interior_energetics']['aragog'].pop(key)
    (folder / 'init_coupler.toml').write_text(tomlkit.dumps(doc))


@pytest.mark.parametrize(
    ('stored', 'new'),
    [
        ({'lid_base_supply': True}, {'lid_base_supply': True, 'lid_crystal_retention': 1.0}),
        ({'lid_base_supply': True, 'lid_crystal_retention': 0.3},) * 2,
        ({}, LAW_OFF),
        ({**LAW_OFF, 'lid_crystal_retention': 0.3}, {**LAW_OFF, 'lid_crystal_retention': 0.6}),
    ],
    ids=['fraction not in the record', 'same law', 'law off', 'fraction without the law'],
)
def test_a_resume_under_the_same_law_goes_on(tmp_path, caplog, stored, new):
    """An unchanged law is no switch, nor is a fraction that no run uses with the law off."""
    config, path = _config_file(tmp_path, **new)
    _record(tmp_path, stored)
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.resume_laws'):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    assert not [r for r in caplog.records if 'lid_' in r.getMessage()]


@pytest.mark.parametrize('field', ['lid_mush_base', 'lid_base_supply'])
@pytest.mark.parametrize(
    'value, changed',
    [(True, False), ('false', True), ('true', True), (1, True), (1.0, True), (False, True)],
)
def test_a_recorded_law_of_another_type_counts_as_a_change(field, value, changed):
    """A run with both laws on resumes only from a record that holds them as true: the text "false"
    is a true value in Python, but no law that was on."""
    from proteus.interior_energetics.resume_laws import _lid_changes

    on = {'lid_mush_base': True, 'lid_base_supply': True, 'lid_crystal_retention': 0.5}
    aragog = SimpleNamespace(**on)
    stored = {**on, field: value}
    found = [name for name, _, _ in _lid_changes(stored, aragog)]
    assert found == ([field] if changed else [])
    # the fraction counts only next to a law that both runs have on
    stored['lid_crystal_retention'] = 0.25
    fraction = [] if changed and field == 'lid_base_supply' else ['lid_crystal_retention']
    assert [name for name, _, _ in _lid_changes(stored, aragog)] == found + fraction
    aragog.lid_mush_base = aragog.lid_base_supply = False
    assert _lid_changes({}, aragog) == []


def test_a_run_without_a_record_notes_that_the_law_is_unchecked(tmp_path, caplog):
    """Without init_coupler.toml the law of the run is unknown: one note gives the new value."""
    config, path = _config_file(tmp_path, lid_base_supply=True)
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.resume_laws'):
        assert check_resume_separation_laws(config, path, tmp_path / 'run') == []
    notes = [r.getMessage() for r in caplog.records if 'lid_base_supply' in r.getMessage()]
    assert len(notes) == 1 and 'not recorded' in notes[0] and 'True' in notes[0]
