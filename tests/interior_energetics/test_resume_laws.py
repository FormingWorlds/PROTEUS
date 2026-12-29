"""
Unit tests for proteus.interior_energetics.resume_laws: the check that a resumed
aragog run keeps the separation laws it was written with.

Invariant: a resumed run continues under one separation law. The stored laws are the
``interior_energetics.aragog`` fields of the run's ``init_coupler.toml``; a stored value
that differs from the new config refuses the resume, unless
``allow_resume_law_change`` is set. An aragog record without ``separation_viscosity``
counts as ``'melt'``; any other law the run did not record, and both laws of a record of
another interior module, resume only when the new config file sets the field.
"""

from __future__ import annotations

import logging
from operator import attrgetter
from pathlib import Path

import pytest
import tomlkit

pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.interior_energetics.resume_laws import (  # noqa: E402
    RECORD_OVERRIDES,
    ResumeSeparationLawError,
    check_resume_separation_laws,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

MINIMAL = Path(__file__).parents[2] / 'input' / 'minimal.toml'
LOGGER = 'fwl.proteus.interior_energetics.resume_laws'


def _user_config(folder, mixing_length=None, **aragog):
    """A config file from input/minimal.toml with the given mixing length and aragog fields
    set; returns (Config, path)."""
    text = MINIMAL.read_text()
    if mixing_length is not None:
        text += f"\n[interior_energetics]\n    mixing_length = '{mixing_length}'\n"
    if aragog:
        text += '\n[interior_energetics.aragog]\n' + ''.join(
            f'    {k} = {tomlkit.item(v).as_string()}\n' for k, v in aragog.items()
        )
    path = Path(folder) / 'user.toml'
    path.write_text(text)
    return read_config_object(path), path


def _stored_run(folder, drop=(), **aragog):
    """A run directory whose init_coupler.toml records the given aragog fields; ``drop`` removes fields."""
    out = Path(folder) / 'run'
    out.mkdir()
    config, _ = _user_config(out, **aragog)
    config.write(out / 'init_coupler.toml')
    if drop:
        doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
        for field in drop:
            del doc['interior_energetics']['aragog'][field]
        (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    return out


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'field, stored, new',
    [
        ('separation_buoyancy', 'solid', 'mixture'),
        ('separation_buoyancy', 'mixture', 'solid'),
        ('separation_viscosity', 'melt', 'mixture'),
        ('separation_viscosity', 'mixture', 'melt'),
    ],
    ids=[
        'buoyancy solid to mixture',
        'buoyancy mixture to solid',
        'drag melt to mixture',
        'drag mixture to melt',
    ],
)
def test_a_changed_separation_law_refuses_the_resume(tmp_path, field, stored, new):
    """A resume under a separation law other than the stored one stops and names the field and both laws."""
    out = _stored_run(tmp_path, **{field: stored})
    config, path = _user_config(tmp_path, **{field: new})
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    message = str(err.value)
    assert f'interior_energetics.aragog.{field}' in message
    assert f"'{stored}'" in message and f"'{new}'" in message
    assert 'allow_resume_law_change' in message
    assert isinstance(err.value, RuntimeError)


@pytest.mark.parametrize('set_in_file', [True, False], ids=['set in the file', 'the default'])
def test_a_refusal_says_where_the_new_law_comes_from(tmp_path, set_in_file):
    """The refusal names the config file when the file sets the changed law, and the default
    when it does not; 'mixture' is the default drag law."""
    out = _stored_run(tmp_path, separation_viscosity='melt')
    config, path = _user_config(
        tmp_path, **({'separation_viscosity': 'mixture'} if set_in_file else {})
    )
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    where = f'in {path}' if set_in_file else f'(the default; {path} does not set it)'
    assert f"separation_viscosity is 'mixture' {where}" in str(err.value)


def test_a_refusal_names_the_default_for_a_nested_law_its_file_leaves_out(tmp_path):
    """A file that sets the rheology slope but not rheology.enabled resumes a run recorded with
    the rheology on under the default (off); the refusal names the default for that key."""
    out = tmp_path / 'run'
    out.mkdir()
    record, _ = _user_config(out)
    record.interior_energetics.aragog.rheology.enabled = True
    record.write(out / 'init_coupler.toml')
    path = tmp_path / 'user.toml'
    path.write_text(
        MINIMAL.read_text()
        + '\n[interior_energetics.aragog.rheology]\n    mlt_bottom_slope = 0.9\n'
    )
    config = read_config_object(path)
    assert config.interior_energetics.aragog.rheology.enabled is False
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert f'rheology.enabled is False (the default; {path} does not set it)' in str(err.value)


def test_unchanged_laws_resume_without_a_record(tmp_path, caplog):
    """The same laws as stored give no switch and no log record from the check."""
    out = _stored_run(tmp_path, separation_buoyancy='solid', separation_viscosity='melt')
    config, path = _user_config(
        tmp_path, separation_buoyancy='solid', separation_viscosity='melt'
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert [r for r in caplog.records if r.name == LOGGER] == []


@pytest.mark.parametrize(
    'new, refused',
    [
        ({}, True),
        ({'separation_viscosity': 'mixture'}, True),
        ({'separation_viscosity': 'melt'}, False),
    ],
    ids=['default mixture', 'explicit mixture', 'explicit melt'],
)
def test_a_run_without_a_stored_viscosity_ran_under_melt(tmp_path, new, refused):
    """A run older than the separation_viscosity field ran under aragog's 'melt' drag viscosity."""
    out = _stored_run(tmp_path, drop=('separation_viscosity',))
    config, path = _user_config(tmp_path, **new)
    if refused:
        with pytest.raises(ResumeSeparationLawError, match="separation_viscosity is 'mixture'"):
            check_resume_separation_laws(config, path, out)
    else:
        assert check_resume_separation_laws(config, path, out) == []


@pytest.mark.parametrize('law', ['mixture', 'solid'])
def test_a_run_without_a_stored_buoyancy_needs_the_field_in_the_config_file(
    tmp_path, caplog, law
):
    """Without a stored buoyancy the resume stops unless the config file sets the field, whatever its value."""
    out = _stored_run(tmp_path, drop=('separation_buoyancy',))
    config, path = _user_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert 'separation_buoyancy is not recorded' in str(err.value)
    assert '26.10.22' in str(err.value) and 'aragog version' in str(err.value)
    assert 'before this attempt' in str(err.value)  # the refused attempt writes a log too
    config, path = _user_config(tmp_path, separation_buoyancy=law)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert any(f"'{law}'" in r.getMessage() for r in caplog.records if r.name == LOGGER)


@pytest.mark.parametrize(
    'content',
    [None, b"[interior]\nmodule = 'aragog'\n"],
    ids=['no file', 'record in the [interior] layout'],
)
def test_a_run_without_a_usable_record_needs_both_laws_in_the_config_file(tmp_path, content):
    """With no record that names the interior module, neither law is guessed: the resume stops
    until the config file sets both, and then takes them as set, 'mixture' viscosity included."""
    out = tmp_path / 'run'
    out.mkdir()
    if content is not None:
        (out / 'init_coupler.toml').write_bytes(content)
    config, path = _user_config(tmp_path, separation_buoyancy='mixture')
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    message = str(err.value)
    assert 'separation_viscosity is not recorded' in message
    assert "'melt'" not in message and 'separation_buoyancy' not in message
    config, path = _user_config(
        tmp_path,
        mixing_length='constant',
        separation_buoyancy='mixture',
        separation_viscosity='mixture',
    )
    assert check_resume_separation_laws(config, path, out) == []


def _record_without_module(tmp_path):
    """A run directory whose init_coupler.toml holds the laws but no interior module."""
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'init_coupler.toml').write_text(
        "[interior_energetics]\nmixing_length = 'constant'\n"
        "[interior_energetics.aragog]\nseparation_viscosity = 'mixture'\n"
        "separation_buoyancy = 'solid'\n"
    )
    return out


def test_a_change_from_a_record_that_names_no_module_is_refused(tmp_path):
    """A record with separation laws but no interior_energetics.module is compared like any
    record; only the 'melt' inference needs a record that names Aragog."""
    out = _record_without_module(tmp_path)
    config, path = _user_config(tmp_path, separation_viscosity='mixture')
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert "separation_buoyancy is 'mixture'" in str(err.value)
    assert "written with 'solid'" in str(err.value)


def test_the_recorded_laws_of_a_record_that_names_no_module_resume_quietly(tmp_path, caplog):
    """The same record and the laws it holds resume with no switch; its Aragog table holds no
    cell fields, so the only warnings are one per cell field that the snapshot radii decide.
    The record holds no viscosity value either: the log names the 6 values of the phase tables."""
    out = _record_without_module(tmp_path)
    config, path = _user_config(
        tmp_path,
        separation_buoyancy='solid',
        separation_viscosity='mixture',
        cmb_cell_thickness=0.0,
        surface_cell_thickness=0.0,
    )
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    records = [r for r in caplog.records if r.name == LOGGER]
    warned = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert len(warned) == 2 and all('radii of the interior snapshot' in m for m in warned)
    noted = [r.getMessage() for r in records if r.levelno == logging.INFO]
    assert len(noted) == len(records) - 2 == 6
    assert all('is not recorded for this run' in m for m in noted)


def test_a_refused_resume_logs_no_note_for_a_law_the_config_file_sets(tmp_path, caplog):
    """A law the config file sets for an unrecorded field is noted only when the resume goes on."""
    out = _stored_run(tmp_path, drop=('separation_buoyancy',), separation_viscosity='melt')
    config, path = _user_config(tmp_path, separation_buoyancy='solid')
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        with pytest.raises(ResumeSeparationLawError, match="separation_viscosity is 'mixture'"):
            check_resume_separation_laws(config, path, out)
    assert [r for r in caplog.records if r.name == LOGGER] == []


def test_the_record_overrides_fit_the_config_schema(tmp_path):
    """start() writes init_coupler.toml with RECORD_OVERRIDES; a real config takes them and
    reads the allow switch back as false."""
    config, _ = _user_config(tmp_path, allow_resume_law_change=True)
    config.write(tmp_path / 'record.toml', overrides=RECORD_OVERRIDES)
    reread = read_config_object(tmp_path / 'record.toml').interior_energetics.aragog
    assert reread.allow_resume_law_change is False
    assert config.interior_energetics.aragog.allow_resume_law_change is True  # config unchanged


def test_the_allow_switch_does_not_cover_an_unrecorded_buoyancy(tmp_path, caplog):
    """The allow switch lets a recorded law change but does not stand in for a missing record,
    and a refused resume logs no switch."""
    out = _stored_run(tmp_path, drop=('separation_buoyancy',), separation_viscosity='melt')
    config, path = _user_config(tmp_path, allow_resume_law_change=True)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with pytest.raises(ResumeSeparationLawError) as err:
            check_resume_separation_laws(config, path, out)
    assert 'separation_buoyancy is not recorded' in str(err.value)
    assert 'allow_resume_law_change does not cover' in str(err.value)
    assert [r for r in caplog.records if r.name == LOGGER] == []


def test_the_allow_switch_lets_a_changed_law_resume_and_reports_it(tmp_path, caplog):
    """With allow_resume_law_change the resume goes on, returns the switch and logs a warning."""
    out = _stored_run(tmp_path, separation_buoyancy='solid')
    config, path = _user_config(tmp_path, allow_resume_law_change=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        switches = check_resume_separation_laws(config, path, out)
    assert switches == [('separation_buoyancy', 'solid', 'mixture')]
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]
    assert len(warned) == 1 and "'solid'" in warned[0] and "'mixture'" in warned[0]


def test_two_switched_laws_give_one_warning_each(tmp_path, caplog):
    """With allow_resume_law_change both laws can switch at one resume: both switches come
    back and each gets its own warning naming its key."""
    out = _stored_run(tmp_path, separation_viscosity='melt', separation_buoyancy='solid')
    config, path = _user_config(tmp_path, allow_resume_law_change=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        switches = check_resume_separation_laws(config, path, out)
    assert sorted(switches) == [
        ('separation_buoyancy', 'solid', 'mixture'),
        ('separation_viscosity', 'melt', 'mixture'),
    ]
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]
    assert len(warned) == 2
    assert sum('separation_viscosity' in w for w in warned) == 1
    assert sum('separation_buoyancy' in w for w in warned) == 1


def test_a_record_whose_module_is_not_a_name_names_no_module(tmp_path):
    """A record with a non-string interior module, such as module = 1, is read as naming no
    interior module."""
    out = _stored_run(tmp_path, drop=('separation_buoyancy',))
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    doc['interior_energetics']['module'] = 1
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    config, path = _user_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert 'names no interior module' in str(err.value)
    assert 'interior module 1' not in str(err.value)


def test_a_resume_that_does_not_use_aragog_is_not_checked(tmp_path):
    """A resume under another interior module leaves the aragog laws unchecked."""
    out = _stored_run(tmp_path, separation_buoyancy='solid')
    config, path = _user_config(tmp_path)
    config.interior_energetics.module = 'spider'
    assert config.interior_energetics.aragog.separation_buoyancy == 'mixture'  # differs
    assert check_resume_separation_laws(config, path, out) == []


@pytest.mark.parametrize('stored_module', ['dummy', 'spider'])
def test_a_record_of_another_interior_module_holds_no_aragog_law(tmp_path, stored_module):
    """An Aragog resume of a record written under another interior module, such as a dummy
    resume between two Aragog segments, takes both laws as unrecorded: the config file
    must set them, and the aragog values in that record are not compared."""
    out = _stored_run(tmp_path, separation_buoyancy='solid')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    doc['interior_energetics']['module'] = stored_module
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    config, path = _user_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    message = str(err.value)
    assert 'separation_viscosity is not recorded' in message
    assert 'separation_buoyancy is not recorded' in message
    assert f"names interior module '{stored_module}'" in message
    config, path = _user_config(
        tmp_path,
        mixing_length='constant',
        separation_viscosity='mixture',
        separation_buoyancy='mixture',
    )
    assert check_resume_separation_laws(config, path, out) == []


def test_an_allowed_switch_recorded_by_a_real_write_resumes_under_the_new_law(tmp_path):
    """An allowed switch, recorded by the real Config.write with RECORD_OVERRIDES as start()
    does, lets the next resume run under the new law without the switch and refuses the old
    law again."""
    out = _stored_run(tmp_path)
    config, path = _user_config(
        tmp_path, separation_buoyancy='solid', allow_resume_law_change=True
    )
    assert check_resume_separation_laws(config, path, out) == [
        ('separation_buoyancy', 'mixture', 'solid')
    ]
    config.write(out / 'init_coupler.toml', overrides=RECORD_OVERRIDES)
    config, path = _user_config(tmp_path, separation_buoyancy='solid')
    assert check_resume_separation_laws(config, path, out) == []
    config, path = _user_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError, match="written with 'solid'"):
        check_resume_separation_laws(config, path, out)


def test_a_record_that_names_no_module_but_holds_the_laws_needs_no_law_in_the_file(tmp_path):
    """A record without interior_energetics.module that holds both laws is compared like any
    record, so a config file that sets neither law resumes when its defaults match. The record
    holds no cell fields (the uniform mesh), which the file keeps."""
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'init_coupler.toml').write_text(
        "[interior_energetics]\nmixing_length = 'constant'\n"
        "[interior_energetics.aragog]\nseparation_viscosity = 'mixture'\n"
        "separation_buoyancy = 'mixture'\n"
    )
    config, path = _user_config(tmp_path, cmb_cell_thickness=0.0, surface_cell_thickness=0.0)
    assert 'separation_' not in path.read_text()  # the file sets neither law
    assert check_resume_separation_laws(config, path, out) == []


@pytest.fixture(scope='module')
def stored_template(tmp_path_factory):
    """The init_coupler.toml text of a default run, edited per example below."""
    folder = tmp_path_factory.mktemp('template')
    out = _stored_run(folder)
    return (out / 'init_coupler.toml').read_text(), _user_config(folder)[0]


@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    stored=st.one_of(
        st.sampled_from(['mixture', 'solid', 'melt', 'Mixture', ' mixture', '\tmixture', '']),
        # tomlkit writes ESC as \e, which tomllib of Python 3.12 refuses
        st.text(st.characters(codec='utf-8', exclude_characters='\x1b'), max_size=12),
        st.booleans(),
        st.integers(-3, 3),
        st.floats(allow_nan=False),
    )
)
def test_any_stored_buoyancy_other_than_the_new_string_refuses(
    stored_template, tmp_path, stored
):
    """A stored buoyancy resumes only when it equals the new value as a string; TOML true, 0 and 'Mixture' do not."""
    text, config = stored_template
    doc = tomlkit.parse(text)
    doc['interior_energetics']['aragog']['separation_buoyancy'] = stored
    (tmp_path / 'init_coupler.toml').write_text(tomlkit.dumps(doc))  # rewritten per example
    if stored == 'mixture' and isinstance(stored, str):
        assert check_resume_separation_laws(config, MINIMAL, tmp_path) == []
    else:
        with pytest.raises(ResumeSeparationLawError, match='separation_buoyancy is '):
            check_resume_separation_laws(config, MINIMAL, tmp_path)


def _rheology_run(folder, enabled):
    """A run directory recording the rheology switch, or no rheology table when None."""
    out = Path(folder) / 'run'
    out.mkdir()
    config, _ = _user_config(out)
    config.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    if enabled is None:
        del doc['interior_energetics']['aragog']['rheology']
    else:
        doc['interior_energetics']['aragog']['rheology']['enabled'] = enabled
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    return out


@pytest.mark.parametrize('stored', [False, None])
def test_resume_refuses_to_turn_the_rheology_on(tmp_path, stored):
    """A record with the rheology off, or with no rheology table, refuses a resume with it on."""
    out = _rheology_run(tmp_path, stored)
    text = MINIMAL.read_text() + '\n[interior_energetics.aragog.rheology]\n    enabled = true\n'
    path = tmp_path / 'user.toml'
    path.write_text(text)
    with pytest.raises(ResumeSeparationLawError, match='rheology.enabled') as err:
        check_resume_separation_laws(read_config_object(path), path, out)
    assert 'allow_resume_law_change' in str(err.value)


def test_resume_refuses_to_turn_the_rheology_off(tmp_path):
    """A run written with the rheology on keeps it at a resume."""
    out = _rheology_run(tmp_path, True)
    config, path = _user_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError, match='rheology.enabled') as err:
        check_resume_separation_laws(config, path, out)
    assert 'written with True' in str(err.value)


def test_resume_keeps_an_unchanged_rheology(tmp_path, caplog):
    """The same rheology switch on both sides gives no switch and no warning."""
    out = _rheology_run(tmp_path, False)
    config, path = _user_config(tmp_path)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert [
        r for r in caplog.records if r.name == LOGGER and r.levelno >= logging.WARNING
    ] == []


def test_the_allow_switch_lets_the_rheology_switch_and_reports_it(tmp_path, caplog):
    """With allow_resume_law_change a run written with the rheology on resumes with it off,
    returns the switch and logs one warning naming the key and both values."""
    out = _rheology_run(tmp_path, True)
    config, path = _user_config(tmp_path, allow_resume_law_change=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        switches = check_resume_separation_laws(config, path, out)
    assert switches == [('rheology.enabled', True, False)]
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]
    assert len(warned) == 1
    assert 'rheology.enabled' in warned[0] and 'True' in warned[0] and 'False' in warned[0]


def _lid_case(folder, stored_lid, new_lid, allow=False):
    """A run directory recording lid_mush_base (no field when None) and a resume config file,
    both with the rheology on, so that only the lid switch differs."""
    out = _rheology_run(folder, True)
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    if stored_lid is None:
        doc['interior_energetics']['aragog'].pop('lid_mush_base', None)
    else:
        doc['interior_energetics']['aragog']['lid_mush_base'] = stored_lid
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    text = MINIMAL.read_text() + (
        '\n[interior_energetics.aragog]\n'
        f'    lid_mush_base = {str(new_lid).lower()}\n'
        f'    allow_resume_law_change = {str(allow).lower()}\n'
        '[interior_energetics.aragog.rheology]\n    enabled = true\n'
    )
    path = Path(folder) / 'user.toml'
    path.write_text(text)
    return read_config_object(path), path, out


@pytest.mark.parametrize(('stored', 'new'), [(True, False), (False, True), (None, True)])
def test_resume_refuses_to_switch_the_lid(tmp_path, stored, new):
    """A run keeps its lid switch at a resume; a record without the field ran without the lid."""
    config, path, out = _lid_case(tmp_path, stored, new)
    with pytest.raises(ResumeSeparationLawError, match='lid_mush_base') as err:
        check_resume_separation_laws(config, path, out)
    assert f'written with {bool(stored)!r}' in str(err.value)


@pytest.mark.parametrize('allow', [False, True], ids=['refused', 'allowed'])
@pytest.mark.parametrize(('stored', 'new'), [(True, False), (False, True), (None, True)])
def test_a_resume_keeps_the_melt_fractions_of_the_separation_flux(
    tmp_path, caplog, stored, new, allow
):
    """A resume with another separation_subcell than the run stops, or goes on with 1 warning
    where the allow switch is on. A record without the field ran with the cell means."""
    drop = ('separation_subcell',) if stored is None else ()
    out = _stored_run(tmp_path, drop=drop, separation_subcell=bool(stored))
    config, path = _user_config(tmp_path, separation_subcell=new, allow_resume_law_change=allow)
    if not allow:
        with pytest.raises(ResumeSeparationLawError, match='separation_subcell') as err:
            check_resume_separation_laws(config, path, out)
        assert f'written with {bool(stored)!r}' in str(err.value)
        return
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        switches = check_resume_separation_laws(config, path, out)
    assert switches == [('separation_subcell', bool(stored), new)]
    assert sum('separation_subcell' in r.getMessage() for r in caplog.records) == 1


def test_the_allow_switch_lets_the_lid_switch_and_reports_it(tmp_path, caplog):
    """With allow_resume_law_change a run written with the lid resumes without it, returns the
    switch and logs one warning naming the key."""
    config, path, out = _lid_case(tmp_path, True, False, allow=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == [
            ('lid_mush_base', True, False)
        ]
    warned = [
        r.getMessage()
        for r in caplog.records
        if r.name == LOGGER and r.levelno == logging.WARNING
    ]
    assert len(warned) == 1 and 'lid_mush_base' in warned[0]


def test_resume_keeps_an_unchanged_lid(tmp_path, caplog):
    """The same lid switch on both sides gives no switch and no warning."""
    config, path, out = _lid_case(tmp_path, True, True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert [
        r for r in caplog.records if r.name == LOGGER and r.levelno >= logging.WARNING
    ] == []


@pytest.mark.parametrize(
    'content',
    [None, b"[interior]\nmodule = 'aragog'\n"],
    ids=['no file', 'record in the [interior] layout'],
)
def test_a_run_without_a_usable_record_does_not_check_the_rheology_or_the_lid(
    tmp_path, caplog, content
):
    """With no record of the Aragog table the rheology, lid and sub-cell switches are not compared
    with a guessed value: the resume with all on goes ahead and logs one note for each."""
    out = tmp_path / 'run'
    out.mkdir()
    if content is not None:
        (out / 'init_coupler.toml').write_bytes(content)
    text = MINIMAL.read_text() + (
        "\n[interior_energetics]\n    mixing_length = 'constant'\n"
        '[interior_energetics.aragog]\n'
        "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n"
        '    lid_mush_base = true\n    separation_subcell = true\n'
        '[interior_energetics.aragog.rheology]\n    enabled = true\n'
    )
    path = tmp_path / 'user.toml'
    path.write_text(text)
    config = read_config_object(path)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    noted = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    for key in ('rheology.enabled', 'lid_mush_base', 'separation_subcell'):
        mine = [m for m in noted if key in m]
        assert len(mine) == 1 and 'not recorded' in mine[0] and 'True' in mine[0]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('allow', [False, True])
@pytest.mark.parametrize(
    'field, stored, new',
    [
        ('cmb_cell_thickness', 1000.0, 0.0),
        ('cmb_cell_thickness', 1000.0, 500.0),
        ('surface_cell_thickness', 'uniform', 0.0),
        ('surface_cell_thickness', 20000.0, 'uniform'),
    ],
)
def test_a_changed_mesh_end_cell_refuses_the_resume_even_when_laws_may_change(
    tmp_path, allow, field, stored, new
):
    """The snapshot entropy is put back node by node, so a resume on other end cells would
    move every node: refused, also with allow_resume_law_change."""
    out = _stored_run(tmp_path, **{field: stored})
    config, path = _user_config(tmp_path, **{field: new, 'allow_resume_law_change': allow})
    with pytest.raises(ResumeSeparationLawError, match=field) as err:
        check_resume_separation_laws(config, path, out)
    assert 'node' in str(err.value)


def test_unchanged_end_cells_resume_quietly(tmp_path, caplog):
    """The default end cells on both sides give no switch and no warning."""
    out = _stored_run(tmp_path)
    config, path = _user_config(tmp_path)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert [r for r in caplog.records if r.name == LOGGER] == []


def test_a_record_without_the_end_cells_leaves_the_mesh_to_the_snapshot(tmp_path, caplog):
    """A record that names the Aragog module and lacks both cell fields does not tell the
    mesh of the run: no refusal from the record under any cells, and one warning per field
    that the snapshot radii decide."""
    out = _stored_run(tmp_path, drop=('cmb_cell_thickness', 'surface_cell_thickness'))
    for cells in ({}, {'cmb_cell_thickness': 0.0, 'surface_cell_thickness': 0.0}):
        config, path = _user_config(tmp_path, **cells)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            caplog.clear()
            assert check_resume_separation_laws(config, path, out) == []
        noted = [r.getMessage() for r in caplog.records if r.name == LOGGER]
        assert len(noted) == 2 and all('snapshot' in m and 'not recorded' in m for m in noted)


def test_uniform_and_0_at_the_surface_with_no_cmb_cell_are_the_same_mesh(tmp_path):
    """With the CMB cell at 0, "uniform" and 0 at the surface both give the uniform mesh, so a
    resume may change one into the other."""
    out = _stored_run(tmp_path, cmb_cell_thickness=0.0, surface_cell_thickness=0.0)
    config, path = _user_config(tmp_path, cmb_cell_thickness=0.0)
    assert config.interior_energetics.aragog.surface_cell_thickness == 'uniform'
    assert check_resume_separation_laws(config, path, out) == []


def test_a_run_without_a_usable_record_warns_about_the_end_cells(tmp_path, caplog):
    """With no record of the Aragog table the end cells of the run are unknown: the resume
    goes on and warns once for each cell field."""
    out = tmp_path / 'run'
    out.mkdir()
    text = MINIMAL.read_text() + (
        "\n[interior_energetics]\n    mixing_length = 'constant'\n"
        '[interior_energetics.aragog]\n'
        "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n"
    )
    path = tmp_path / 'user.toml'
    path.write_text(text)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(read_config_object(path), path, out) == []
    noted = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    for key in ('cmb_cell_thickness', 'surface_cell_thickness'):
        assert len([m for m in noted if key in m and 'not recorded' in m]) == 1


# Per law field of the rheology table: the value a record without it ran under, another value.
RHEOLOGY_LAWS = {
    'mlt_bottom_slope': (1.0, 0.82),
    'g_homologous': (25.0, 13.18),
    't_sol_0': (1400.0, 1464.8),
    'arrhenius_t_ref': (1600.0, 1464.8),
}


def _rheology_case(folder, field, stored, new, allow=False):
    """A rheology-on run recording ``field = stored`` (None: no such field) and its resume."""
    out = Path(folder) / 'run'
    out.mkdir()
    config, _ = _user_config(out)
    config.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    rheology = {'enabled': True}
    if stored is not None:
        rheology[field] = stored
    doc['interior_energetics']['aragog']['rheology'] = rheology
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    text = MINIMAL.read_text() + (
        f'\n[interior_energetics.aragog]\n    allow_resume_law_change = {str(allow).lower()}\n'
        f'[interior_energetics.aragog.rheology]\n    enabled = true\n    {field} = {new}\n'
    )
    path = Path(folder) / 'user.toml'
    path.write_text(text)
    return read_config_object(path), path, out


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
@pytest.mark.parametrize('case', ['other_to_default', 'default_to_other', 'unrecorded'])
def test_a_changed_rheology_law_refuses_the_resume(tmp_path, field, case):
    """The slope sets the viscous mixing length at the CMB and the other 3 fields the solid
    viscosity; a resume that changes one is refused with its key. A record without the field
    ran under the default."""
    default, other = RHEOLOGY_LAWS[field]
    stored, new = {
        'other_to_default': (other, default),
        'default_to_other': (default, other),
        'unrecorded': (None, other),
    }[case]
    config, path, out = _rheology_case(tmp_path, field, stored, new)
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert f'interior_energetics.aragog.rheology.{field}' in str(err.value)
    assert f'written with {default if stored is None else stored!r}' in str(err.value)


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
@pytest.mark.parametrize('recorded', [True, False])
def test_an_unchanged_rheology_law_resumes(tmp_path, field, recorded):
    """The value of the run resumes with no switch: the recorded value, or the default over a
    record without the field, which is the Aragog default."""
    from proteus.config._interior import Rheology

    default, other = RHEOLOGY_LAWS[field]
    assert default == getattr(Rheology(), field)
    stored, new = (other, other) if recorded else (None, default)
    config, path, out = _rheology_case(tmp_path, field, stored, new)
    assert check_resume_separation_laws(config, path, out) == []


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
def test_the_allow_switch_lets_a_rheology_law_change_and_reports_it(tmp_path, caplog, field):
    """With allow_resume_law_change the field switches with one warning naming both values."""
    default, other = RHEOLOGY_LAWS[field]
    config, path, out = _rheology_case(tmp_path, field, default, other, allow=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == [
            (f'rheology.{field}', default, other)
        ]
    warned = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert len(warned) == 1 and str(default) in warned[0] and str(other) in warned[0]


def test_the_slope_is_not_compared_with_the_rheology_off(tmp_path):
    """With the rheology off the slope is not read, so a change does not stop a resume."""
    out = _stored_run(tmp_path)
    text = (
        MINIMAL.read_text()
        + '\n[interior_energetics.aragog.rheology]\n    mlt_bottom_slope = 0.5\n'
    )
    path = tmp_path / 'user.toml'
    path.write_text(text)
    config = read_config_object(path)
    assert config.interior_energetics.aragog.rheology.enabled is False
    assert check_resume_separation_laws(config, path, out) == []


def _mixing_case(folder, module, stored, new, allow=False, record_module=None, laws=False):
    """A ``module`` run recording mixing length ``stored`` (None: no field) and its resume
    config file, which sets ``new`` (None: the field is not set)."""
    out = Path(folder) / 'run'
    out.mkdir(parents=True)
    config, _ = _user_config(out)
    config.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    doc['interior_energetics']['module'] = record_module or module
    if module == 'aragog':
        doc['interior_energetics']['aragog']['core_bc'] = 'quasi_steady'
    if stored is None:
        del doc['interior_energetics']['mixing_length']
    else:
        doc['interior_energetics']['mixing_length'] = stored
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    text = MINIMAL.read_text() + f"\n[interior_energetics]\n    module = '{module}'\n"
    if new is not None:
        text += f"    mixing_length = '{new}'\n"
    text += (
        f'[interior_energetics.aragog]\n    allow_resume_law_change = {str(allow).lower()}\n'
    )
    if module == 'aragog':
        text += "    core_bc = 'quasi_steady'\n"
    if laws:  # a record of a module without convection holds no separation law either
        text += "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n"
    path = Path(folder) / 'user.toml'
    path.write_text(text)
    return read_config_object(path), path, out


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize(
    'stored, new',
    [('nearest', None), ('nearest', 'constant'), ('constant', 'nearest')],
    ids=['nearest to the default', 'nearest to constant', 'constant to nearest'],
)
def test_a_changed_mixing_length_refuses_the_resume(tmp_path, module, stored, new):
    """The mixing length sets the convective flux of every node; a resume that changes it is
    refused for an Aragog and a SPIDER run, also when the config file leaves it at the default."""
    config, path, out = _mixing_case(tmp_path, module, stored, new)
    assert config.interior_energetics.mixing_length != stored
    with pytest.raises(ResumeSeparationLawError, match='mixing_length') as err:
        check_resume_separation_laws(config, path, out)
    assert f'written with {stored!r}' in str(err.value)
    # The refusal says where the new value comes from: the file, or the default.
    where = f'(the default; {path} does not set it)' if new is None else f'in {path}'
    assert f'mixing_length is {config.interior_energetics.mixing_length!r} {where}' in str(
        err.value
    )


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_the_default_mixing_length_is_constant_and_a_constant_run_resumes_without_the_key(
    tmp_path, caplog, module
):
    """A run recorded under 'constant' resumes quietly from a config file without the key."""
    config, path, out = _mixing_case(tmp_path, module, 'constant', None)
    assert config.interior_energetics.mixing_length == 'constant'
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert not [r for r in caplog.records if 'mixing_length' in r.getMessage()]


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_the_allow_switch_lets_the_mixing_length_change_and_reports_it(
    tmp_path, caplog, module
):
    """With allow_resume_law_change the mixing length switches with one warning naming both values."""
    config, path, out = _mixing_case(tmp_path, module, 'nearest', 'constant', allow=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == [
            ('mixing_length', 'nearest', 'constant')
        ]
    warned = [r.getMessage() for r in caplog.records if 'mixing_length' in r.getMessage()]
    assert len(warned) == 1 and "'nearest'" in warned[0] and "'constant'" in warned[0]


@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('record_module', [None, 'dummy'], ids=['no field', 'dummy record'])
def test_an_unrecorded_mixing_length_must_be_set_in_the_config_file(
    tmp_path, caplog, module, record_module
):
    """A record without the field, or of a module without convection, does not tell the
    mixing length of the run: the resume stops until the config file sets it, also with the
    allow switch, and then resumes under the value set."""
    stored = None if record_module is None else 'nearest'
    config, path, out = _mixing_case(
        tmp_path, module, stored, None, allow=True, record_module=record_module
    )
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert 'mixing_length is not recorded' in str(err.value)
    assert 'allow_resume_law_change does not cover' in str(err.value)
    config, path, out = _mixing_case(
        tmp_path / 'b', module, stored, 'nearest', record_module=record_module, laws=True
    )
    with caplog.at_level(logging.INFO, logger=LOGGER):
        check_resume_separation_laws(config, path, out)
    assert any(
        'mixing_length' in r.getMessage() and "'nearest'" in r.getMessage()
        for r in caplog.records
        if r.name == LOGGER
    )


@pytest.mark.parametrize('module', ['dummy', 'boundary'])
def test_a_resume_without_convection_does_not_check_the_mixing_length(tmp_path, module):
    """A dummy or boundary interior has no mixing-length flux, so the field is not compared."""
    config, path, out = _mixing_case(tmp_path, 'aragog', 'nearest', 'constant')
    config.interior_energetics.module = module
    assert check_resume_separation_laws(config, path, out) == []
    # The same record and file refuse under aragog, so the empty result comes from the module.
    config.interior_energetics.module = 'aragog'
    with pytest.raises(ResumeSeparationLawError, match='mixing_length'):
        check_resume_separation_laws(config, path, out)


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    module=st.sampled_from(['aragog', 'spider']),
    stored=st.sampled_from(['nearest', 'constant']),
    new=st.sampled_from(['nearest', 'constant', None]),
    allow=st.booleans(),
)
def test_a_resume_keeps_or_reports_the_recorded_mixing_length(
    tmp_path_factory, module, stored, new, allow
):
    """For any recorded and new mixing length, a resume goes on silently when they agree,
    switches with the allow switch and is refused otherwise."""
    folder = tmp_path_factory.mktemp('ml')
    config, path, out = _mixing_case(folder, module, stored, new, allow=allow)
    effective = new or 'constant'
    if effective == stored:
        assert check_resume_separation_laws(config, path, out) == []
    elif allow:
        assert check_resume_separation_laws(config, path, out) == [
            ('mixing_length', stored, effective)
        ]
    else:
        with pytest.raises(ResumeSeparationLawError, match='mixing_length'):
            check_resume_separation_laws(config, path, out)


def _core_config(
    folder,
    ra=None,
    core_bc='core_module',
    allow=False,
    name='user.toml',
    law='',
    module='aragog',
    structure='zalmoxis',
):
    """A config file from input/minimal.toml with the given core_bc, interior module and
    structure module and, when given, core_module.ra_crit_cmb and the core_module lines
    ``law``; returns (Config, path)."""
    text = MINIMAL.read_text() + f"\n[interior_struct]\n    module = '{structure}'\n"
    if structure == 'dummy':
        text += "    melting_dir = 'Monteux-600'\n"
    if module == 'boundary':
        text += "\n[atmos_clim]\n    module = 'dummy'\n    rayleigh = false\n"
        text += "    surf_state = 'fixed'\n"
    text += f"\n[interior_energetics]\n    module = '{module}'\n"
    text += f"\n[interior_energetics.aragog]\n    core_bc = '{core_bc}'\n"
    if allow:
        text += '    allow_resume_law_change = true\n'
    if ra is not None:
        law += f'    ra_crit_cmb = {tomlkit.item(ra).as_string()}\n'
    text += '\n[interior_energetics.aragog.core_module]\n' + law
    path = Path(folder) / name
    path.write_text(text)
    return read_config_object(path), path


def _core_run(folder, ra=None, drop=False, **settings):
    """A run directory recording ra_crit_cmb and the settings of ``_core_config``; ``drop``
    removes ra_crit_cmb."""
    out = Path(folder) / 'run'
    out.mkdir()
    config, _ = _core_config(out, ra=ra, **settings)
    config.write(out / 'init_coupler.toml')
    if drop:
        doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
        del doc['interior_energetics']['aragog']['core_module']['ra_crit_cmb']
        (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    return out


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drop', [False, True], ids=['recorded 450', 'not recorded'])
def test_a_run_written_with_450_refuses_a_resume_under_the_default_law(tmp_path, drop):
    """A core_module run written with Ra_crit 450, or before the setting was recorded (when
    450 was the only law), keeps it at a resume: the default law would change the CMB flux."""
    out = _core_run(tmp_path, ra=450.0, drop=drop)
    config, path = _core_config(tmp_path)
    with pytest.raises(ResumeSeparationLawError, match='ra_crit_cmb') as err:
        check_resume_separation_laws(config, path, out)
    assert 'written with 450.0' in str(err.value)
    assert 'the default' in str(err.value)


def test_a_run_written_with_450_resumes_with_450(tmp_path, caplog):
    """Setting the recorded number in the resume config keeps the law and resumes quietly."""
    out = _core_run(tmp_path, ra=450.0, drop=True)
    config, path = _core_config(tmp_path, ra=450.0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert not any('ra_crit_cmb' in r.getMessage() for r in caplog.records)


def test_an_eq16_run_refuses_a_fixed_number_and_keeps_eq16(tmp_path):
    """An eq. 16 run refuses a fixed number and the default law by phase at a resume, and
    resumes under eq. 16."""
    out = _core_run(tmp_path, ra='eq16')
    for name, ra in (('fixed.toml', 450.0), ('default.toml', None)):
        config, path = _core_config(tmp_path, ra=ra, name=name)
        with pytest.raises(ResumeSeparationLawError, match="written with 'eq16'"):
            check_resume_separation_laws(config, path, out)
    config, path = _core_config(tmp_path, ra='eq16', name='same.toml')
    assert check_resume_separation_laws(config, path, out) == []


def test_a_run_by_phase_resumes_by_phase_and_refuses_another_law(tmp_path):
    """A run under the law by phase (the default) keeps it at a resume."""
    out = _core_run(tmp_path)
    config, path = _core_config(tmp_path, name='same.toml')
    assert check_resume_separation_laws(config, path, out) == []
    config, path = _core_config(tmp_path, ra='eq16')
    with pytest.raises(ResumeSeparationLawError, match="written with 'phase'"):
        check_resume_separation_laws(config, path, out)


def test_the_allow_switch_lets_the_critical_rayleigh_number_change(tmp_path, caplog):
    """With allow_resume_law_change the resume switches to the default law by phase and warns
    once."""
    out = _core_run(tmp_path, ra=450.0)
    config, path = _core_config(tmp_path, allow=True)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        switches = check_resume_separation_laws(config, path, out)
    assert switches == [('core_module.ra_crit_cmb', 450.0, 'phase')]
    assert sum('ra_crit_cmb' in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize(
    ('stored_bc', 'new_bc'),
    [('energy_balance', 'core_module'), ('core_module', 'energy_balance')],
)
def test_the_critical_rayleigh_number_is_a_law_of_core_module_runs_only(
    tmp_path, stored_bc, new_bc
):
    """A record of another core boundary holds no Ra_crit, and a resume without core_module
    does not use it, so neither compares the setting."""
    out = _core_run(tmp_path, ra=450.0, core_bc=stored_bc)
    config, path = _core_config(tmp_path, core_bc=new_bc)
    switches = check_resume_separation_laws(config, path, out)
    assert all(field != 'core_module.ra_crit_cmb' for field, _, _ in switches)
    # the setting (the default law by phase) differs from the record, so a core_module pair
    # would compare it
    assert config.interior_energetics.aragog.core_module.ra_crit_cmb == 'phase'


POWER = "    adiabat_mode = 'power_law'\n"


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('run', 'resume', 'field', 'old', 'new'),
    [
        ('', POWER, 'adiabat_mode', 'exact', 'power_law'),
        (POWER, '', 'adiabat_mode', 'power_law', 'exact'),
        (POWER, POWER + '    adiabat_exponent = 0.33\n', 'adiabat_exponent', 0.37, 0.33),
        (POWER, POWER + '    adiabat_pressure_shift = 0\n', 'adiabat_pressure_shift', 21e9, 0),
    ],
    ids=['to the pressure law', 'to constant expansivity', 'exponent', 'shift'],
)
@pytest.mark.parametrize(
    'core',
    [
        {'core_bc': 'core_module'},
        {'core_bc': 'energy_balance'},
        {'core_bc': 'energy_balance', 'module': 'spider'},
        {'core_bc': 'energy_balance', 'module': 'dummy'},
        {'core_bc': 'energy_balance', 'module': 'boundary'},
    ],
    ids=['core_module', 'energy_balance', 'SPIDER', 'dummy', 'boundary'],
)
def test_a_resume_keeps_the_core_temperature_law(tmp_path, core, run, resume, field, old, new):
    """Another core temperature law changes the heat content of a live core [J] and the core
    temperatures of the Zalmoxis structure [K], so a resume refuses it unless the allow switch
    is set, for every core_bc and interior module."""
    out = _core_run(tmp_path, law=run, **core)
    config, path = _core_config(tmp_path, name='same.toml', law=run, **core)
    assert check_resume_separation_laws(config, path, out) == []
    config, path = _core_config(tmp_path, name='other.toml', law=resume, **core)
    with pytest.raises(ResumeSeparationLawError, match=f'core_module.{field} is'):
        check_resume_separation_laws(config, path, out)
    config, path = _core_config(tmp_path, name='allowed.toml', law=resume, allow=True, **core)
    switches = check_resume_separation_laws(config, path, out)
    assert switches == [(f'core_module.{field}', old, new)]


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_a_resume_without_a_core_table_or_budget_ignores_the_core_temperature_law(
    tmp_path, module
):
    """With another structure module and no core budget nothing reads the core temperature law."""
    core = {'core_bc': 'energy_balance', 'structure': 'dummy', 'module': module}
    out = _core_run(tmp_path, **core)
    config, path = _core_config(tmp_path, law=POWER, **core)
    assert check_resume_separation_laws(config, path, out) == []
    # The same pair with the Zalmoxis structure refuses, so the result comes from the structure.
    config.interior_struct.module = 'zalmoxis'
    with pytest.raises(ResumeSeparationLawError, match="adiabat_mode is 'power_law'"):
        check_resume_separation_laws(config, path, out)


def test_a_missing_record_leaves_the_core_temperature_law_unchecked(tmp_path, caplog):
    """Without a record the law of the run is unknown, so the resume names the law it uses."""
    config, path = _user_config(
        tmp_path, 'constant', separation_viscosity='melt', separation_buoyancy='mixture'
    )
    config.interior_energetics.aragog.core_module.adiabat_mode = 'power_law'
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path / 'none') == []
    assert "adiabat_mode is not recorded for this run; it resumes under 'power_law'" in (
        caplog.text
    )
    caplog.clear()
    config.interior_struct.module = 'dummy'  # no core table, so the law has no reader
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path / 'none') == []
    assert 'separation_viscosity is not recorded' in caplog.text
    assert 'adiabat_mode' not in caplog.text


@pytest.mark.parametrize(
    'module, lost', [('aragog', 'settings'), ('aragog', 'section'), ('spider', 'aragog table')]
)
def test_a_record_without_the_core_temperature_law_ran_under_constant_expansivity(
    tmp_path, module, lost
):
    """An Aragog record without the 3 settings or with a number in place of the section, and a
    SPIDER record without an Aragog table, resume under 'exact' and refuse the law of pressure."""
    core = {'core_bc': 'energy_balance', 'module': module}
    out = _core_run(tmp_path, **core)
    record = tomlkit.parse((out / 'init_coupler.toml').read_text())
    if lost == 'aragog table':
        del record['interior_energetics']['aragog']
    elif lost == 'section':
        record['interior_energetics']['aragog']['core_module'] = 3
    else:
        for key in ('adiabat_mode', 'adiabat_exponent', 'adiabat_pressure_shift'):
            del record['interior_energetics']['aragog']['core_module'][key]
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(record))
    config, path = _core_config(tmp_path, name='same.toml', **core)
    assert check_resume_separation_laws(config, path, out) == []
    config, path = _core_config(tmp_path, name='other.toml', law=POWER, **core)
    with pytest.raises(ResumeSeparationLawError, match="written with 'exact'"):
        check_resume_separation_laws(config, path, out)


def _melt_case(folder, stored, new, allow=False, module='aragog'):
    """A ``module`` resume and its record, with the given melt viscosity laws (None: no field)."""
    laws = module == 'aragog'
    config, path, out = _mixing_case(folder, module, 'constant', 'constant', allow, laws=laws)
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    doc['interior_energetics'].pop('melt_viscosity', None)
    if stored is not None:
        doc['interior_energetics']['melt_viscosity'] = stored
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    if new is not None:
        text = path.read_text()
        key = "    mixing_length = 'constant'\n"
        assert key in text
        path.write_text(text.replace(key, f"{key}    melt_viscosity = '{new}'\n"))
        config = read_config_object(path)
    return config, path, out


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'dummy'])
@pytest.mark.parametrize('allow', [False, True])
@pytest.mark.parametrize(
    ('stored', 'new', 'changes'),
    [
        ('constant', 'mgsio3', True),
        ('mgsio3', 'constant', True),
        ('mgsio3', None, True),
        (None, 'mgsio3', True),
        (None, None, False),
        ('mgsio3', 'mgsio3', False),
        ('constant', None, False),
    ],
)
def test_a_resume_keeps_the_melt_viscosity_law(tmp_path, stored, new, changes, allow, module):
    """A resume that changes the law of the melt viscosity is refused, or switches with the
    allow switch, with Aragog and with the dummy interior, whose surface layer reads the law. A
    record without the field ran with the constant."""
    config, path, out = _melt_case(tmp_path, stored, new, allow=allow, module=module)
    change = ('melt_viscosity', stored or 'constant', new or 'constant')
    if changes and not allow:
        with pytest.raises(ResumeSeparationLawError, match='melt_viscosity') as err:
            check_resume_separation_laws(config, path, out)
        assert f'written with {change[1]!r}' in str(err.value)
    else:
        expected = [change] if changes else []
        assert check_resume_separation_laws(config, path, out) == expected


def test_a_law_recorded_without_an_interior_module_still_counts(tmp_path):
    """A record that names no module and has no Aragog table, but holds the melt viscosity law,
    refuses another law and accepts its own."""
    config, path, out = _melt_case(tmp_path / 'other', None, 'constant')
    record = "[interior_energetics]\nmixing_length = 'constant'\nmelt_viscosity = 'mgsio3'\n"
    (out / 'init_coupler.toml').write_text(record)
    with pytest.raises(ResumeSeparationLawError, match="written with 'mgsio3'"):
        check_resume_separation_laws(config, path, out)
    config, path, out = _melt_case(tmp_path / 'same', None, 'mgsio3')
    (out / 'init_coupler.toml').write_text(record)
    assert check_resume_separation_laws(config, path, out) == []


def test_a_missing_record_notes_the_melt_viscosity_law(tmp_path, caplog):
    """Without a readable record the law of the run is unknown: the resume goes on and logs
    the law that it takes."""
    config, path, out = _melt_case(tmp_path, None, 'mgsio3')
    (out / 'init_coupler.toml').write_text('')
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    notes = [r.getMessage() for r in caplog.records if 'melt_viscosity' in r.getMessage()]
    assert len(notes) == 1 and "'mgsio3'" in notes[0]


@pytest.mark.parametrize(
    'content',
    ["[interior_energetics]\nmixing_length = 'constant'\n", '[broken', '\x00 not toml ['],
)
def test_a_partial_record_cannot_silently_change_the_viscosity(tmp_path, content):
    """A legacy table implies the constant. A damaged record cannot identify the law."""
    config, path, out = _melt_case(tmp_path, None, 'mgsio3', module='dummy')
    record = out / 'init_coupler.toml'
    record.write_text(content)
    with pytest.raises(ResumeSeparationLawError, match='init_coupler.toml'):
        check_resume_separation_laws(config, path, out)
    assert record.read_text() == content


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('constant', [False, True])
def test_resume_compares_the_viscosities_of_the_mantle(tmp_path, caplog, module, constant):
    """A change to the phase blend matters only when the mantle uses the phase tables."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.module = module
    ie.const_properties = constant
    record = tmp_path / 'init_coupler.toml'
    phase = {
        'solid_log10visc': 18.0,
        'melt_log10visc': -1.0,
        'rfront_loc': 0.3,
        'rfront_wid': 0.1,
        'spider.matprop_smooth_width': 0.02,
    }
    uniform = {'const_log10visc': 3.0}
    active, inactive = (uniform, phase) if constant else (phase, uniform)
    prefix = 'interior_energetics.'
    config.write(record, {prefix + k: v for k, v in inactive.items()})
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    for field in inactive:
        assert prefix + field in caplog.text

    config.write(record, {prefix + k: v for k, v in active.items()})
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, tmp_path)
    for field, old in active.items():
        new = attrgetter(field)(ie)
        assert f'{prefix}{field} is {new!r}' in str(err.value)
        assert f'written with {old!r}' in str(err.value)


@pytest.mark.physics_invariant
def test_constant_properties_with_solid_rheology_keeps_the_solid_reference(tmp_path, caplog):
    """The solid law uses its reference even at constant density and heat capacity."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.const_properties = True
    ie.aragog.rheology.enabled = True
    config.write(tmp_path / 'init_coupler.toml')
    ie.solid_log10visc = 18.0
    ie.const_log10visc = 4.0
    with pytest.raises(ResumeSeparationLawError, match='solid_log10visc') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'const_log10visc' not in str(err.value)
    ie.aragog.allow_resume_law_change = True
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == [
            ('solid_log10visc', 22.0, 18.0)
        ]
    assert 'solid_log10visc from 22.0 to 18.0' in caplog.text
    assert 'const_log10visc' in caplog.text


@pytest.mark.parametrize('module', ['aragog', 'dummy'])
def test_resume_compares_the_constant_melt_used_by_the_surface(tmp_path, caplog, module):
    """A convective skin reads the constant melt viscosity even above a dummy mantle."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.module = module
    config.atmos_clim.surf_state = 'skin'
    config.atmos_clim.surface_d = 'convection'
    record = tmp_path / 'init_coupler.toml'
    for law in ('constant', 'mgsio3'):
        ie.melt_viscosity = law
        config.write(record, {'interior_energetics.melt_log10visc': -2.0})
        if law == 'constant':
            with pytest.raises(ResumeSeparationLawError, match='melt_log10visc') as err:
                check_resume_separation_laws(config, path, tmp_path)
            assert 'written with -2.0' in str(err.value)
        else:
            with caplog.at_level(logging.INFO, logger=LOGGER):
                assert check_resume_separation_laws(config, path, tmp_path) == []
            assert 'melt_log10visc' in caplog.text


@pytest.mark.parametrize('constant', [False, True])
@pytest.mark.parametrize('module', ['boundary', 'dummy'])
def test_other_mantles_do_not_acquire_a_phase_law_on_resume(tmp_path, caplog, module, constant):
    """The dummy interior logs unused values. The boundary module has a separate law."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.module = module
    config.write(
        tmp_path / 'init_coupler.toml', {'interior_energetics.const_properties': not constant}
    )
    ie.const_properties = constant
    ie.const_log10visc = 4.0
    ie.solid_log10visc = 17.0
    ie.melt_log10visc = -1.0
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    for field in ('const_properties', 'const_log10visc', 'solid_log10visc', 'melt_log10visc'):
        notes = [r for r in caplog.records if f'interior_energetics.{field} ' in r.getMessage()]
        if module == 'boundary':
            assert not notes
        else:
            assert len(notes) == 1 and notes[0].levelno == logging.INFO
            assert 'surface laws of the resume do not use it' in notes[0].getMessage()


@settings(
    max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    old=st.one_of(
        st.booleans(), st.floats(), st.sampled_from([0, 1, 'false', float('nan'), float('inf')])
    )
)
def test_resume_distinguishes_the_constant_property_switch_from_numbers(tmp_path, old):
    """Only the boolean false matches the default, even though zero compares equal to false."""
    config, path = _user_config(tmp_path)
    key = 'interior_energetics.const_properties'
    config.write(tmp_path / 'init_coupler.toml', {key: old})
    assert config.interior_energetics.const_properties is False
    if old is False:
        assert check_resume_separation_laws(config, path, tmp_path) == []
    else:
        with pytest.raises(ResumeSeparationLawError, match=key):
            check_resume_separation_laws(config, path, tmp_path)


def test_a_damaged_spider_record_cannot_hide_the_blend_width(tmp_path):
    """Aragog needs the smoothing width from the SPIDER table even if changes are allowed."""
    config, path = _user_config(tmp_path, allow_resume_law_change=True)
    record = tmp_path / 'init_coupler.toml'
    config.write(record)
    doc = tomlkit.parse(record.read_text())
    assert 'matprop_smooth_width' in doc['interior_energetics']['spider']
    doc['interior_energetics']['spider'] = False
    record.write_text(tomlkit.dumps(doc))
    assert tomlkit.parse(record.read_text())['interior_energetics']['spider'] is False
    before = record.read_bytes()
    with pytest.raises(ResumeSeparationLawError, match='interior_energetics.spider'):
        check_resume_separation_laws(config, path, tmp_path)
    assert record.read_bytes() == before


@pytest.mark.parametrize('old', [False, True, 0, '0', float('nan'), float('inf'), -6, 30])
def test_constant_melt_compares_numbers_without_coercion(tmp_path, old):
    """Zero log viscosity means 1 Pa s. A boolean false cannot stand for this value."""
    config, path = _user_config(tmp_path)
    config.interior_energetics.melt_log10visc = 0.0
    key = 'interior_energetics.melt_log10visc'
    config.write(tmp_path / 'init_coupler.toml', {key: old})
    if type(old) is int and old == 0:
        assert check_resume_separation_laws(config, path, tmp_path) == []
        assert config.interior_energetics.melt_log10visc == 0
    else:
        with pytest.raises(ResumeSeparationLawError, match=key) as err:
            check_resume_separation_laws(config, path, tmp_path)
        assert f'written with {old!r}' in str(err.value)


def test_resume_notes_only_unrecorded_parameters_of_the_active_law(tmp_path, caplog):
    """Missing values cannot establish a change, so the log names the values in use."""
    config, path = _user_config(tmp_path)
    record = tmp_path / 'init_coupler.toml'
    config.write(record)
    doc = tomlkit.parse(record.read_text())
    table = doc['interior_energetics']
    for field in ('const_log10visc', 'solid_log10visc', 'const_properties'):
        del table[field]
    del table['spider']['matprop_smooth_width']
    record.write_text(tomlkit.dumps(doc))
    config.interior_energetics.solid_log10visc = 17.0
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    for field in ('solid_log10visc', 'const_properties', 'spider.matprop_smooth_width'):
        assert f'interior_energetics.{field} is not recorded' in caplog.text
    assert '17.0' in caplog.text
    assert 'const_log10visc' not in caplog.text


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_resume_cannot_enable_constant_properties_silently(tmp_path, module):
    """The selector matters whichever law the run requests."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.module = module
    config.write(tmp_path / 'init_coupler.toml')
    ie.const_properties = True
    with pytest.raises(ResumeSeparationLawError, match='const_properties is True') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'written with False' in str(err.value)


@pytest.mark.parametrize('stored_module', ['dummy', 'boundary'])
def test_resume_cannot_infer_a_mantle_law_from_another_model(tmp_path, caplog, stored_module):
    """A record without a mixing-length mantle gives no reference for the phase tables."""
    config, path = _user_config(
        tmp_path,
        mixing_length='constant',
        separation_viscosity='mixture',
        separation_buoyancy='mixture',
    )
    config.write(
        tmp_path / 'init_coupler.toml',
        {
            'interior_energetics.module': stored_module,
            'interior_energetics.solid_log10visc': 18.0,
            'interior_energetics.melt_log10visc': -2.0,
        },
    )
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    assert caplog.text.count('the mantle and surface laws of the run did not use it') == 2


@pytest.mark.parametrize('stored_module, refused', [('dummy', True), ('boundary', False)])
def test_resume_compares_the_melt_only_with_a_surface_that_used_it(
    tmp_path, caplog, stored_module, refused
):
    """A dummy interior can carry a convective surface layer. The boundary module cannot."""
    config, path = _user_config(tmp_path)
    config.interior_energetics.module = 'dummy'
    config.atmos_clim.surf_state = 'skin'
    config.atmos_clim.surface_d = 'convection'
    config.write(
        tmp_path / 'init_coupler.toml',
        {
            'interior_energetics.module': stored_module,
            'interior_energetics.melt_log10visc': -2.0,
        },
    )
    if refused:
        with pytest.raises(ResumeSeparationLawError, match='written with -2.0'):
            check_resume_separation_laws(config, path, tmp_path)
    else:
        with caplog.at_level(logging.INFO, logger=LOGGER):
            assert check_resume_separation_laws(config, path, tmp_path) == []
        assert 'the mantle and surface laws of the run did not use it' in caplog.text


@pytest.mark.parametrize('stored_constant', [False, True])
@pytest.mark.parametrize('constant', [False, True])
def test_a_damaged_spider_table_stops_only_a_law_that_reads_it(
    tmp_path, constant, stored_constant
):
    """Constant properties need no smoothing width, so the damaged entry does not matter."""
    config, path = _user_config(tmp_path)
    config.interior_energetics.const_properties = constant
    record = tmp_path / 'init_coupler.toml'
    config.write(record, {'interior_energetics.const_properties': stored_constant})
    doc = tomlkit.parse(record.read_text())
    doc['interior_energetics']['spider'] = 1
    record.write_text(tomlkit.dumps(doc))
    if constant and stored_constant:
        assert check_resume_separation_laws(config, path, tmp_path) == []
        return
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, tmp_path)
    damaged = f'Invalid interior_energetics.spider table in {record}'
    assert (damaged in str(err.value)) is not constant
    assert ('const_properties is True' in str(err.value)) is constant


@pytest.mark.parametrize(
    'selector, old, new, field, unused_by',
    [
        ('melt_viscosity', 'mgsio3', 'constant', 'melt_log10visc', 'run did'),
        ('melt_viscosity', 'constant', 'mgsio3', 'melt_log10visc', 'resume do'),
        ('const_properties', True, False, 'solid_log10visc', 'run did'),
        ('const_properties', False, True, 'const_log10visc', 'run did'),
        ('const_properties', False, True, 'rfront_loc', 'resume do'),
        ('aragog.rheology.enabled', False, True, 'solid_log10visc', 'run did'),
    ],
)
def test_a_refusal_names_no_value_that_only_one_law_reads(
    tmp_path, caplog, selector, old, new, field, unused_by
):
    """A change of the law stops the resume. The refusal does not ask for a value back that
    only the old or only the new law reads, and the allowed switch logs it."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    if selector == 'aragog.rheology.enabled':
        ie.const_properties = True
        ie.aragog.rheology.enabled = new
    else:
        setattr(ie, selector, new)
    prefix = 'interior_energetics.'
    config.write(tmp_path / 'init_coupler.toml', {prefix + selector: old, prefix + field: 0.5})
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert f'{prefix}{selector} is {new!r}' in str(err.value)
    assert field not in str(err.value)
    ie.aragog.allow_resume_law_change = True
    with caplog.at_level(logging.INFO, logger=LOGGER):
        changes = check_resume_separation_laws(config, path, tmp_path)
    assert changes == [(selector.removeprefix('aragog.'), old, new)]
    notes = [r for r in caplog.records if f'{prefix}{field} changes from 0.5' in r.getMessage()]
    assert len(notes) == 1 and notes[0].levelno == logging.INFO
    assert f'laws of the {unused_by} not use it' in notes[0].getMessage()


@pytest.mark.parametrize(
    'record, constant, rheology, field, refused',
    [
        ('', False, False, 'solid_log10visc', True),
        ('', False, False, 'melt_log10visc', True),
        ('', True, False, 'const_log10visc', True),
        ('', True, True, 'solid_log10visc', True),
        ('module = "aragog"', True, True, 'solid_log10visc', False),
        ('[interior_energetics.aragog]', True, True, 'solid_log10visc', True),
        ('aragog = {lid_mush_base = false}', True, True, 'solid_log10visc', False),
        ('[interior_energetics.aragog.rheology]', True, True, 'solid_log10visc', False),
    ],
)
def test_an_incomplete_record_still_shows_which_values_the_run_used(
    tmp_path, record, constant, rheology, field, refused
):
    """An unknown module or property switch counts as that of the resume, an absent melt law
    as the constant. A record that names a module or an Aragog law ran without the rheology
    unless it holds the switch."""
    config, path = _user_config(tmp_path)
    ie = config.interior_energetics
    ie.const_properties = constant
    ie.aragog.rheology.enabled = rheology
    (tmp_path / 'init_coupler.toml').write_text(
        f'[interior_energetics]\nmixing_length = "constant"\n{field} = 0.5\n{record}\n'
    )
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, tmp_path)
    asked = f'{field} is {getattr(ie, field)!r}'
    assert (asked in str(err.value) and 'written with 0.5' in str(err.value)) is refused
    assert ('rheology.enabled is True' in str(err.value)) is not refused
