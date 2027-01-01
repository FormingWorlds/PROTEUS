"""
Unit tests for proteus.interior_energetics.resume_laws: the check that a resumed
aragog run keeps the separation laws it was written with.

Invariant: a resumed run continues under one separation law. The stored laws are the
``interior_energetics.aragog`` fields of the run's ``init_coupler.toml``; a stored value
that differs from the new config refuses the resume, unless
``allow_resume_law_change`` is set. An aragog record without ``separation_viscosity``
counts as ``'melt'``, one without ``separation_heat`` as ``'interval'``; any other law the run
did not record, and each law of a record of another interior module, resume only when the new
config file sets the field.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import tomlkit

pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, example, given, settings  # noqa: E402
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
        ('separation_heat', 'interval', 'phase'),
        ('separation_heat', 'phase', 'interval'),
    ],
    ids=[
        'buoyancy solid to mixture',
        'buoyancy mixture to solid',
        'drag melt to mixture',
        'drag mixture to melt',
        'heat interval to phase',
        'heat phase to interval',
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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('allow', [False, True])
def test_an_aragog_record_without_the_heat_ran_under_that_of_the_whole_interval(
    tmp_path, caplog, allow
):
    """An Aragog run that records no ``separation_heat`` was made with ``'interval'``: a resume
    under the default stops, or goes on with 1 warning when the law may change, and a resume
    under ``'interval'`` is quiet."""
    out = _stored_run(tmp_path, drop=('separation_heat',))
    config, path = _user_config(tmp_path, allow_resume_law_change=allow)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        if allow:
            changed = [('separation_heat', 'interval', 'phase')]
            assert check_resume_separation_laws(config, path, out) == changed
        else:
            with pytest.raises(
                ResumeSeparationLawError, match="separation_heat is 'phase'"
            ) as e:
                check_resume_separation_laws(config, path, out)
            assert "written with 'interval'" in str(e.value) and 'the default' in str(e.value)
    assert sum('separation_heat' in r.getMessage() for r in caplog.records) == allow
    caplog.clear()
    config, path = _user_config(tmp_path, separation_heat='interval')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, out) == []
    assert caplog.records == []


@pytest.mark.physics_invariant
@pytest.mark.parametrize('recorded', ['interval', None], ids=['recorded', 'not recorded'])
@pytest.mark.parametrize(
    'ran_with, resumes_with, refused',
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
        (None, False, True),
    ],
    ids=['off, off', 'on, off', 'off, on', 'on, on', 'not recorded, off'],
)
def test_the_heat_counts_only_where_melt_moves_against_crystals(
    tmp_path, recorded, ran_with, resumes_with, refused
):
    """The heat acts only in the gravitational separation, so a changed heat stops the resume
    unless trans_grav_sep is off in the run and in the resume; a record without that switch
    counts as on. The buoyancy also sets the melt drainage and the drag has no exception, so
    both are compared without the separation too."""

    def file_without(separation, **aragog):
        config, path = _user_config(tmp_path, 'constant', **aragog)
        switch = f"mixing_length = 'constant'\n    trans_grav_sep = {str(separation).lower()}\n"
        path.write_text(path.read_text().replace("mixing_length = 'constant'\n", switch))
        config = read_config_object(path)
        assert config.interior_energetics.trans_grav_sep is separation
        return config, path

    out = tmp_path / 'run'
    out.mkdir()
    stated = file_without(ran_with is not False, separation_heat='interval')[0]
    stated.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    if recorded is None:
        del doc['interior_energetics']['aragog']['separation_heat']
    if ran_with is None:
        del doc['interior_energetics']['trans_grav_sep']
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    config, path = file_without(resumes_with, separation_heat='phase')
    try:
        answer = check_resume_separation_laws(config, path, out)
    except ResumeSeparationLawError as refusal:
        answer = str(refusal)
    assert "separation_heat is 'phase'" in answer if refused else answer == []
    for law in ({'separation_viscosity': 'melt'}, {'separation_buoyancy': 'solid'}):
        config, path = file_without(resumes_with, separation_heat='interval', **law)
        ((field, value),) = law.items()
        with pytest.raises(ResumeSeparationLawError, match=f"{field} is '{value}'"):
            check_resume_separation_laws(config, path, out)


def test_a_spider_record_without_the_separation_switch_counts_as_a_run_with_separation(
    tmp_path,
):
    """SPIDER separates melt and crystals too, so an Aragog resume with the separation off needs a
    stated heat after a SPIDER record that holds neither the switch nor a heat."""
    config, _ = _user_config(tmp_path, 'constant')
    config.interior_energetics.module = 'spider'
    out = tmp_path / 'run'
    out.mkdir()
    config.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    del doc['interior_energetics']['trans_grav_sep']
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    laws = {'separation_viscosity': 'melt', 'separation_buoyancy': 'mixture'}
    config, path = _user_config(tmp_path, 'constant', **laws)
    config.interior_energetics.trans_grav_sep = False
    with pytest.raises(ResumeSeparationLawError, match='separation_heat is not recorded'):
        check_resume_separation_laws(config, path, out)
    config, path = _user_config(tmp_path, 'constant', **laws, separation_heat='interval')
    config.interior_energetics.trans_grav_sep = False
    assert check_resume_separation_laws(config, path, out) == []


@pytest.mark.parametrize('heat', ['phase', 'interval'])
def test_the_record_of_a_run_holds_its_heat(tmp_path, heat):
    """The run writes the heat it used into its record as ``start()`` does, also when it is the
    default, and a resume under the other heat stops."""
    config, _ = _user_config(tmp_path, separation_heat=heat, allow_resume_law_change=True)
    record = tmp_path / 'init_coupler.toml'
    config.write(record, overrides=RECORD_OVERRIDES)
    stored = tomlkit.parse(record.read_text())['interior_energetics']['aragog']
    assert (stored['separation_heat'], stored['allow_resume_law_change']) == (heat, False)
    other = {'phase': 'interval', 'interval': 'phase'}[heat]
    config, path = _user_config(tmp_path, separation_heat=other)
    with pytest.raises(ResumeSeparationLawError, match=f"separation_heat is '{other}'"):
        check_resume_separation_laws(config, path, tmp_path)


def test_a_run_from_a_file_without_the_heat_records_that_of_aragog(tmp_path):
    """A file that leaves ``separation_heat`` out runs under the default of Aragog itself, and the
    record says so: the same file resumes, and one with ``'interval'`` is refused."""
    from aragog.separation import SEPARATION_HEAT_DEFAULT

    config, path = _user_config(tmp_path)
    assert 'separation_heat' not in path.read_text()
    record = tmp_path / 'init_coupler.toml'
    config.write(record, overrides=RECORD_OVERRIDES)
    stored = tomlkit.parse(record.read_text())['interior_energetics']['aragog']
    assert stored.get('separation_heat') == SEPARATION_HEAT_DEFAULT == 'phase'
    assert check_resume_separation_laws(config, path, tmp_path) == []
    config, path = _user_config(tmp_path, separation_heat='interval')
    with pytest.raises(ResumeSeparationLawError, match="separation_heat is 'interval'"):
        check_resume_separation_laws(config, path, tmp_path)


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
def test_a_run_without_a_usable_record_needs_each_law_in_the_config_file(tmp_path, content):
    """With no record that names the interior module, no law is guessed: the resume stops until
    the config file sets all 3, and then takes them as set, 'mixture' viscosity included."""
    out = tmp_path / 'run'
    out.mkdir()
    if content is not None:
        (out / 'init_coupler.toml').write_bytes(content)
    config, path = _user_config(tmp_path, separation_buoyancy='mixture')
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    message = str(err.value)
    assert 'separation_viscosity is not recorded' in message
    assert 'separation_heat is not recorded' in message
    assert "'melt'" not in message and "'interval'" not in message
    assert 'separation_buoyancy' not in message
    config, path = _user_config(
        tmp_path,
        mixing_length='constant',
        separation_buoyancy='mixture',
        separation_viscosity='mixture',
        separation_heat='phase',
    )
    assert check_resume_separation_laws(config, path, out) == []


def _record_without_module(tmp_path):
    """A run directory whose init_coupler.toml holds the laws but no interior module."""
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'init_coupler.toml').write_text(
        "[interior_energetics]\nmixing_length = 'constant'\n"
        "[interior_energetics.aragog]\nseparation_viscosity = 'mixture'\n"
        "separation_buoyancy = 'solid'\nseparation_heat = 'phase'\n"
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
    cell fields, so the only notes are one per cell field that the snapshot radii decide."""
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
    noted = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert len(noted) == 2 and all('radii of the interior snapshot' in m for m in noted)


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
    resume between two Aragog segments, takes the 3 laws as unrecorded: the config file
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
    assert 'separation_heat is not recorded' in message
    assert f"names interior module '{stored_module}'" in message
    laws = {'separation_viscosity': 'mixture', 'separation_buoyancy': 'mixture'}
    config, path = _user_config(tmp_path, 'constant', **laws, separation_heat='phase')
    assert check_resume_separation_laws(config, path, out) == []
    # With the separation off in the record and in the resume the heat acts in neither.
    doc['interior_energetics']['trans_grav_sep'] = False
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    config, path = _user_config(tmp_path, 'constant', **laws)
    with pytest.raises(ResumeSeparationLawError, match='separation_heat is not recorded'):
        check_resume_separation_laws(config, path, out)
    line = "mixing_length = 'constant'\n"
    path.write_text(path.read_text().replace(line, line + 'trans_grav_sep = false\n'))
    assert check_resume_separation_laws(read_config_object(path), path, out) == []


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
    """A record without interior_energetics.module that holds the 3 laws is compared like any
    record, so a config file that sets none of them resumes when its defaults match. The record
    holds no cell fields (the uniform mesh), which the file keeps."""
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'init_coupler.toml').write_text(
        "[interior_energetics]\nmixing_length = 'constant'\n"
        "[interior_energetics.aragog]\nseparation_viscosity = 'mixture'\n"
        "separation_buoyancy = 'mixture'\nseparation_heat = 'phase'\n"
    )
    config, path = _user_config(tmp_path, cmb_cell_thickness=0.0, surface_cell_thickness=0.0)
    assert 'separation_' not in path.read_text()  # the file sets no law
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


@pytest.fixture(params=['table', 'dotted'])
def rheology_file(tmp_path, request):
    """Write the requested law with a table header or with dotted keys."""

    def write(enabled):
        """Keep an unrelated setting beside the rheology keys."""
        values = {'enabled': enabled}
        if enabled:
            values.update(
                activation_energy=300000,
                activation_volume=1e-6,
                activation_volume_decay_pressure=5e10,
            )
        text = MINIMAL.read_text() + '\n[interior_energetics.aragog]\nbackend = "numpy"\n'
        if request.param == 'table':
            text += '[interior_energetics.aragog.rheology]\n'
        else:
            values = {f'rheology.{key}': value for key, value in values.items()}
        path = tmp_path / 'user.toml'
        text += ''.join(f'{k} = {tomlkit.item(v).as_string()}\n' for k, v in values.items())
        path.write_text(text)
        return path

    return write


def _check_rheology_hint(path, out, stored, hint):
    """Require the recorded switch and the complete action before removing the settings."""
    with pytest.raises(ResumeSeparationLawError, match='rheology.enabled') as err:
        check_resume_separation_laws(read_config_object(path), path, out)
    message = str(err.value)
    assert 'allow_resume_law_change' in message
    assert f'written with {stored}; {hint} to keep the law' in message
    assert 'enabled = true' not in message and 'set it to' not in message
    doc = tomlkit.parse(path.read_text())
    del doc['interior_energetics']['aragog']['rheology']
    assert doc['interior_energetics']['aragog']['backend'] == 'numpy'
    return doc


@pytest.mark.parametrize('stored,partial', [(True, False), (False, False), (False, True)])
def test_resume_hint_replaces_all_rheology_settings(tmp_path, rheology_file, stored, partial):
    """Replace even the keys missing from the record when the rheology switch differs."""
    out = _rheology_run(tmp_path, stored)
    record = out / 'init_coupler.toml'
    saved = tomlkit.parse(record.read_text())
    rheology = saved['interior_energetics']['aragog']['rheology']
    if stored:
        rheology.update(
            activation_energy=300000,
            activation_volume=1e-6,
            activation_volume_decay_pressure=5e10,
        )
    if partial:
        for key in (
            'activation_energy',
            'activation_volume',
            'activation_volume_decay_pressure',
        ):
            del rheology[key]
    record.write_text(tomlkit.dumps(saved))
    path = rheology_file(not stored)
    hint = (
        f'replace all rheology settings in {path}, including dotted keys, '
        f'with the [interior_energetics.aragog.rheology] table from {record}'
    )
    doc = _check_rheology_hint(path, out, stored, hint)
    doc['interior_energetics']['aragog']['rheology'] = rheology
    path.write_text(tomlkit.dumps(doc))
    restored = read_config_object(path)
    assert restored.interior_energetics.aragog.rheology.enabled is stored
    assert check_resume_separation_laws(restored, path, out) == []


def test_resume_hint_removes_all_rheology_settings(tmp_path, rheology_file):
    """Remove all rheology settings if the run has no recorded table."""
    out = _rheology_run(tmp_path, None)
    path = rheology_file(True)
    hint = f'remove all rheology settings from {path}, including dotted keys'
    doc = _check_rheology_hint(path, out, False, hint)
    path.write_text(tomlkit.dumps(doc))
    restored = read_config_object(path)
    assert not restored.interior_energetics.aragog.rheology.enabled
    assert check_resume_separation_laws(restored, path, out) == []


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
    hint = str(err.value).split('set it to ')[1].split(' to keep')[0]
    assert tomlkit.parse(f'lid_mush_base = {hint}')['lid_mush_base'] is bool(stored)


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
        "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n    separation_heat = 'phase'\n"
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
        "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n    separation_heat = 'phase'\n"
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
    's_top_inf': (0.22, 0.25),
    'c_theta': (0.15, 0.5),
}


def _rheology_case(folder, field, stored, new, allow=False, enabled=(True, True)):
    """A run recording ``field = stored`` and its resume with ``field = new`` (None: no such
    field), with the rheology ``enabled`` in the run and in the resume."""
    out = Path(folder) / 'run'
    out.mkdir()
    config, _ = _user_config(out)
    config.write(out / 'init_coupler.toml')
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    rheology = {'enabled': enabled[0]}
    if stored is not None:
        rheology[field] = stored
    doc['interior_energetics']['aragog']['rheology'] = rheology
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    text = MINIMAL.read_text() + (
        f'\n[interior_energetics.aragog]\n    allow_resume_law_change = {str(allow).lower()}\n'
        '[interior_energetics.aragog.rheology]\n'
        f'    enabled = {str(enabled[1]).lower()}\n'
    )
    if new is not None:
        text += f'    {field} = {new}\n'
    path = Path(folder) / 'user.toml'
    path.write_text(text)
    return read_config_object(path), path, out


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
@pytest.mark.parametrize('case', ['other_to_default', 'default_to_other', 'unrecorded'])
def test_a_changed_rheology_law_refuses_the_resume(tmp_path, field, case):
    """The 3 slope settings set the viscous mixing length and the other 3 fields the solid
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
def test_a_resume_file_without_the_rheology_law_of_the_run_is_refused(tmp_path, field):
    """The run recorded another value than the default and the resume file does not hold the
    field: the refusal says that the value comes from the default, and gives the recorded one."""
    default, other = RHEOLOGY_LAWS[field]
    config, path, out = _rheology_case(tmp_path, field, other, None)
    with pytest.raises(ResumeSeparationLawError, match=f'written with {other}') as err:
        check_resume_separation_laws(config, path, out)
    assert f'{field} is {default} (the default; {path} does not set it)' in str(err.value)


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
@pytest.mark.parametrize('recorded', [True, False])
def test_an_unchanged_rheology_law_resumes(tmp_path, field, recorded):
    """The value of the run resumes with no switch: the recorded value, or the default over a
    record without the field, which is the Aragog default."""
    from aragog.rheology import SolidRheologyParams

    default, other = RHEOLOGY_LAWS[field]
    assert default == getattr(SolidRheologyParams(), field)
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


@pytest.mark.parametrize('field', RHEOLOGY_LAWS)
@pytest.mark.parametrize('enabled', [(True, False), (False, True)])
def test_a_rheology_law_is_not_compared_unless_both_sides_read_it(tmp_path, field, enabled):
    """The allow switch turns the rheology on or off at a resume. One side then does not read
    the field, so the change of the rheology is the only switch, although the values differ."""
    default, other = RHEOLOGY_LAWS[field]
    config, path, out = _rheology_case(tmp_path, field, other, None, True, enabled)
    assert getattr(config.interior_energetics.aragog.rheology, field) == default
    assert check_resume_separation_laws(config, path, out) == [('rheology.enabled', *enabled)]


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
        text += "    separation_viscosity = 'mixture'\n    separation_buoyancy = 'mixture'\n    separation_heat = 'phase'\n"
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


CREEP = "    solid_creep = 'nishihara2023'\n"
EVEN = "    solid_creep = 'constant'\n    solid_viscosity = 1.0e16\n"
SOFT = "    solid_creep = 'constant'\n    solid_viscosity = 1.0e14\n"
POOR = '    k_core = 40.0\n'


def _core_resume(folder, out, law, allow=False):
    """Settings that a resume of the run ``out`` under ``law`` switches: (setting, old, new)."""
    config, path = _core_config(folder, law=law, allow=allow)
    return check_resume_separation_laws(config, path, out)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('run', 'resume', 'changes'),
    [
        ('', CREEP, [('solid_creep', 'none', 'nishihara2023')]),
        (CREEP, '', [('solid_creep', 'nishihara2023', 'none')]),
        (SOFT, EVEN, [('solid_viscosity', 1e14, 1e16)]),
        (
            CREEP,
            EVEN,
            [('solid_creep', 'nishihara2023', 'constant'), ('solid_viscosity', 'none', 1e16)],
        ),
        (CREEP, CREEP + POOR, [('k_core', 130.0, 40.0)]),
        (EVEN + POOR, EVEN, [('k_core', 40.0, 130.0)]),
    ],
    ids=['law on', 'law off', 'viscosity', 'other law', 'conductivity', 'back to 130'],
)
def test_a_resume_keeps_the_heat_law_of_the_solid_core(tmp_path, run, resume, changes):
    """Another law of the solid iron changes the CMB heat flow of a frozen core, so a resume
    refuses it unless the allow switch is set; the law of the run passes. The conductivity of
    the iron belongs to the law."""
    out = _core_run(tmp_path, law=run)
    with pytest.raises(ResumeSeparationLawError, match='solid_creep|solid_viscosity|k_core'):
        _core_resume(tmp_path, out, resume)
    assert _core_resume(tmp_path, out, run) == []
    switches = [(f'core_module.{name}', old, new) for name, old, new in changes]
    assert _core_resume(tmp_path, out, resume, allow=True) == switches


@pytest.mark.parametrize(('run', 'resume'), [('', POOR), (CREEP, POOR), ('', CREEP + POOR)])
def test_the_conductivity_without_a_layer_is_no_law(tmp_path, run, resume):
    """Without a solid layer in both parts of the run ``k_core`` sets no heat flux that the run
    and the resume share, so a resume can change it; only the law itself is reported."""
    out = _core_run(tmp_path, law=run)
    config, path = _core_config(tmp_path, law=resume, allow=True)
    names = [name for name, _, _ in check_resume_separation_laws(config, path, out)]
    assert config.interior_energetics.aragog.core_module.k_core == pytest.approx(40.0)
    assert names == ([] if run == '' and 'creep' not in resume else ['core_module.solid_creep'])


def test_a_law_without_a_recorded_conductivity_ran_under_130(tmp_path):
    """A record that names a creep law but no ``k_core`` belongs to a run with 130 W/m/K."""
    out = _core_run(tmp_path, law=CREEP)
    record = out / 'init_coupler.toml'
    text = record.read_text()
    assert text.count('k_core = 130.0\n') == 1
    record.write_text(text.replace('k_core = 130.0\n', ''))
    assert _core_resume(tmp_path, out, CREEP) == []
    switches = [('core_module.k_core', 130.0, 40.0)]
    assert _core_resume(tmp_path, out, CREEP + POOR, allow=True) == switches


def test_a_recorded_conductivity_of_true_is_not_one(tmp_path):
    """``true`` in the record is no conductivity, so a resume with 1.0 W/m/K does not match it."""
    out = _core_run(tmp_path, law=CREEP + '    k_core = 1.0\n')
    record = out / 'init_coupler.toml'
    assert _core_resume(tmp_path, out, CREEP + '    k_core = 1.0\n') == []
    text = record.read_text()
    assert text.count('k_core = 1.0\n') == 1
    record.write_text(text.replace('k_core = 1.0\n', 'k_core = true\n'))
    with pytest.raises(ResumeSeparationLawError, match='k_core is 1.0 .* written with True'):
        _core_resume(tmp_path, out, CREEP + '    k_core = 1.0\n')


@pytest.mark.physics_invariant
def test_a_run_without_a_recorded_heat_law_ran_without_a_layer(tmp_path):
    """A record that does not name the law belongs to a run without the solid layer."""
    out = _core_run(tmp_path)
    doc = tomlkit.parse((out / 'init_coupler.toml').read_text())
    core = doc['interior_energetics']['aragog']['core_module']
    del core['solid_creep'], core['solid_viscosity']
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(doc))
    assert 'solid_creep' not in (out / 'init_coupler.toml').read_text()
    assert _core_resume(tmp_path, out, '') == []
    switches = [('core_module.solid_creep', 'none', 'nishihara2023')]
    assert _core_resume(tmp_path, out, CREEP, allow=True) == switches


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
        tmp_path,
        'constant',
        separation_viscosity='melt',
        separation_buoyancy='mixture',
        separation_heat='phase',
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


@pytest.mark.parametrize(
    'field,value,volume',
    [
        ('activation_energy', 300000, 0),
        ('activation_volume', 4.5e-6, 0),
        ('activation_volume_decay_pressure', 50e9, 0),
        ('activation_volume_decay_pressure', 50e9, 1e-6),
    ],
)
@pytest.mark.parametrize('reverse', [False, True])
def test_activation_change_on_resume(tmp_path, caplog, field, value, volume, reverse):
    """Compare every setting in both directions, even the decay pressure at zero volume."""
    from tests.interior_energetics.test_aragog_top_slope import _config

    base = {'enabled': 'true', 'activation_volume': volume}
    if field != 'activation_energy':
        base['activation_energy'] = 300000
    changed = {**base, field: value}
    stored, new = (changed, base) if reverse else (base, changed)
    record = tmp_path / 'init_coupler.toml'
    previous = _config(tmp_path, stored)
    previous.write(record)
    assert check_resume_separation_laws(read_config_object(record), record, tmp_path) == []
    config = _config(tmp_path, new)
    path = tmp_path / 'user.toml'
    with pytest.raises(ResumeSeparationLawError, match=field):
        check_resume_separation_laws(config, path, tmp_path)
    config.interior_energetics.aragog.allow_resume_law_change = True
    old_value = getattr(previous.interior_energetics.aragog.rheology, field)
    new_value = getattr(config.interior_energetics.aragog.rheology, field)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert check_resume_separation_laws(config, path, tmp_path) == [
            (f'rheology.{field}', old_value, new_value)
        ]
    (warning,) = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    old_text, new_text = (repr('none' if v is None else v) for v in (old_value, new_value))
    assert f'rheology.{field} from {old_text} to {new_text}' in warning


@settings(max_examples=10, deadline=None)
@given(energy=st.floats(min_value=5e-324, allow_infinity=False))
def test_activation_energy_missing_from_record(energy):
    """An omitted energy selects homologous viscosity. A positive energy changes that law."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        config, path, out = _rheology_case(folder, 'activation_energy', None, None)
        assert check_resume_separation_laws(config, path, out) == []
        config.interior_energetics.aragog.rheology.activation_energy = energy
        with pytest.raises(ResumeSeparationLawError, match='activation_energy'):
            check_resume_separation_laws(config, path, out)


@pytest.mark.parametrize('stored', [None, 'none', 400000])
def test_resume_energy_hint_restores_the_recorded_law(tmp_path, stored):
    """The suggested TOML value must restore the law even for an omitted energy."""
    config, path, out = _rheology_case(tmp_path, 'activation_energy', stored, 300000)
    with pytest.raises(ResumeSeparationLawError, match='activation_energy') as exc:
        check_resume_separation_laws(config, path, out)
    hint = str(exc.value).split('set it to ')[1].split(' to keep')[0]
    line = 'activation_energy = 300000'
    assert path.read_text().count(line) == 1
    path.write_text(path.read_text().replace(line, f'activation_energy = {hint}'))
    assert check_resume_separation_laws(read_config_object(path), path, out) == []


def _agni_run(folder, moist=False, kstop=None):
    """Record an AGNI run and return its config and the path of its record."""
    config, path = _user_config(folder)
    agni = config.atmos_clim.agni
    agni.convection_moist = moist
    agni.convection_kstop = kstop
    config.write(path)
    config = read_config_object(path)
    record = folder / 'init_coupler.toml'
    config.write(record)
    return config, path, record


@pytest.mark.physics_invariant
@pytest.mark.parametrize('interior', ['aragog', 'spider', 'dummy', 'boundary'])
@pytest.mark.parametrize('old, new', [(False, True), (True, False)])
def test_resume_keeps_agni_moist_convection(tmp_path, interior, old, new):
    """An interior law override cannot change the atmospheric convection law."""
    config, path, record = _agni_run(tmp_path, old)
    config.interior_energetics.module = interior
    config.interior_energetics.aragog.allow_resume_law_change = True
    config.atmos_clim.agni.convection_moist = new
    config.write(path)
    before = record.read_bytes()
    with pytest.raises(
        ResumeSeparationLawError, match='atmos_clim.agni.convection_moist'
    ) as err:
        check_resume_separation_laws(config, path, tmp_path)
    message = str(err.value)
    assert f'convection_moist is {str(new).lower()} in {path}' in message
    assert f'convection_moist = {str(old).lower()} (from {record})' in message
    assert record.read_bytes() == before


@pytest.mark.physics_invariant
@settings(
    max_examples=12, suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None
)
@given(kstop=st.one_of(st.none(), st.sampled_from([1e-8, 0.03, 1e8]), st.floats(1e-8, 1e8)))
@example(kstop=0.03)
@example(kstop=None)
def test_resume_keeps_agni_stop_coefficient(tmp_path, kstop):
    """The coefficient in m²/s survives a config round trip and cannot change on resume."""
    config, path, record = _agni_run(tmp_path, True, kstop)
    assert check_resume_separation_laws(config, path, tmp_path) == []
    new = {None: 0.03, 0.03: 0.1}.get(kstop)
    config.atmos_clim.agni.convection_kstop = new
    before = record.read_bytes()
    with pytest.raises(
        ResumeSeparationLawError, match='atmos_clim.agni.convection_kstop'
    ) as err:
        check_resume_separation_laws(config, path, tmp_path)
    for coefficient in (kstop, new):
        expected = '"none"' if coefficient is None else repr(coefficient)
        assert expected in str(err.value)
    assert record.read_bytes() == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stored', [True, False, None])
@pytest.mark.parametrize('requested', [True, False, None])
def test_resume_keeps_agni_helium_density(tmp_path, stored, requested):
    """An omitted helium setting means the van der Waals law on either side."""
    config, path, record = _agni_run(tmp_path)
    for file, value in ((record, stored), (path, requested)):
        doc = tomlkit.parse(file.read_text())
        agni = doc['atmos_clim']['agni']
        agni['real_gas'] = True
        if value is None:
            assert agni.pop('helium_table') is False
        else:
            agni['helium_table'] = value
        file.write_text(tomlkit.dumps(doc))
    config = read_config_object(path)
    config.interior_energetics.aragog.allow_resume_law_change = True
    before = record.read_bytes()
    if bool(stored) == bool(requested):
        assert check_resume_separation_laws(config, path, tmp_path) == []
    else:
        with pytest.raises(ResumeSeparationLawError, match='helium_table') as err:
            check_resume_separation_laws(config, path, tmp_path)
        message = str(err.value)
        assert f'atmos_clim.agni.helium_table = {str(bool(stored)).lower()}' in message
        assert str(record) in message and str(path) in message
        if requested is None:
            assert 'the default without atmos_clim.agni.helium_table' in message
    assert record.read_bytes() == before


@settings(
    max_examples=12, suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None
)
@given(
    bad=st.one_of(st.integers(-2, 2), st.floats(), st.sampled_from(['false', 'true', 'none']))
)
@example(bad=0)
@example(bad=1)
@example(bad=float('nan'))
@example(bad=float('inf'))
def test_resume_requires_boolean_helium_table(tmp_path, bad):
    """A number or string cannot stand in for a saved boolean."""
    config, path, record = _agni_run(tmp_path)
    doc = tomlkit.parse(record.read_text())
    doc['atmos_clim']['agni']['helium_table'] = bad
    record.write_text(tomlkit.dumps(doc))
    with pytest.raises(ResumeSeparationLawError, match='helium_table') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert str(record) in str(err.value)


@pytest.mark.physics_invariant
def test_resume_uses_agni_defaults_for_absent_fields(tmp_path):
    """A record without either field permits only dry convection without a stop."""
    config, path, record = _agni_run(tmp_path)
    doc = tomlkit.parse(record.read_text())
    agni = doc['atmos_clim']['agni']
    assert agni.pop('convection_moist') is False
    assert agni.pop('convection_kstop') == 'none'
    record.write_text(tomlkit.dumps(doc))
    assert check_resume_separation_laws(config, path, tmp_path) == []
    config.atmos_clim.agni.convection_moist = True
    config.atmos_clim.agni.convection_kstop = 0.03
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'convection_moist' in str(err.value) and 'convection_kstop' in str(err.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['janus', 'dummy'])
def test_resume_ignores_inactive_agni(tmp_path, module):
    """A resume without AGNI does not read the inactive convection law."""
    config, path, record = _agni_run(tmp_path, True, 0.03)
    before = record.read_bytes()
    config.atmos_clim.module = module
    config.atmos_clim.agni.convection_kstop = None
    assert check_resume_separation_laws(config, path, tmp_path) == []
    assert record.read_bytes() == before


@settings(
    max_examples=14, suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None
)
@given(
    pair=st.one_of(
        st.tuples(st.just('convection_moist'), st.sampled_from([1, 0, 'true', 'none'])),
        st.tuples(
            st.just('convection_kstop'),
            st.sampled_from([True, False, '0.03', 0, -1, 1e9, float('inf'), float('nan')]),
        ),
    )
)
def test_resume_rejects_malformed_agni_values(tmp_path, pair):
    """A malformed record must not compare equal through True == 1."""
    field, bad = pair
    config, path, record = _agni_run(tmp_path, True, 1.0)
    doc = tomlkit.parse(record.read_text())
    doc['atmos_clim']['agni'][field] = bad
    record.write_text(tomlkit.dumps(doc))
    with pytest.raises(ResumeSeparationLawError, match=field) as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert record.name in str(err.value)
    assert 'agni' in str(err.value)


@pytest.mark.parametrize('key', ['atmos_clim', 'atmos_clim.agni'])
def test_resume_requires_agni_tables(tmp_path, key):
    """A malformed table does not define the legacy defaults."""
    config, path, record = _agni_run(tmp_path)
    record.write_text(f'{key} = false\n')
    with pytest.raises(ResumeSeparationLawError, match=key) as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert f'Invalid {key} table in {record}' in str(err.value)


@pytest.mark.physics_invariant
def test_resume_keeps_recorded_agni_value_when_only_stop_is_absent(tmp_path):
    """A record of moist convection alone means no stop coefficient."""
    config, path, record = _agni_run(tmp_path, True)
    doc = tomlkit.parse(record.read_text())
    assert doc['atmos_clim']['agni'].pop('convection_kstop') == 'none'
    record.write_text(tomlkit.dumps(doc))
    assert check_resume_separation_laws(config, path, tmp_path) == []
    config.atmos_clim.agni.convection_kstop = 0.03
    with pytest.raises(ResumeSeparationLawError, match='convection_kstop'):
        check_resume_separation_laws(config, path, tmp_path)


@pytest.mark.parametrize('module', ['janus', 'dummy'])
def test_resume_ignores_agni_values_in_an_inactive_record(tmp_path, module):
    """Only an AGNI run can record an active AGNI law."""
    config, path, record = _agni_run(tmp_path)
    config.atmos_clim.module = module
    config.atmos_clim.rayleigh = False
    config.atmos_clim.agni.convection_kstop = 0.03
    config.write(record)
    assert read_config_object(record).atmos_clim.module == module
    resume = read_config_object(path)
    assert check_resume_separation_laws(resume, path, tmp_path) == []
    resume.atmos_clim.agni.convection_moist = True
    resume.atmos_clim.agni.convection_kstop = 0.03
    resume.write(path)
    assert check_resume_separation_laws(read_config_object(path), path, tmp_path) == []


def test_resume_identifies_assumed_agni_defaults(tmp_path):
    """An absent record cannot supply the source of a recorded value."""
    config, path, _ = _agni_run(tmp_path, True, 0.03)
    out = tmp_path / 'empty'
    out.mkdir()
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert 'assumed because' in str(err.value)
    assert 'convection_moist = false' in str(err.value)
    assert 'convection_kstop = "none"' in str(err.value)


def test_resume_names_agni_default_in_new_file(tmp_path):
    """A resume can omit a key that the run set."""
    _, _, record = _agni_run(tmp_path, True)
    config, path = _user_config(tmp_path)
    assert 'convection_moist' not in path.read_text()
    with pytest.raises(ResumeSeparationLawError, match='convection_moist') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'the default' in str(err.value) and record.name in str(err.value)


@pytest.mark.parametrize(
    'bad', ['module = false', 'module = "broken"', 'agni.convection_kstop = 0.03']
)
def test_resume_rejects_invalid_agni_record(tmp_path, bad):
    """An invalid module or stop without moist convection is a corrupt record."""
    config, path, record = _agni_run(tmp_path)
    record.write_text(f'[atmos_clim]\n{bad}\n')
    with pytest.raises(ResumeSeparationLawError, match='Invalid .*init_coupler.toml'):
        check_resume_separation_laws(config, path, tmp_path)
    assert record.read_text() == f'[atmos_clim]\n{bad}\n'


@pytest.mark.parametrize('bad_moist', ['yes', 1])
def test_resume_cannot_replace_invalid_agni_switch_with_dry(tmp_path, bad_moist):
    """Only an absent field has a default."""
    config, path, record = _agni_run(tmp_path)
    record.write_text(f'atmos_clim.agni.convection_moist = {bad_moist!r}\n')
    with pytest.raises(ResumeSeparationLawError, match='convection_moist') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert f'Invalid AGNI settings in {record}' in str(err.value)


@pytest.mark.physics_invariant
def test_resume_assumes_dry_without_agni_table(tmp_path):
    """A legacy atmosphere without a table uses dry convection."""
    config, path, record = _agni_run(tmp_path, True)
    record.write_text('atmos_clim.module = "agni"\n')
    with pytest.raises(ResumeSeparationLawError, match='convection_moist') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'convection_moist = false (assumed because' in str(err.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('interior, allow', [('aragog', True), ('spider', False)])
def test_resume_keeps_numeric_agni_stop_across_interiors(tmp_path, interior, allow):
    """A finite coefficient cannot change with the interior choice or permission."""
    config, path, _ = _agni_run(tmp_path, True, 0.03)
    config.interior_energetics.module = interior
    config.interior_energetics.aragog.allow_resume_law_change = allow
    config.atmos_clim.agni.convection_kstop = 1.0
    with pytest.raises(ResumeSeparationLawError, match='convection_kstop') as err:
        check_resume_separation_laws(config, path, tmp_path)
    assert 'convection_kstop = 0.03' in str(err.value)


def _pressure_case(folder, stored, new):
    """Build the resume config and its record, omitting the old rule when stored is None."""
    out = folder / 'run'
    out.mkdir()
    record = out / 'init_coupler.toml'
    path = folder / 'user.toml'
    base = MINIMAL.read_text()
    header = '[interior_struct.zalmoxis]\n'
    assert header in base

    def load(rule):
        path.write_text(base.replace(header, f"{header}    gas_pressure = '{rule}'\n"))
        return read_config_object(path)

    load(stored or 'last_solve').write(record)
    if stored is None:
        doc = tomlkit.parse(record.read_text())
        del doc['interior_struct']['zalmoxis']['gas_pressure']
        record.write_text(tomlkit.dumps(doc))
    return load(new), path, out


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'stored, new', [('last_solve', 'follow'), ('follow', 'last_solve'), (None, 'follow')]
)
def test_a_resume_keeps_the_rule_of_the_mantle_pressure(tmp_path, caplog, stored, new):
    """A mantle that kept the pressures of the solve would jump by all the gas since then when it
    starts to follow the gas at a resume, so the resume stops and names both rules; a run that
    did not record the rule kept the pressures. The allow switch lets it change with 1 warning."""
    config, path, out = _pressure_case(tmp_path, stored, new)
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    old = stored or 'last_solve'
    assert f"interior_struct.zalmoxis.gas_pressure is '{new}' in {path}" in str(err.value)
    assert f"written with '{old}'" in str(err.value)
    config.interior_energetics.aragog.allow_resume_law_change = True
    changes = check_resume_separation_laws(config, path, out)
    assert changes == [('gas_pressure', old, new)]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and f'gas_pressure from {old!r} to {new!r}' in warned[0]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'stored, new', [('last_solve', 'follow'), ('follow', 'last_solve'), (None, 'follow')]
)
def test_the_rule_of_the_mantle_pressure_needs_no_record_of_the_interior(
    tmp_path, caplog, stored, new
):
    """A record that lost its interior table still tells the rule, so the resume stops. Without
    any record the rule is not known, and the resume goes on with a note in the log."""
    config, path, out = _pressure_case(tmp_path, stored, new)
    record = out / 'init_coupler.toml'
    doc = tomlkit.parse(record.read_text())
    del doc['interior_energetics']
    record.write_text(tomlkit.dumps(doc))
    with path.open('a') as file:  # the laws that such a record does not tell
        file.write("\n[interior_energetics]\n    mixing_length = 'constant'\n")
        file.write('[interior_energetics.aragog]\n')
        file.write("    separation_heat = 'phase'\n")
        for law in ('separation_buoyancy', 'separation_viscosity'):
            file.write(f"    {law} = 'mixture'\n")
    config = read_config_object(path)
    with pytest.raises(ResumeSeparationLawError, match=f"gas_pressure is '{new}'"):
        check_resume_separation_laws(config, path, out)
    record.unlink()
    caplog.set_level(logging.INFO)
    assert check_resume_separation_laws(config, path, out) == []
    note = f"interior_struct.zalmoxis.gas_pressure is not recorded for this run; it resumes under '{new}'"
    assert [r.levelno for r in caplog.records if r.getMessage() == note] == [logging.INFO]


@pytest.mark.physics_invariant
def test_a_record_without_a_structure_table_kept_the_pressures_of_the_solve(tmp_path):
    """The interior table alone shows that the run started, and without a rule of its own it kept
    the pressures of the last solve, so a resume that follows the gas stops."""
    config, path, out = _pressure_case(tmp_path, 'last_solve', 'follow')
    record = out / 'init_coupler.toml'
    doc = tomlkit.parse(record.read_text())
    del doc['interior_struct']
    record.write_text(tomlkit.dumps(doc))
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(config, path, out)
    assert f"interior_struct.zalmoxis.gas_pressure is 'follow' in {path}" in str(err.value)
    assert "written with 'last_solve'" in str(err.value)


@pytest.mark.physics_invariant
def test_a_run_that_follows_the_gas_stops_at_a_config_file_without_the_rule(tmp_path):
    """The default rule would take the mantle off the gas; the message says that the file does not
    set the rule, because the user cannot find it there."""
    _, path, out = _pressure_case(tmp_path, 'follow', 'last_solve')
    line = "    gas_pressure = 'last_solve'\n"
    assert path.read_text().count(line) == 1
    path.write_text(path.read_text().replace(line, ''))
    with pytest.raises(ResumeSeparationLawError) as err:
        check_resume_separation_laws(read_config_object(path), path, out)
    key = 'interior_struct.zalmoxis.gas_pressure'
    assert f"{key} is 'last_solve' (the default; {path} does not set it)" in str(err.value)
    assert "written with 'follow'" in str(err.value)


@pytest.mark.physics_invariant
def test_a_run_that_follows_the_gas_cannot_drop_the_rule_with_its_structure_module(tmp_path):
    """A resume with another structure module takes the mantle off the gas, so it is refused as
    a resume with the other rule is."""
    config, path, out = _pressure_case(tmp_path, 'follow', 'last_solve')
    config.interior_struct.module = 'dummy'
    with pytest.raises(ResumeSeparationLawError, match="gas_pressure is 'last_solve'"):
        check_resume_separation_laws(config, path, out)
    config.interior_energetics.aragog.allow_resume_law_change = True
    changes = check_resume_separation_laws(config, path, out)
    assert changes == [('gas_pressure', 'follow', 'last_solve')]


@pytest.mark.parametrize('stored, new', [('follow', 'follow'), (None, 'last_solve')])
def test_a_resume_under_the_same_rule_of_the_mantle_pressure_goes_on(
    tmp_path, caplog, stored, new
):
    """The same rule, also as the default of a run that did not record it, changes no law and
    gives no warning."""
    config, path, out = _pressure_case(tmp_path, stored, new)
    assert check_resume_separation_laws(config, path, out) == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize('name', ['interior_struct', 'interior_struct.zalmoxis'])
def test_a_table_of_the_structure_that_is_no_table_is_refused(tmp_path, name):
    """A damaged record stops the resume with the name of the table."""
    config, path, out = _pressure_case(tmp_path, 'follow', 'follow')
    assert check_resume_separation_laws(config, path, out) == []
    record = tomlkit.parse((out / 'init_coupler.toml').read_text())
    if name == 'interior_struct':
        record['interior_struct'] = 'zalmoxis'
    else:
        record['interior_struct']['zalmoxis'] = 'last_solve'
    (out / 'init_coupler.toml').write_text(tomlkit.dumps(record))
    with pytest.raises(ResumeSeparationLawError, match=f'Invalid {name} table'):
        check_resume_separation_laws(config, path, out)
