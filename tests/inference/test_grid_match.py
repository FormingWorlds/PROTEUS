"""Tests of the comparison between the grid of init_grid and the study.

References:
  - docs/How-to/testing.md
  - docs/How-to/inference.md
"""

# ruff: noqa: E402, I001
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import pytest
import toml

pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')
pytest.importorskip('hypothesis')

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from proteus.config import read_config, structure_config
from proteus.inference import grid_match
from proteus.inference.objective import apply_nested_updates

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

BASE_CONFIG = str(Path(__file__).parent / 'base.toml')
BASE = read_config(BASE_CONFIG)


def _add_case(grid, index, updates, helpfile=True):
    """Write a grid case with the config record that a run of `updates` on the base leaves."""
    case = Path(grid) / f'case_{index:06d}'
    case.mkdir(parents=True)
    run = {'params.out.path': f'grid/{case.name}', 'params.offline': True, **updates}
    config = structure_config(apply_nested_updates(copy.deepcopy(BASE), run), 'case')
    config.write(str(case / 'init_coupler.toml'), overrides=config.linked_defaults())
    if helpfile:
        (case / 'runtime_helpfile.csv').write_text('R_obs\n6.0e6\n', encoding='utf-8')
    return case


def _study(grid, *parameters):
    """Validated parts of an inference config that starts from `grid`."""
    return {
        'init_grid': str(grid),
        'ref_config': BASE_CONFIG,
        'parameters': {k: [0.1, 10.0] for k in parameters},
    }


def _refusal(study):
    """Message with which the study is refused, or None for a study that is accepted."""
    try:
        return grid_match.validate_grid_match(study)
    except ValueError as exc:
        return str(exc)


def test_a_grid_that_differs_only_in_the_inferred_settings_is_accepted(tmp_path):
    """Two inferred axes and other output settings, which every grid case has, do not stop
    the study; the same grid is refused when only one of its axes is inferred."""
    for i, (mass, frac) in enumerate([(0.7, 0.3), (3.0, 0.3), (0.7, 0.6)]):
        _add_case(
            tmp_path,
            i,
            {
                'planet.mass_tot': mass,
                'interior_struct.core_frac': frac,
                'params.out.plot_mod': 0,
                'params.out.logging': 'ERROR',
                'atmos_clim.spectral_cache': '/grid/cache',
            },
        )
    both = _study(tmp_path, 'planet.mass_tot', 'interior_struct.core_frac')
    assert _refusal(both) is None
    with pytest.raises(ValueError) as exc:
        grid_match.validate_grid_match(_study(tmp_path, 'interior_struct.core_frac'))
    study = BASE['planet']['mass_tot']
    assert f'planet.mass_tot: grid 0.7, 3.0; study {study}' in str(exc.value)
    assert 'core_frac' not in str(exc.value) and 'params' not in str(exc.value)


def test_a_grid_of_another_base_config_is_refused_with_every_setting_named(tmp_path):
    """One case with 2 other settings is enough to refuse the grid; a case that never wrote
    a helpfile does not enter the fit and is not compared."""
    _add_case(tmp_path, 0, {'planet.mass_tot': 2.0})
    _add_case(tmp_path, 1, {'orbit.semimajoraxis': 0.5}, helpfile=False)
    study = _study(tmp_path, 'planet.mass_tot')
    assert _refusal(study) is None

    _add_case(tmp_path, 2, {'orbit.semimajoraxis': 0.25, 'params.stop.time.maximum': 5.0e6})
    with pytest.raises(ValueError) as exc:
        grid_match.validate_grid_match(study)
    assert 'orbit.semimajoraxis: grid 0.25; study' in str(exc.value)
    assert 'params.stop.time.maximum: grid 5000000.0; study' in str(exc.value)


def test_a_study_without_a_grid_reads_nothing(tmp_path):
    """init_grid = 'none' passes, also with a reference config that does not exist."""
    study = _study('none', 'planet.mass_tot') | {'ref_config': str(tmp_path / 'no.toml')}
    assert _refusal(study) is None
    with pytest.raises(FileNotFoundError):
        grid_match.validate_grid_match(study | {'init_grid': str(tmp_path)})


def test_a_case_without_a_config_record_is_refused(tmp_path):
    """A case with a helpfile and no init_coupler.toml cannot be compared or read later."""
    case = _add_case(tmp_path, 0, {})
    study = _study(tmp_path, 'planet.mass_tot')
    assert _refusal(study) is None
    (case / 'init_coupler.toml').unlink()
    with pytest.raises(FileNotFoundError, match='case_000000'):
        grid_match.validate_grid_match(study)


_FLOATS = sorted(
    k
    for k, v in grid_match.settings_in_use(copy.deepcopy(BASE), BASE_CONFIG).items()
    if type(v) is float and 0 < v < math.inf
)


@settings(deadline=None, max_examples=80)
@given(key=st.sampled_from(_FLOATS), factor=st.sampled_from([0.5, 1.001, 2.0]))
def test_a_change_of_any_number_of_the_setup_is_found_unless_it_is_inferred(key, factor):
    """Whatever positive number of the config a grid changes, the study is refused and the
    setting is named; the same grid passes when the study infers that setting."""
    value = grid_match.settings_in_use(copy.deepcopy(BASE), BASE_CONFIG)[key] * factor
    run = apply_nested_updates(copy.deepcopy(BASE), {key: value})
    try:
        structure_config(copy.deepcopy(run), 'case')
    except ValueError:
        assume(False)  # the schema refuses this value
    with tempfile.TemporaryDirectory() as grid:
        case = Path(grid) / 'case_000000'
        case.mkdir()
        (case / 'runtime_helpfile.csv').touch()
        (case / 'init_coupler.toml').write_text(toml.dumps(run), encoding='utf-8')
        with pytest.raises(ValueError) as exc:
            grid_match.validate_grid_match(_study(grid))
        assert f'{key}: grid {value}' in str(exc.value)
        assert _refusal(_study(grid, key)) is None


def test_every_ignored_setting_is_a_setting_of_the_config():
    """Each ignored name matches a field of the config, so a renamed field is noticed."""
    config = structure_config(copy.deepcopy(BASE), BASE_CONFIG)
    names = list(grid_match.leaves(config))
    assert len(names) > 500
    for ignored in grid_match.NOT_COMPARED:
        assert any(name.startswith(ignored) for name in names), ignored


_TABLE = {'Time': [1.0e6], 'T_surf': [1500.0]}


@pytest.mark.parametrize(
    ('planned', 'times'),
    [(_TABLE, 'end'), (_TABLE, {'Time': [1.0e6]}), ([1.0e6, 2.0e6], [1.0e6, 3.0e6])],
)
def test_chemistry_schedule_is_compared_as_one_setting(tmp_path, planned, times):
    """A missing entry, a different form and a different later time all change the study."""
    reference = tmp_path / 'reference.toml'
    raw = copy.deepcopy(BASE)
    raw['atmos_chem']['times'] = planned
    reference.write_text(toml.dumps(raw))
    _add_case(tmp_path, 0, {'atmos_chem.times': times})
    study = _study(tmp_path) | {'ref_config': str(reference)}
    with pytest.raises(ValueError, match='atmos_chem.times') as exc:
        grid_match.validate_grid_match(study)
    assert f'study {planned}' in str(exc.value)


@pytest.mark.parametrize(
    ('name', 'value'),
    [
        ('orbit.axial_period', 'none'),
        ('planet.elements.H_budget', 0.0),
        ('params.out.remove_sf', True),
    ],
)
def test_inferred_value_must_be_usable_as_a_coordinate(tmp_path, name, value):
    """A mode name, a zero on a log axis or a true/false setting cannot enter the initial data."""
    _add_case(tmp_path, 0, {name: value})
    with pytest.raises(ValueError, match=name) as exc:
        grid_match.validate_grid_match(_study(tmp_path, name))
    assert 'case_000000' in str(exc.value)


def test_compare_step_caps_with_the_off_sentinel(tmp_path):
    """A disabled cap matches the implicit default, but a positive cap changes the run."""
    key = 'interior_energetics.aragog.phi_step_cap'
    _add_case(tmp_path, 0, {key: -1.0})
    study = _study(tmp_path)
    assert _refusal(study) is None
    _add_case(tmp_path, 1, {key: 0.05})
    with pytest.raises(ValueError, match=key) as exc:
        grid_match.validate_grid_match(study)
    assert '0.05' in str(exc.value)


def test_skip_directory_in_place_of_helpfile(tmp_path):
    """A directory cannot supply a grid sample and needs no config record."""
    _add_case(tmp_path, 0, {})
    folder = tmp_path / 'case_000001' / 'runtime_helpfile.csv'
    folder.mkdir(parents=True)
    assert _refusal(_study(tmp_path)) is None
    assert folder.is_dir()
