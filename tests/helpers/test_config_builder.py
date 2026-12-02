"""Unit tests for the real-config test builder in `tests/helpers/_config_builder.py`.

Contract clauses exercised:

- The builder returns a full `Config` read from `input/<base>.toml`, with each
  override set and every other field as the file and the defaults give it.
- A value that the loader derives from other fields follows the overrides, as it
  would for a file that holds them.
- Each call returns an independent `Config`.
- The validators refuse a value or a combination that a config file could not hold.
- An override of a key that does not exist fails and names the key.
"""

from __future__ import annotations

import pytest
from _config_builder import INPUT_DIR, make_config

from proteus.config import Config, UnknownConfigKeyError, read_config_object

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ARAGOG_UNDER_DUMMY = {
    'interior_energetics.module': 'aragog',
    'interior_struct.melting_dir': 'Monteux-600',
}


def test_override_is_set_and_other_fields_match_the_file():
    """An override changes its field only; the rest equals a plain read of the file."""
    config = make_config({'params.dt.maximum': 1.5e5, 'params.stop.time.maximum': 2e8})
    reference = read_config_object(INPUT_DIR / 'dummy.toml')

    assert type(config) is Config
    assert config.params.dt.maximum == pytest.approx(1.5e5, rel=0)
    assert config.params.stop.time.maximum == pytest.approx(2e8, rel=0)
    # dummy.toml sets 3e7 and 1e9, so neither override is a no-op
    assert reference.params.dt.maximum == pytest.approx(3e7, rel=0)
    assert reference.params.stop.time.maximum == pytest.approx(1e9, rel=0)
    assert config.params.dt.minimum == reference.params.dt.minimum
    assert config.star == reference.star
    assert config.interior_energetics == reference.interior_energetics


def test_derived_value_follows_the_overrides():
    """The unset interior rtol resolves per module: 1e-8 for Aragog, 1e-10 otherwise.

    A builder that set the module on a loaded config would keep the 1e-10 of the
    dummy interior in dummy.toml.
    """
    assert make_config().interior_energetics.rtol == pytest.approx(1e-10, rel=0)
    config = make_config(ARAGOG_UNDER_DUMMY)
    assert config.interior_energetics.module == 'aragog'
    assert config.interior_energetics.rtol == pytest.approx(1e-8, rel=0)


def test_base_selects_another_input_file():
    """`base` reads another file under `input/`, here one with CALLIOPE outgassing."""
    assert make_config(base='minimal').outgas.module == 'calliope'
    assert make_config().outgas.module == 'dummy'


def test_each_call_returns_an_independent_config():
    """A test that changes its config leaves the config of the next test untouched."""
    first = make_config({'params.dt.maximum': 2.0e3})
    first.params.dt.minimum = 1.0

    second = make_config()
    assert second is not first
    assert second.params.dt.maximum == pytest.approx(3e7, rel=0)
    assert second.params.dt.minimum == pytest.approx(1e2, rel=0)


@pytest.mark.parametrize(
    ('overrides', 'match'),
    [
        ({'params.dt.minimum': 0.0}, 'minimum'),
        ({'params.stop.time.maximum': 500.0}, 'bigger than'),
        ({'interior_energetics.module': 'magma'}, 'module'),
        ({'interior_energetics.module': 'aragog'}, 'melting_dir'),
    ],
    ids=['bound', 'cross-field', 'unknown-choice', 'aragog-without-melting-curves'],
)
def test_refused_values_raise(overrides, match):
    """A value the config file could not hold fails in the builder, not later in the test.

    A stop time of 500 yr is below the default minimum of 1e3 yr; Aragog under the
    dummy structure needs melting curves.
    """
    with pytest.raises(ValueError, match=match):
        make_config(overrides)
    # the cached file is not changed by the failed call
    assert make_config().params.stop.time.maximum == pytest.approx(1e9, rel=0)


@pytest.mark.parametrize(
    ('key', 'named'),
    [
        ('interior_energetics.paleos_melt_scale', 'paleos_melt_scale'),
        ('params.dt.maximum.value', 'params.dt.maximum.value'),
        ('escpe.module', 'escpe'),
    ],
    ids=['unknown-leaf', 'below-a-value', 'unknown-section'],
)
def test_unknown_key_raises_and_names_it(key, named):
    """A typo in a key fails instead of setting a value that no code reads."""
    with pytest.raises(UnknownConfigKeyError) as excinfo:
        make_config({key: 1.0})
    assert named in str(excinfo.value)
