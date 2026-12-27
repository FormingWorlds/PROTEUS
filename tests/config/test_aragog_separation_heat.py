"""The aragog separation_heat option over its input domain, against the installed aragog.

Source: ``proteus.config._interior.Aragog.separation_heat``. Contract: the choices and the
default equal those of aragog, any other value is refused with the field named, and the TOML
reader passes each choice through.
"""

from __future__ import annotations

import attrs
import pytest
import tomlkit
from helpers import PROTEUS_ROOT

from proteus.config import read_config_object
from proteus.config._interior import Aragog

pytest.importorskip('hypothesis')
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

MODES = ('phase', 'interval')


@given(value=st.one_of(st.text(), st.booleans(), st.integers(), st.floats(), st.none()))
@example(value=True)
@example(value=0)
@example(value=float('nan'))
@example(value=float('inf'))
@example(value='Phase')
@example(value='phase')
@example(value='interval')
def test_only_the_2_heats_are_accepted(value):
    """The 2 words are kept, at construction and by assignment; a TOML true, a number, NaN,
    infinity, nothing or another word is refused and leaves the value in place."""
    aragog = Aragog(separation_heat='interval')
    if value in MODES:
        assert Aragog(separation_heat=value).separation_heat == value
        aragog.separation_heat = value
        assert aragog.separation_heat == value
        return
    for refused in (
        lambda: Aragog(separation_heat=value),
        lambda: setattr(aragog, 'separation_heat', value),
    ):
        with pytest.raises(ValueError) as err:
            refused()
        assert err.value.args[0].startswith(
            "'separation_heat' must be in ('phase', 'interval')"
        )
    assert aragog.separation_heat == 'interval'


@pytest.mark.parametrize('mode', [*MODES, 'solid'])
def test_the_config_reader_takes_each_heat(tmp_path, mode):
    """A TOML file carries each choice through the reader; another value stops the load."""
    raw = tomlkit.parse((PROTEUS_ROOT / 'input' / 'minimal.toml').read_text())
    raw['interior_energetics'] = {'aragog': {'separation_heat': mode}}
    path = tmp_path / 'heat.toml'
    path.write_text(tomlkit.dumps(raw))
    if mode in MODES:
        assert read_config_object(path).interior_energetics.aragog.separation_heat == mode
    else:
        with pytest.raises(ValueError, match='separation_heat'):
            read_config_object(path)


def test_the_choices_and_default_equal_those_of_aragog():
    """The config offers the heats of aragog, with its default."""
    separation = pytest.importorskip('aragog.separation')
    field = attrs.fields(Aragog).separation_heat
    assert field.validator.options == separation.SEPARATION_HEAT_MODES
    assert field.default == separation.SEPARATION_HEAT_DEFAULT == 'phase'
