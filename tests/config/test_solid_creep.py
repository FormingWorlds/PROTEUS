"""Heat law of a frozen iron core: ``solid_creep`` and ``solid_viscosity`` in the config."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.config._interior import AragogCoreModule  # noqa: E402
from proteus.interior_energetics.aragog_core import config_core_params  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

MINIMAL = Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml'


def test_the_default_core_has_no_solid_layer():
    """The default law is ``'none'`` without a viscosity, and neither key reaches Aragog, so
    a run without a law passes the parameters of a core without this option."""
    core = AragogCoreModule()
    assert (core.solid_creep, core.solid_viscosity) == ('none', None)
    params = config_core_params(core)
    assert not {'solid_creep', 'solid_viscosity'} & set(params)
    assert params['k_core'] == pytest.approx(130.0)


def test_both_laws_reach_aragog():
    """Aragog gets the law, and the viscosity [Pa s] as a float with the law ``'constant'``."""
    creep = config_core_params(AragogCoreModule(solid_creep='nishihara2023'))
    assert creep['solid_creep'] == 'nishihara2023' and creep['solid_viscosity'] is None
    even = config_core_params(
        AragogCoreModule(solid_creep='constant', solid_viscosity=10**16, k_core=100.0)
    )
    assert even['solid_creep'] == 'constant' and isinstance(even['solid_viscosity'], float)
    assert even['solid_viscosity'] == pytest.approx(1e16) and even['k_core'] == pytest.approx(
        100
    )


@settings(max_examples=200, deadline=None)
@given(
    law=st.one_of(
        st.sampled_from(['none', 'constant', 'nishihara2023', 'Constant', '', 'creep']),
        st.booleans(),
        st.floats(),
    ),
    viscosity=st.one_of(
        st.none(), st.just('none'), st.booleans(), st.floats(), st.integers(), st.text()
    ),
)
def test_a_law_takes_only_its_own_viscosity(law, viscosity):
    """``'constant'`` needs a positive, finite number that is no boolean; the other laws take
    no viscosity, since it would have no effect; any other name is refused."""
    unset = viscosity is None or viscosity == 'none'
    number = isinstance(viscosity, (int, float)) and not isinstance(viscosity, bool)
    try:
        number = number and 0.0 < float(viscosity) < math.inf
    except OverflowError:
        number = False
    good = (law in ('none', 'nishihara2023') and unset) or (law == 'constant' and number)
    if good:
        core = AragogCoreModule(solid_creep=law, solid_viscosity=viscosity)
        assert core.solid_creep == law
        assert core.solid_viscosity == (None if unset else float(viscosity))
    else:
        with pytest.raises(ValueError, match='solid_creep|solid_viscosity'):
            AragogCoreModule(solid_creep=law, solid_viscosity=viscosity)


@settings(max_examples=100, deadline=None)
@given(
    k_core=st.one_of(
        st.booleans(), st.floats(), st.integers(), st.text(), st.just(10**400), st.none()
    )
)
def test_the_conductivity_is_a_positive_finite_number(k_core):
    """``k_core`` [W m-1 K-1] sets the heat flux of the solid iron, so ``true``, which counts as
    1, infinity and NaN are refused like zero, a negative number and text."""
    good = isinstance(k_core, (int, float)) and not isinstance(k_core, bool)
    try:
        good = good and 0.0 < float(k_core) < math.inf
    except OverflowError:
        good = False
    if good:
        assert AragogCoreModule(k_core=k_core).k_core == k_core
    else:
        with pytest.raises((TypeError, ValueError), match='k_core'):
            AragogCoreModule(k_core=k_core)


def test_a_stratified_core_refuses_the_law():
    """The layer sits on 1 core temperature, so the resolved shell and the layer exclude each
    other; each of them alone is accepted."""
    with pytest.raises(ValueError, match='stratification'):
        AragogCoreModule(solid_creep='nishihara2023', stratification=True)
    assert AragogCoreModule(stratification=True).solid_creep == 'none'
    assert AragogCoreModule(solid_creep='nishihara2023').stratification is False


def _config(folder, core_bc, module='aragog', law='nishihara2023'):
    text = MINIMAL.read_text() + "\n[interior_struct]\n    module = 'zalmoxis'\n"
    text += f"\n[interior_energetics]\n    module = '{module}'\n"
    text += f"\n[interior_energetics.aragog]\n    core_bc = '{core_bc}'\n"
    text += f"\n[interior_energetics.aragog.core_module]\n    solid_creep = '{law}'\n"
    path = folder / 'config.toml'
    path.write_text(text)
    return read_config_object(path)


@pytest.mark.parametrize(
    ('module', 'core_bc'), [('aragog', 'energy_balance'), ('spider', 'core_module')]
)
def test_a_law_without_the_core_module_is_refused(tmp_path, module, core_bc):
    """Another core boundary or interior module would ignore the law, so it is refused; the
    core module takes it, and the others load without it."""
    with pytest.raises(ValueError, match='solid_creep'):
        _config(tmp_path, core_bc, module)
    assert _config(tmp_path, core_bc, module, 'none') is not None
    core = _config(tmp_path, 'core_module').interior_energetics.aragog.core_module
    assert core.solid_creep == 'nishihara2023'


def test_the_written_config_reads_back(tmp_path):
    """The record of a run keeps the law, and an unset viscosity reads back as unset."""
    config = _config(tmp_path, 'core_module')
    config.write(tmp_path / 'record.toml')
    core = read_config_object(tmp_path / 'record.toml').interior_energetics.aragog.core_module
    assert core.solid_creep == 'nishihara2023'
    assert core.solid_viscosity is None
