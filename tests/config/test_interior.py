"""Tests for ``proteus.config._interior``: the mush rheology section ``MushRheology``.

Covers the ``[interior_energetics.rheology]`` block: the default and the valid and invalid
inputs of the Nur model's critical melt volume fraction, the 'nur' profile requirements,
and the block in ``input/all_options.toml``.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

import logging

import attrs
import pytest

from proteus.config._interior import MushRheology

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def test_all_options_rheology_block_round_trips():
    """``all_options.toml`` writes out every field of the rheology block, and the block
    parses to the documented defaults."""
    import tomllib

    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    path = PROTEUS_ROOT / 'input' / 'all_options.toml'
    block = tomllib.loads(path.read_text())['interior_energetics']['rheology']
    assert set(block) == set(attrs.fields_dict(MushRheology))
    assert block['nur_critical_melt_volume_fraction'] == 'none'
    r = read_config_object(path).interior_energetics.rheology
    assert isinstance(r, MushRheology)
    assert attrs.asdict(r) == attrs.asdict(MushRheology())


def test_nur_critical_fraction_accepts_value_or_none_and_rejects_range():
    """nur_critical_melt_volume_fraction: unset ('none' or default), or inside (0, 1)."""
    assert MushRheology().nur_critical_melt_volume_fraction is None
    assert (
        MushRheology(nur_critical_melt_volume_fraction='none').nur_critical_melt_volume_fraction
        is None
    )
    assert MushRheology(
        nur_critical_melt_volume_fraction=0.45
    ).nur_critical_melt_volume_fraction == (pytest.approx(0.45))
    for bad in (0.0, 1.0, 1.4, -0.1):
        with pytest.raises(ValueError):
            MushRheology(nur_critical_melt_volume_fraction=bad)


def test_nur_profile_needs_critical_fraction_aragog_and_paleos(monkeypatch):
    """rheology_elastic_prf = 'nur' is disabled even with the PALEOS v2 tables.
    When enabled for this test, it fails without the critical fraction or without Aragog.

    A valid configuration (aragog, PALEOS mantle EOS, v_c = 0.45) loads; the TOML literal
    "none" for the optional fraction loads as None.
    """
    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'all_options.toml')
    assert cfg.interior_energetics.rheology.nur_critical_melt_volume_fraction is None
    ie = attrs.evolve(cfg.interior_energetics, rheology_elastic_prf='nur', module='aragog')
    with pytest.raises(ValueError, match='not available yet'):
        attrs.evolve(cfg, interior_energetics=ie)
    monkeypatch.setattr('proteus.config._config.NUR_PROFILE_ENABLED', True)
    with pytest.raises(ValueError, match='nur_critical_melt_volume_fraction'):
        attrs.evolve(cfg, interior_energetics=ie)
    rh = attrs.evolve(ie.rheology, nur_critical_melt_volume_fraction=0.45)
    ie_ok = attrs.evolve(ie, rheology=rh)
    assert (
        attrs.evolve(cfg, interior_energetics=ie_ok).interior_energetics.rheology_elastic_prf
        == 'nur'
    )
    with pytest.raises(ValueError, match='requires interior_energetics.module'):
        attrs.evolve(cfg, interior_energetics=attrs.evolve(ie_ok, module='dummy'))


@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('length', ['nearest', 'constant'])
@pytest.mark.parametrize(
    'bc', ['energy_balance', 'core_module', 'gradient', 'bower2018', 'quasi_steady']
)
def test_mixing_length_and_core_boundary(module, length, bc):
    """Both Aragog conditions that use the CMB face need a nonzero length."""
    from proteus.config._interior import Aragog, Interior

    args = dict(module=module, mixing_length=length, aragog=Aragog(core_bc=bc))
    if module == 'aragog' and length == 'nearest' and bc in ('gradient', 'energy_balance'):
        with pytest.raises(ValueError, match=f'mixing_length.*nearest.*{bc}'):
            Interior(**args)
    else:
        config = Interior(**args)
        assert config.mixing_length == length
        assert config.aragog.core_bc == bc


def test_mixing_length_and_core_boundary_reject_unknown_values():
    """Invalid options must fail before the solver uses a boundary condition."""
    from proteus.config._interior import Aragog, Interior

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    scalars = st.none() | st.booleans() | st.integers() | st.floats() | st.text()

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(value=scalars | st.lists(scalars))
    def check(value):
        """Check each option independently of the other field."""
        if value not in ('nearest', 'constant'):
            with pytest.raises(ValueError, match='mixing_length'):
                Interior(module='aragog', mixing_length=value)
        choices = ('energy_balance', 'core_module', 'gradient', 'bower2018', 'quasi_steady')
        if value not in choices:
            with pytest.raises(ValueError, match='core_bc'):
                Aragog(core_bc=value)

    check()


@pytest.mark.parametrize('surface', ['flux', 'grey_body'])
@pytest.mark.parametrize('module', ['aragog', 'spider', 'boundary', 'dummy'])
def test_param_utbl_loads_only_where_a_solver_reads_it(module, surface):
    """SPIDER applies the ultra-thin boundary layer in both surface modes and Aragog only
    to its grey body; elsewhere the option is refused, and off it always loads."""
    from proteus.config._interior import Interior

    args = dict(module=module, surface_bc_mode=surface)
    if module == 'spider' or (module, surface) == ('aragog', 'grey_body'):
        assert Interior(param_utbl=True, **args).param_utbl is True
    else:
        with pytest.raises(ValueError, match=f"param_utbl = true .*{module}.*'{surface}'"):
            Interior(param_utbl=True, **args)
    assert Interior(param_utbl=False, **args).param_utbl is False


@pytest.mark.parametrize('module', ['aragog', 'spider', 'boundary', 'dummy'])
@pytest.mark.parametrize('radiogenic', [True, False])
def test_dummy_interior_warns_once_that_it_has_no_radiogenic_heat(module, radiogenic, caplog):
    """Only the dummy interior ignores ``heat_radiogenic``; the warning names the option
    that sets its internal heating."""
    from proteus.config._interior import Interior

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._interior'):
        Interior(module=module, heat_radiogenic=radiogenic)
    found = [r.getMessage() for r in caplog.records if 'heat_radiogenic' in r.getMessage()]
    assert len(found) == (module == 'dummy' and radiogenic)
    assert all('interior_energetics.dummy.heat_internal' in m for m in found)
