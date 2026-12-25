"""Tests for ``proteus.config._interior``: the mush rheology section ``MushRheology``.

Covers the ``[interior_energetics.rheology]`` block: the default and the valid and invalid
inputs of the Nur model's critical melt volume fraction, the 'nur' profile requirements,
and the block in ``input/all_options.toml``. Covers ``trans_mixing``: its default follows the
interior module, and a value in the file wins.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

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


def _interior(**fields):
    """The interior section of minimal.toml with the given fields; None leaves a field out."""
    from helpers import PROTEUS_ROOT

    from proteus.config import read_config, structure_config

    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    section = raw.setdefault('interior_energetics', {})
    section.pop('trans_mixing', None)
    section |= {k: v for k, v in fields.items() if v is not None}
    if fields['module'] == 'boundary':  # the only surface that this interior accepts
        raw.setdefault('atmos_clim', {})['surf_state'] = 'fixed'
    return structure_config(raw, 'case.toml').interior_energetics


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider', 'dummy', 'boundary'])
@pytest.mark.parametrize('given', [None, 'none', True, False])
def test_the_mixing_flux_follows_the_module_unless_the_file_sets_it(module, given):
    """An unset trans_mixing is on for SPIDER only: in Aragog the flux of convection carries
    all heat of the mixed mush. A true or false in the file wins for every module."""
    ie = _interior(module=module, trans_mixing=given)
    unset = given in (None, 'none')
    assert ie.trans_mixing is (None if unset else given)
    assert ie.effective_trans_mixing is ((module == 'spider') if unset else given)


def test_the_mixing_default_follows_a_module_that_changes_after_the_load():
    """The default is resolved when it is read, so it follows the module of the config."""
    ie = _interior(module='aragog')
    assert ie.effective_trans_mixing is False
    ie.module = 'spider'
    assert ie.effective_trans_mixing is True


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_the_mixing_flux_counts_as_a_transport_term_only_where_it_is_on(module):
    """With the other 3 terms off, a config with the mixing flux off has no transport term
    and is refused: an unset setting refuses Aragog and passes SPIDER."""
    others_off = dict.fromkeys(
        ('trans_conduction', 'trans_convection', 'trans_grav_sep'), False
    )
    assert _interior(module=module, trans_mixing=True, **others_off).effective_trans_mixing
    refused = [False] if module == 'spider' else [False, None]
    for given in refused:
        with pytest.raises(ValueError, match='at least one energy transport term'):
            _interior(module=module, trans_mixing=given, **others_off)
    if module == 'spider':
        assert _interior(module=module, **others_off).effective_trans_mixing


def test_the_mixing_setting_refuses_every_value_that_is_not_a_bool_or_none():
    """Zero, one, a negative number, nan, inf, another text, a list or a table is refused
    with the name of the setting, so none of them reads as on or off."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    other = st.one_of(
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=8).filter(lambda text: text != 'none'),
        st.lists(st.booleans(), max_size=2),
        st.dictionaries(st.text(max_size=4), st.booleans(), max_size=2),
    )

    @hypothesis.settings(max_examples=60, deadline=None, derandomize=True)
    @hypothesis.given(module=st.sampled_from(['aragog', 'spider']), value=other)
    @hypothesis.example(module='aragog', value='false')
    @hypothesis.example(module='spider', value='None')
    def check(module, value):
        with pytest.raises(ValueError, match='trans_mixing: must be true or false'):
            _interior(module=module, trans_mixing=value)

    check()
    # The one text it takes means unset.
    assert _interior(module='aragog', trans_mixing='none').trans_mixing is None
