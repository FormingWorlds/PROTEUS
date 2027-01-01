"""Tests for outgas config validators.

This file targets _outgas.py (Outgas, Calliope, Atmodeller parameters).
See testing standards in docs/How-to/testing.md and
docs/Explanations/test_framework.md for required structure, speed, and
physics validity.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[2]

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_calliope_defaults():
    """Test Calliope module initializes with valid defaults."""
    from proteus.config._outgas import Calliope

    c = Calliope()
    assert c.include_H2O is True
    assert c.include_CO2 is True
    assert c.include_N2 is True
    assert c.solubility is True
    # The cold-start pressure ceiling defaults to CALLIOPE's own 1e5 bar, so
    # the default PROTEUS config leaves the solver guess range unchanged.
    assert c.p_guess_max == pytest.approx(1.0e5)


@pytest.mark.unit
def test_calliope_p_guess_max_validator_and_override():
    """p_guess_max accepts a raised ceiling within CALLIOPE's solver box and
    rejects values outside (0, 1e7]: a non-positive ceiling would invert the
    log-uniform draw range, and a ceiling above the 1e7 bar box is unreachable
    (the solver rejects roots beyond the box), so it must fail loudly."""
    from proteus.config._outgas import Calliope

    # A raised ceiling within the box is accepted and stored verbatim.
    c = Calliope(p_guess_max=5.0e6)
    assert c.p_guess_max == pytest.approx(5.0e6)
    # Discrimination: the override is honoured, not silently reset to the default.
    assert c.p_guess_max != pytest.approx(1.0e5)

    # Out-of-range ceilings are rejected: non-positive, above the 1e7 box, and
    # the non-finite inf that a bare gt(0) would have let through.
    for bad in (0.0, -1.0e5, 1.0e8, float('inf')):
        with pytest.raises(ValueError):
            Calliope(p_guess_max=bad)


@pytest.mark.unit
def test_calliope_is_included_h2o():
    """Test Calliope is_included method returns volatile inclusion status."""
    from proteus.config._outgas import Calliope

    c = Calliope()
    assert c.is_included('H2O') is True
    assert c.is_included('CO2') is True
    assert c.is_included('N2') is True


@pytest.mark.unit
def test_outgas_shared_solver_defaults():
    """Defaults of the shared solver parameters (T_floor, tolerances) and of the gas mass."""
    from proteus.config._outgas import Outgas

    o = Outgas(module='calliope', fO2_shift_IW=4.0)
    assert o.T_floor == pytest.approx(700.0, rel=1e-12)
    assert o.solver_rtol == pytest.approx(1e-4, rel=1e-12)
    assert o.solver_atol == pytest.approx(1e-6, rel=1e-12)
    assert o.spherical_mass is True


@pytest.mark.unit
def test_outgas_custom_solver_params():
    """Test Outgas accepts custom shared solver parameters."""
    from proteus.config._outgas import Outgas

    o = Outgas(
        module='calliope', fO2_shift_IW=4.0, T_floor=500.0, solver_rtol=1e-5, solver_atol=1e-7
    )
    assert o.T_floor == pytest.approx(500.0, rel=1e-12)
    assert o.solver_rtol == pytest.approx(1e-5, rel=1e-12)
    assert o.solver_atol == pytest.approx(1e-7, rel=1e-12)


@pytest.mark.unit
@pytest.mark.timeout(120)  # module 'atmodeller' imports atmodeller (about 20 s) to check keys
def test_outgas_prevent_desaturation_defaults_off_and_toggles():
    """Condensates may re-vapourise by default; the flag turns that off."""
    from proteus.config._outgas import Outgas

    assert Outgas(module='atmodeller', fO2_shift_IW=-4.0).prevent_desaturation is False
    on = Outgas(module='atmodeller', fO2_shift_IW=-4.0, prevent_desaturation=True)
    assert on.prevent_desaturation is True


@pytest.mark.unit
def test_lavatmos_defaults():
    """Lavatmos initializes with the documented rock-vapour defaults."""
    from proteus.config._outgas import Lavatmos

    lav = Lavatmos()
    assert lav.T_min == pytest.approx(1500.0, rel=1e-12)
    assert lav.melt_comp_name == 'BSE_palm'
    assert lav.P_melt == pytest.approx(0.01, rel=1e-12)
    assert lav.xatol == pytest.approx(1e-5, rel=1e-12)


@pytest.mark.unit
def test_lavatmos_custom_melt_pressure_and_tolerance():
    """
    P_melt and xatol are honoured verbatim and must stay strictly positive.
    """
    from proteus.config._outgas import Lavatmos

    # Custom melt pressure and solver tol.
    lav = Lavatmos(P_melt=0.05, xatol=2e-6)
    assert lav.P_melt == pytest.approx(0.05, rel=1e-12)
    assert lav.xatol == pytest.approx(2e-6, rel=1e-12)

    # Discrimination: overrides are stored, not reset to the defaults.
    assert lav.P_melt != pytest.approx(0.01, rel=1e-12)
    assert lav.xatol != pytest.approx(1e-5, rel=1e-12)

    # Check melt pressure and tol. are positive.
    for bad in (0.0, -0.01):
        with pytest.raises(ValueError):
            Lavatmos(P_melt=bad)
        with pytest.raises(ValueError):
            Lavatmos(xatol=bad)


def test_h2_binodal_enabled_is_rejected():
    """`h2_binodal = true` is rejected at config load.

    The H2-silicate binodal partitioning is not production ready, so
    enabling it must fail loudly instead of running an unsettled
    parameterisation. The default (off) constructs, pinning that the
    rejection is the flag value and not the field itself.
    """
    from proteus.config._outgas import Outgas

    with pytest.raises(ValueError, match='h2_binodal'):
        Outgas(h2_binodal=True)
    o = Outgas()
    assert o.h2_binodal is False


_H2_LAWS = ('none', 'basalt_chaudhari25', 'basalt_gilmore26')


@pytest.mark.parametrize('switch', ['solubility', 'include_H2'])
@pytest.mark.parametrize('law', _H2_LAWS)
@pytest.mark.parametrize('module', ['calliope', 'atmodeller', 'dummy'])
def test_h2_law_must_be_able_to_act_where_calliope_reads_it(module, law, switch):
    """A law is refused without solubility or without H2 gas, but only in a CALLIOPE run:
    another module ignores the whole block."""
    from proteus.config._outgas import Calliope, Outgas

    assert Calliope().solubility_H2 == 'none'
    block = Calliope(solubility_H2=law, **{switch: False})
    if module == 'calliope' and law != 'none':
        with pytest.raises(ValueError, match=rf'{law}.*calliope\.{switch} = true'):
            Outgas(module=module, calliope=block)
    else:
        assert Outgas(module=module, calliope=block).calliope.solubility_H2 == law
    assert Outgas(module=module, calliope=Calliope(solubility_H2=law)).module == module


def test_h2_law_refuses_every_other_name_and_type():
    """Only the 3 names load: no other text, bool, number, NaN, infinity, list or None."""
    hypothesis = pytest.importorskip('hypothesis')
    given, settings, st = hypothesis.given, hypothesis.settings, hypothesis.strategies
    from proteus.config._outgas import Calliope

    near = st.sampled_from(
        ['', 'None', 'NONE', ' none', 'basalt', 'basalt_gilmore26 ', 'Basalt_gilmore26', 'true']
    )
    other = st.one_of(
        near,
        st.text(),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.none(),
        st.lists(st.text()),
    )

    @given(value=other.filter(lambda v: v not in _H2_LAWS))
    @settings(max_examples=200, deadline=None)
    def check(value):
        with pytest.raises(ValueError, match='solubility_H2'):
            Calliope(solubility_H2=value)

    check()
    assert [Calliope(solubility_H2=law).solubility_H2 for law in _H2_LAWS] == list(_H2_LAWS)


@pytest.mark.parametrize('text', ['true', '1', '0.5', 'nan', '"basalt"', '["none"]'])
def test_h2_law_of_a_config_file_must_be_a_known_name(tmp_path, text):
    """A TOML file with another type or name does not load; the same file with a law does."""
    from proteus.config import read_config_object

    path = tmp_path / 'case.toml'
    body = (_ROOT / 'input' / 'dummy.toml').read_text()
    assert '[outgas.calliope]' not in body
    path.write_text(body + f'\n[outgas.calliope]\nsolubility_H2 = {text}\n')
    with pytest.raises(ValueError, match='solubility_H2'):
        read_config_object(path)
    path.write_text(body + '\n[outgas.calliope]\nsolubility_H2 = "basalt_gilmore26"\n')
    assert read_config_object(path).outgas.calliope.solubility_H2 == 'basalt_gilmore26'


@pytest.mark.parametrize(
    'law, module, struct, dry, warns',
    [
        ('basalt_gilmore26', 'calliope', 'zalmoxis', False, True),
        ('basalt_chaudhari25', 'calliope', 'zalmoxis', False, True),
        ('none', 'calliope', 'zalmoxis', False, False),
        ('basalt_gilmore26', 'calliope', 'zalmoxis', True, False),
        ('basalt_gilmore26', 'calliope', 'dummy', False, False),
        ('basalt_gilmore26', 'atmodeller', 'zalmoxis', False, False),
    ],
)
def test_h2_law_warns_that_the_wet_structure_has_no_h2_volume(
    caplog, law, module, struct, dry, warns
):
    """1 warning where a wet Zalmoxis mantle gets H2 of a CALLIOPE law, none elsewhere."""
    from types import SimpleNamespace

    from proteus.config._config import h2_law_warnings
    from proteus.config._outgas import Calliope

    inst = SimpleNamespace(
        outgas=SimpleNamespace(module=module, calliope=Calliope(solubility_H2=law)),
        interior_struct=SimpleNamespace(
            module=struct, zalmoxis=SimpleNamespace(dry_mantle=dry)
        ),
    )
    with caplog.at_level('WARNING'):
        assert h2_law_warnings(inst, None, None) is None
    told = [m for m in caplog.messages if 'density of the silicate' in m]
    assert [law in m for m in told] == [True] * warns


@pytest.mark.parametrize('module', ['calliope', 'atmodeller', 'dummy'])
@pytest.mark.parametrize('law', _H2_LAWS)
def test_h2_law_of_another_outgassing_module_warns_that_it_has_no_effect(
    tmp_path, caplog, module, law
):
    """The config load names the law and the module once where the module does not read it."""
    import tomlkit

    from proteus.config import read_config_object

    body = tomlkit.parse((_ROOT / 'input' / 'dummy.toml').read_text())
    body['outgas']['module'] = module
    body['outgas']['calliope'] = {'solubility_H2': law}
    path = tmp_path / 'case.toml'
    path.write_text(tomlkit.dumps(body))
    with caplog.at_level('WARNING'):
        assert read_config_object(path).outgas.module == module
    told = [m for m in caplog.messages if 'solubility_H2' in m and 'no effect' in m]
    assert len(told) == int(module != 'calliope' and law != 'none')
    assert all(law in m and f'outgas.module = "{module}"' in m for m in told)
    # atmodeller has a setting of its own to name, the dummy has none
    assert all(
        ('outgas.atmodeller.solubility_H2' in m) == (module == 'atmodeller') for m in told
    )


@pytest.mark.parametrize('dry, warns', [(False, 1), (True, 0)])
def test_h2_law_of_a_config_file_with_a_wet_structure_warns(tmp_path, caplog, dry, warns):
    """The config load itself gives the warning, once, and keeps the law and the wet mantle."""
    import tomlkit

    from proteus.config import read_config_object

    body = tomlkit.parse((_ROOT / 'input' / 'tutorials' / 'tutorial_h2_melt.toml').read_text())
    body['interior_struct']['zalmoxis']['dry_mantle'] = dry
    body['outgas']['calliope']['solubility_H2'] = 'basalt_chaudhari25'
    path = tmp_path / 'case.toml'
    path.write_text(tomlkit.dumps(body))
    with caplog.at_level('WARNING'):
        config = read_config_object(path)
    assert sum('density of the silicate' in told for told in caplog.messages) == warns
    assert config.interior_struct.zalmoxis.dry_mantle is dry
    assert config.outgas.calliope.solubility_H2 == 'basalt_chaudhari25'


# Lid seal: each numeric field refuses a TOML bool, a string, NaN and the values
# outside its range, and keeps the values inside it.
_SEAL_BAD = [True, False, '1.0', float('nan')]


def _seal(**kw):
    from proteus.config._outgas import LidSeal

    return LidSeal(**kw)


def test_lid_seal_defaults_hold_and_derive_the_open_band():
    """Defaults: off, 10 km to close, top cell below 0.3 melt, tau inf, no crust
    production; the open band is 0.5 delta_close and phi_close + 0.05."""
    s = _seal()
    assert (s.enabled, s.delta_close, s.phi_close, s.tau_leak) == (
        False,
        1e4,
        0.3,
        float('inf'),
    )
    assert (s.crust_rate, s.chi_d, s.phi_solid) == (0.0, 0.02, 1e-3)
    assert s.delta_open_value == pytest.approx(5.0e3, rel=1e-15)
    assert s.phi_open_value == pytest.approx(0.35, rel=1e-15)
    s = _seal(delta_close=0.3, delta_open=0.2, phi_open=0.31)
    assert (s.delta_open_value, s.phi_open_value) == (0.2, 0.31)


@pytest.mark.parametrize(
    ('field', 'bad'),
    [
        *(('delta_close', b) for b in (*_SEAL_BAD, 0.0, -1.0, float('inf'))),
        *(('phi_close', b) for b in (*_SEAL_BAD, 0.0, 1.0, -0.1)),
        *(('tau_leak', b) for b in (*_SEAL_BAD, 0.0, -1.0, 1.0e-310, 5.0e-324)),
        *(
            pytest.param(f, 10**400, id=f'{f}-int-beyond-float')
            for f in ('delta_close', 'tau_leak', 'crust_rate')
        ),
        *(('chi_d', b) for b in (*_SEAL_BAD, -1e-9, 1.0 + 1e-9)),
        *(('crust_rate', b) for b in (*_SEAL_BAD, -1.0, float('inf'))),
        *(('phi_solid', b) for b in (*_SEAL_BAD, 0.0, 0.3, 0.5)),
        *(('delta_open', b) for b in (*_SEAL_BAD, 0.0, 1e4 + 1.0, float('inf'))),
        *(('phi_open', b) for b in (*_SEAL_BAD, 0.29, 1.0)),
    ],
)
def test_lid_seal_refuses_values_outside_each_domain(field, bad):
    """Each field refuses a bool, a string, NaN and its out-of-range values; the
    bounds phi_solid < phi_close, delta_open <= delta_close and phi_open >=
    phi_close read the other fields (defaults 1e4 m and 0.3)."""
    with pytest.raises(ValueError, match=rf'^{field} must'):
        _seal(**{field: bad})
    valid = {
        'delta_close': 2.0,
        'phi_close': 0.4,
        'tau_leak': 1.0,
        'chi_d': 0.5,
        'crust_rate': 1.0,
        'phi_solid': 0.1,
        'delta_open': 1.0,
        'phi_open': 0.5,
    }
    assert getattr(_seal(**{field: valid[field]}), field) == pytest.approx(valid[field])


def test_lid_seal_refuses_a_derived_phi_open_at_or_above_one():
    """phi_open = none with phi_close >= 0.95 would derive a value >= 1."""
    with pytest.raises(ValueError, match='phi_open = None'):
        _seal(phi_close=0.95)
    assert _seal(phi_close=0.949).phi_open_value == pytest.approx(0.999, rel=1e-12)
    phi_open = 0.99
    assert _seal(phi_close=0.95, phi_open=phi_open).phi_open_value == phi_open


def test_lid_seal_refuses_an_h2_law_and_a_wet_zalmoxis_mantle():
    """The leak has no H2 equilibrium; the wet mantle counts only with the Zalmoxis structure."""
    from types import SimpleNamespace

    from proteus.config._config import lid_seal_requirements

    inst = SimpleNamespace(
        outgas=SimpleNamespace(
            lid_seal=_seal(enabled=True),
            vapourise=False,
            module='calliope',
            calliope=SimpleNamespace(solubility_H2='none', melt_oxygen='none'),
        ),
        interior_energetics=SimpleNamespace(module='aragog'),
        params=SimpleNamespace(
            stop=SimpleNamespace(solid=SimpleNamespace(freeze_volatiles=False))
        ),
        escape=SimpleNamespace(module='zephyrus', effective_reservoir='outgas'),
        interior_struct=SimpleNamespace(
            module='zalmoxis', zalmoxis=SimpleNamespace(dry_mantle=True)
        ),
    )
    assert lid_seal_requirements(inst, None, None) is None
    inst.outgas.calliope.solubility_H2 = 'basalt_gilmore26'
    with pytest.raises(ValueError, match='solubility_H2 = "basalt_gilmore26": the leak'):
        lid_seal_requirements(inst, None, None)
    inst.outgas.calliope.solubility_H2 = 'none'
    bare = SimpleNamespace(
        outgas=SimpleNamespace(), interior_energetics=SimpleNamespace(module='spider')
    )
    assert lid_seal_requirements(bare, None, None) is None  # no seal table: nothing to check
    inst.interior_struct.zalmoxis.dry_mantle = False
    with pytest.raises(ValueError, match='dry_mantle'):
        lid_seal_requirements(inst, None, None)
    inst.interior_struct.module = 'dummy'
    assert lid_seal_requirements(inst, None, None) is None


def test_lid_seal_accepts_the_limits_and_both_regimes():
    """Range limits that are inside: tau inf, chi_d 0 and 1, an int thickness,
    delta_open == delta_close, phi_open == phi_close; both the 0.3 m and the
    10 km closure regimes load."""
    assert _seal(tau_leak=float('inf'), chi_d=0.0).chi_d == 0.0
    assert _seal(chi_d=1.0, crust_rate=0).crust_rate == 0
    assert _seal(delta_close=2, delta_open=2).delta_open_value == 2
    phi_open = 0.3
    assert _seal(phi_open=phi_open).phi_open_value == phi_open
    assert _seal(delta_close=0.3).delta_open_value == pytest.approx(0.15, rel=1e-15)


def test_lid_seal_hypothesis_over_the_thickness_and_fraction_domains():
    """Property: any finite thickness > 0 and fraction in (0, 1) loads, and the
    derived band stays inside (0, delta_close] and [phi_close, 1)."""
    hypothesis = pytest.importorskip('hypothesis')
    given, settings, st = hypothesis.given, hypothesis.settings, hypothesis.strategies

    @settings(max_examples=200, deadline=None, derandomize=True)
    @given(
        st.floats(min_value=1e-9, max_value=1e9, allow_nan=False, allow_infinity=False),
        st.floats(min_value=2e-3, max_value=0.9499, allow_nan=False),
    )
    def check(delta, phi):
        s = _seal(delta_close=delta, phi_close=phi)
        assert 0.0 < s.delta_open_value <= s.delta_close
        assert s.phi_close <= s.phi_open_value < 1.0

    check()
    with pytest.raises(ValueError):
        _seal(delta_close=-1e-9)


def test_lid_seal_cross_field_rules(tmp_path):
    """With the seal on, a non-Aragog interior, freeze_volatiles, vapourise and
    layer trapping and fractionating escape are refused at load; front trapping
    is allowed. The seal runs with energy-limited ZEPHYRUS escape, whose split is
    unfractionated."""
    import tomllib

    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    with open(PROTEUS_ROOT / 'input' / 'all_options.toml', 'rb') as f:
        base = tomllib.load(f)
    assert base['interior_energetics']['module'] == 'aragog'

    def load(edit):
        import copy

        import tomlkit

        cfg = copy.deepcopy(base)
        cfg['outgas']['lid_seal']['enabled'] = True
        cfg['outgas']['calliope']['melt_oxygen'] = 'none'
        cfg['escape']['zephyrus']['scheme'] = 'el'
        edit(cfg)
        path = tmp_path / 'c.toml'
        path.write_text(tomlkit.dumps(cfg))
        return read_config_object(path)

    assert load(lambda c: c['outgas'].update(trap_mode='front')).outgas.lid_seal.enabled
    # Discrimination: the front case above loads, so the refusal is of the layer scheme alone.
    with pytest.raises(ValueError, match='lid_seal.*trap_mode = "layers"'):
        load(lambda c: c['outgas'].update(trap_mode='layers'))
    with pytest.raises(ValueError, match='freeze_volatiles'):
        load(lambda c: c['params']['stop']['solid'].update(freeze_volatiles=True))
    with pytest.raises(ValueError, match='melt_oxygen = "none", not "sulfide"'):
        load(lambda c: c['outgas']['calliope'].update(melt_oxygen='sulfide'))
    with pytest.raises(ValueError, match='vapourise'):
        load(lambda c: c['outgas'].update(vapourise=True))
    with pytest.raises(ValueError, match='lid_seal.enabled = true requires'):
        load(lambda c: c['interior_energetics'].update(module='spider'))
    with pytest.raises(ValueError, match='lid_seal.*escape.reservoir.*scheme = "el"'):
        load(lambda c: c['escape']['zephyrus'].update(scheme='dispatcher'))
    with pytest.raises(ValueError, match='"pxuv" requires escape.module = "zephyrus"'):
        load(lambda c: c['escape'].update(reservoir='pxuv'))
    with pytest.raises(ValueError, match='"pxuv" requires escape.module = "zephyrus"'):
        load(lambda c: c['escape'].update(module='none', reservoir='pxuv'))
    assert load(lambda c: c['escape'].update(reservoir='bulk')).escape.reservoir == 'bulk'
    with pytest.raises(ValueError, match='lid_seal.*outgas.module'):
        load(lambda c: c['outgas'].update(module='atmodeller'))
    with pytest.raises(ValueError, match='lid_seal.*dry_mantle'):
        load(lambda c: c['interior_struct'].setdefault('zalmoxis', {}).update(dry_mantle=False))
    assert not load(lambda c: None).params.stop.solid.freeze_volatiles


_ATM_GASES = ('H2O', 'CO2', 'H2', 'CH4', 'CO', 'N2', 'NH3', 'S2', 'SO2', 'H2S', 'O2')


@pytest.mark.unit
@pytest.mark.parametrize('field', ['solubility_H2O', 'eos_N2', 'eos_SO2', 'eos_Xe'])
@pytest.mark.parametrize(
    'key', ['H2O_nonsense', 'CO2_cork_holland91', 'h2o_peridotite_sossi23']
)
@pytest.mark.timeout(120)
def test_atmodeller_refuses_a_key_its_species_does_not_have(field, key):
    """With module = 'atmodeller' an unknown key, or a key of another species, is refused at load."""
    pytest.importorskip('atmodeller')
    from proteus.config._outgas import Atmodeller, Outgas

    with pytest.raises(ValueError, match=rf'outgas.atmodeller.{field} = {key!r}.*valid keys'):
        Outgas(module='atmodeller', atmodeller=Atmodeller(**{field: key}))
    unchecked = Outgas(module='calliope', atmodeller=Atmodeller(**{field: key}))
    assert getattr(unchecked.atmodeller, field) == key  # only the atmodeller module checks keys


@pytest.mark.unit
def test_atmodeller_key_check_is_skipped_without_atmodeller(monkeypatch):
    """Without an importable atmodeller the key check is skipped; the run stops at its import."""
    import sys

    from proteus.config._outgas import Atmodeller, Outgas

    monkeypatch.setitem(sys.modules, 'atmodeller', None)  # import raises ImportError
    with pytest.raises(ImportError):
        import atmodeller  # noqa: F401
    out = Outgas(module='atmodeller', atmodeller=Atmodeller(eos_N2='N2_nonsense'))
    assert out.atmodeller.eos_N2 == 'N2_nonsense'


@pytest.mark.unit
@pytest.mark.timeout(120)
def test_atmodeller_accepts_every_key_of_each_species():
    """Each species takes every EOS and solubility key atmodeller lists for its Hill name."""
    atmodeller = pytest.importorskip('atmodeller')
    from proteus.config._outgas import _ATMODELLER_NAME, Atmodeller, Outgas

    accepted = set()
    for prefix, catalogue in (('eos', atmodeller.get_eos_models()), ('solubility', None)):
        catalogue = catalogue or atmodeller.get_solubility_models()
        for field in (f for f in Atmodeller.__attrs_attrs__ if f.name.startswith(prefix + '_')):
            gas = field.name.removeprefix(prefix + '_')
            keys = [k for k in catalogue if k.startswith(_ATMODELLER_NAME.get(gas, gas) + '_')]
            assert keys or prefix == 'solubility', f'no {prefix} key for {gas}'
            for key in keys:
                Outgas(module='atmodeller', atmodeller=Atmodeller(**{field.name: key}))
                accepted.add(key)
    assert {'H2O_peridotite_sossi23', 'H2O_zhang09'} <= accepted


@pytest.mark.unit
def test_atmodeller_has_an_eos_field_for_every_gas():
    """Every gas of the atmodeller network has an eos_<gas> field that defaults to the ideal gas."""
    from proteus.config._outgas import Atmodeller
    from proteus.utils.constants import noble_gases

    a = Atmodeller()
    for gas in (*_ATM_GASES, *noble_gases):
        assert getattr(a, f'eos_{gas}') is None
    eos = {f.name for f in Atmodeller.__attrs_attrs__ if f.name.startswith('eos_')}
    assert eos == {f'eos_{gas}' for gas in (*_ATM_GASES, *noble_gases)}


@pytest.mark.unit
def test_atmodeller_key_fields_hypothesis_over_wrong_types():
    """A key field takes a string or 'none'; any other type is refused at load."""
    hypothesis = pytest.importorskip('hypothesis')
    given, settings, st = hypothesis.given, hypothesis.settings, hypothesis.strategies
    from proteus.config._outgas import Atmodeller

    @given(
        field=st.sampled_from(['solubility_H2O', 'eos_H2O', 'eos_He']),
        value=st.one_of(
            st.booleans(),
            st.integers(),
            st.floats(allow_nan=True),
            st.lists(st.text(), max_size=2),
        ),
    )
    @settings(max_examples=60, deadline=None)
    def check(field, value):
        with pytest.raises((TypeError, ValueError)):
            Atmodeller(**{field: value})

    check()
    assert Atmodeller(eos_H2O='none').eos_H2O is None  # the string 'none' is the ideal gas


@pytest.mark.unit
def test_atmodeller_solver_mode_is_ignored_with_a_warning():
    """solver_mode has no 2.x counterpart: a set value warns and is dropped; the default is silent."""
    import warnings

    from proteus.config._outgas import Atmodeller

    with pytest.warns(
        FutureWarning, match='outgas.atmodeller.solver_mode is deprecated and ignored'
    ):
        a = Atmodeller(solver_mode='robust')
    assert a.solver_mode is None
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        Atmodeller()
        Atmodeller(solver_mode='none')
    assert seen == []
