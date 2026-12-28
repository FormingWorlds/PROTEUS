"""Unit tests for interior-structure config validation (config/_struct.py).

Covers the cross-field guards in ``Struct.__attrs_post_init__`` and the
``Zalmoxis`` update-interval ordering guard. These are config-validation
(utility) tests: they assert the documented error contracts and that a
valid neighbouring configuration is accepted, so the rejection is driven
by the specific invalid field and not a blanket raise.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging

import pytest
import tomlkit
from helpers import PROTEUS_ROOT

from proteus.config import read_config_object
from proteus.config._struct import Struct, Zalmoxis

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _spider_kwargs(**overrides):
    """Spider Struct kwargs that pass the earlier guards (radius core-frac,
    numeric core density/heatcap) so a later guard under test is reached."""
    base = {
        'module': 'spider',
        'core_frac_mode': 'radius',
        'core_density': 1.0e4,
        'core_heatcap': 1.0e3,
        'melting_dir': 'Monteux-600',
        'eos_dir': 'WolfBower2018_MgSiO3',
    }
    base.update(overrides)
    return base


class TestZalmoxisUpdateInterval:
    """Zalmoxis structure-refresh interval ordering."""

    def test_min_interval_above_interval_is_rejected(self):
        """`update_min_interval` above `update_interval` would let the floor
        block every refresh before the ceiling can fire, so it is rejected."""
        with pytest.raises(ValueError, match='update_min_interval'):
            Zalmoxis(update_interval=10.0, update_min_interval=20.0)
        # Discrimination: min == interval is the boundary and must be allowed,
        # so the guard is a strict ordering check, not a blanket rejection of
        # a set min_interval.
        z = Zalmoxis(update_interval=10.0, update_min_interval=10.0)
        assert z.update_min_interval == pytest.approx(10.0)

    def test_disabled_refresh_skips_the_ordering_guard(self):
        """With `update_interval = 0` (refresh disabled) the ordering guard is
        inert: any `update_min_interval` is accepted because no refresh fires."""
        z = Zalmoxis(update_interval=0.0, update_min_interval=5.0)
        # Edge case: interval 0 is the off switch; the otherwise-illegal
        # min > interval combination must not raise here.
        assert z.update_interval == pytest.approx(0.0)
        assert z.update_min_interval == pytest.approx(5.0)


class TestStructSpiderGuards:
    """Cross-field guards that constrain the spider structure backend."""

    def test_mass_core_frac_requires_zalmoxis(self):
        """`core_frac_mode = "mass"` is only supported by zalmoxis; pairing it
        with spider raises."""
        with pytest.raises(ValueError, match='core_frac_mode = "mass"'):
            Struct(module='spider', core_frac_mode='mass')
        # Discrimination: the same mass mode with zalmoxis is the valid
        # configuration, so the rejection is the spider pairing, not mass mode.
        s = Struct(module='zalmoxis', core_frac_mode='mass')
        assert s.core_frac_mode == 'mass'

    def test_self_core_density_requires_zalmoxis(self):
        """`core_density = "self"` defers to Zalmoxis' structure solve; with
        spider it raises because spider needs a numeric density."""
        with pytest.raises(ValueError, match='core_density'):
            Struct(**_spider_kwargs(core_density='self'))
        # Discrimination: "self" is valid under zalmoxis (the default module),
        # so the rejection is spider-specific.
        s = Struct(module='zalmoxis', core_density='self')
        assert s.core_density == 'self'

    def test_non_positive_core_heatcap_is_rejected(self):
        """A numeric core heat capacity must be positive; zero or negative
        raises regardless of module."""
        with pytest.raises(ValueError, match='core_heatcap'):
            Struct(module='zalmoxis', core_heatcap=-5.0)
        # Discrimination: a positive value of the same field constructs, so the
        # guard is a sign/positivity check, not a rejection of any numeric value.
        s = Struct(module='zalmoxis', core_heatcap=1.0e3)
        assert s.core_heatcap == pytest.approx(1.0e3)

    def test_spider_requires_melting_dir(self):
        """The spider backend reads melting curves from FWL_DATA, so an unset
        `melting_dir` raises."""
        with pytest.raises(ValueError, match='melting_dir'):
            Struct(**_spider_kwargs(melting_dir=None))
        # Discrimination: with melting_dir provided the spider config is
        # accepted, so the rejection is the missing directory specifically.
        s = Struct(**_spider_kwargs())
        assert s.melting_dir == 'Monteux-600'

    def test_spider_requires_eos_dir(self):
        """The spider backend reads its EOS tables from FWL_DATA, so an unset
        `eos_dir` raises once melting_dir is provided."""
        with pytest.raises(ValueError, match='eos_dir'):
            Struct(**_spider_kwargs(eos_dir=None))
        # Discrimination: with both directories set the spider config is
        # accepted, so the rejection is the missing eos_dir specifically.
        s = Struct(**_spider_kwargs())
        assert s.module == 'spider'
        assert s.eos_dir == 'WolfBower2018_MgSiO3'


class TestZalmoxisVolatileGates:
    """Gates on the dissolved-volatile structure path.

    Phase-aware volatile mixing (`dry_mantle = false`) is now supported:
    the pinned Zalmoxis release evaluates a per-shell volatile profile in
    the mantle density. Binodal-aware miscibility (`global_miscibility`)
    still requires the H2-silicate binodal handoff on the Zalmoxis side
    (Zalmoxis tracker #64), so it must still fail loudly at config load
    instead of silently doing nothing at runtime.
    """

    def test_global_miscibility_is_rejected(self):
        """`global_miscibility = true` still raises: the H2-silicate binodal
        handoff it needs is not yet implemented on the Zalmoxis side."""
        with pytest.raises(ValueError, match='global_miscibility'):
            Struct(module='zalmoxis', zalmoxis=Zalmoxis(global_miscibility=True))
        # Discrimination: the default (miscibility off) constructs, so the
        # rejection is the flag, not the zalmoxis module itself.
        s = Struct(module='zalmoxis')
        assert s.zalmoxis.global_miscibility is False

    def test_wet_mantle_is_accepted(self):
        """`dry_mantle = false` now constructs: the gate was lifted once the
        pinned Zalmoxis release gained per-shell volatile-profile support."""
        s = Struct(module='zalmoxis', zalmoxis=Zalmoxis(dry_mantle=False))
        assert s.zalmoxis.dry_mantle is False
        # Retro-compat: the default remains dry, byte-identical to baseline.
        assert Struct(module='zalmoxis').zalmoxis.dry_mantle is True

    def test_use_anderson_defaults_to_true(self):
        """Verify that Zalmoxis.use_anderson defaults to True."""
        assert Zalmoxis().use_anderson is True
        assert Struct(module='zalmoxis').zalmoxis.use_anderson is True

    @pytest.mark.parametrize('module', ['spider', 'dummy', 'zalmoxis'])
    def test_global_miscibility_is_rejected_for_every_structure(self, module):
        """`global_miscibility = true` is rejected for every structure module:
        only the zalmoxis structure writes the solvus that the main loop and
        SPIDER read, so under any other module the solvus frame would start
        from the zero-initialised helpfile values."""
        kwargs = _spider_kwargs() if module == 'spider' else {'module': module}
        with pytest.raises(ValueError, match='global_miscibility'):
            Struct(**kwargs, zalmoxis=Zalmoxis(global_miscibility=True))
        # Discrimination: the same structure with the flag off constructs.
        s = Struct(**kwargs, zalmoxis=Zalmoxis(global_miscibility=False))
        assert s.module == module
        assert s.zalmoxis.global_miscibility is False

    def test_spider_module_skips_the_eos_format_check(self):
        """Under spider the zalmoxis EOS strings are inert: an EOS string that
        fails the zalmoxis format check still constructs. The miscibility
        rejection is the one check that applies to every module."""
        s = Struct(**_spider_kwargs(zalmoxis=Zalmoxis(core_eos='no_colon')))
        assert s.zalmoxis.core_eos == 'no_colon'
        # The paired negative: zalmoxis does enforce the format, so acceptance
        # above is the module skipping the check rather than the check being
        # absent.
        with pytest.raises(ValueError, match='core_eos'):
            Struct(module='zalmoxis', zalmoxis=Zalmoxis(core_eos='no_colon'))


class TestZalmoxisMushyZoneWarning:
    """The mushy_zone_factor no-effect warning must fire only for the EOS
    families that actually ignore the factor.

    mushy_zone_factor scales the derived solidus ``T_sol = T_liq * mzf`` for
    the PALEOS family (unified, 2-phase, and the API variants) through
    ``load_zalmoxis_solidus_liquidus_functions``. For WolfBower2018 and
    RTPress100TPa the melting curves come from file and the factor is inert,
    so there the warning is correct and must still fire.
    """

    @staticmethod
    def _warns(caplog, mantle_eos, mzf=0.8, core_eos='Seager2007:iron'):
        """Construct a zalmoxis Struct and report whether the no-effect
        warning fired for the given layer EOS at the given factor.

        The core defaults to a file-curve EOS so that ``mantle_eos`` alone
        decides the outcome."""
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._struct'):
            Struct(
                module='zalmoxis',
                zalmoxis=Zalmoxis(
                    core_eos=core_eos,
                    mantle_eos=mantle_eos,
                    mushy_zone_factor=mzf,
                ),
            )
        return any('has no effect' in r.getMessage() for r in caplog.records)

    def test_warning_silent_for_the_paleos_family(self, caplog):
        """Each PALEOS-family EOS feeds the factor into the derived solidus, so
        the no-effect warning must stay silent for all four."""
        for eos in (
            'PALEOS:MgSiO3',
            'PALEOS-2phase:MgSiO3',
            'PALEOS-API:MgSiO3',
            'PALEOS-API-2phase:MgSiO3',
        ):
            assert not self._warns(caplog, eos), eos

    def test_warning_fires_for_file_curve_eos(self, caplog):
        """WolfBower2018 and RTPress100TPa read melting curves from file, so the
        factor has no effect and the warning must fire."""
        for eos in ('WolfBower2018:MgSiO3', 'RTPress100TPa:MgSiO3'):
            assert self._warns(caplog, eos), eos

    def test_warning_silent_when_only_the_core_is_paleos(self, caplog):
        """A unified PALEOS core density depends on the factor, so a
        WolfBower2018 mantle above it does not make the setting inert."""
        assert not self._warns(caplog, 'WolfBower2018:MgSiO3', core_eos='PALEOS:iron')

    def test_warning_fires_when_no_layer_is_paleos(self, caplog):
        """Paired negative: with no PALEOS layer anywhere, the warning fires and names the
        EOS of both layers."""
        assert self._warns(caplog, 'WolfBower2018:MgSiO3', core_eos='Seager2007:iron')
        assert 'core EOS Seager2007:iron and mantle EOS WolfBower2018:MgSiO3' in caplog.text

    def test_warning_tracks_the_factor_not_only_the_eos(self, caplog):
        """The warning depends on mushy_zone_factor < 1: at the sharp-boundary
        value 1.0 an ignored setting is not misreported."""
        assert not self._warns(caplog, 'WolfBower2018:MgSiO3', mzf=1.0)
        # Paired positive: the same EOS at 0.8 fires, so silence at 1.0 is the
        # factor guard rather than the EOS being exempt.
        assert self._warns(caplog, 'WolfBower2018:MgSiO3', mzf=0.8)


class TestMeltingDirWithPaleos:
    """melting_dir is not read with Zalmoxis and a PALEOS mantle EOS."""

    @staticmethod
    def _warned(caplog, **kwargs):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._struct'):
            Struct(**kwargs)
        return any('is not read' in r.getMessage() for r in caplog.records)

    def test_warning_for_melting_dir_with_paleos_mantle(self, caplog):
        """The PALEOS curves are used, so a configured melting_dir gives one warning."""
        assert self._warned(caplog, module='zalmoxis', melting_dir='Monteux-600')
        assert sum('is not read' in r.getMessage() for r in caplog.records) == 1

    def test_no_warning_where_melting_dir_is_read(self, caplog):
        """Discrimination: a file-curve mantle EOS or an unset melting_dir stays silent."""
        wb = Zalmoxis(mantle_eos='WolfBower2018:MgSiO3')
        assert not self._warned(
            caplog, module='zalmoxis', zalmoxis=wb, melting_dir='Monteux-600'
        )
        assert not self._warned(caplog, module='zalmoxis', melting_dir=None)

    def test_warning_follows_the_mgsio3_component_of_a_mixture(self, caplog):
        """A PALEOS mixture gets the generated set, so melting_dir is not read; a
        mixture with a Wolf and Bower MgSiO3 component reads it."""
        mix = Zalmoxis(mantle_eos='PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1')
        assert self._warned(caplog, module='zalmoxis', zalmoxis=mix, melting_dir='Monteux-600')
        wb = Zalmoxis(mantle_eos='WolfBower2018:MgSiO3:0.9+PALEOS:H2O:0.1')
        assert not self._warned(
            caplog, module='zalmoxis', zalmoxis=wb, melting_dir='Monteux-600'
        )
        single = Zalmoxis(mantle_eos='PALEOS-2phase:MgSiO3')
        assert self._warned(
            caplog, module='zalmoxis', zalmoxis=single, melting_dir='Monteux-600'
        )


@pytest.mark.parametrize(
    'mantle, rejected',
    [
        ('PALEOS:MgSiO3:0.5+WolfBower2018:MgSiO3:0.5', True),
        ('PALEOS:MgSiO3:0.5+PALEOS-2phase:MgSiO3:0.5', True),
        ('PALEOS:MgSiO3:0.5+PALEOS:MgSiO3:0.5', False),
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', False),
    ],
)
@pytest.mark.parametrize('module', ['zalmoxis', 'dummy'])
@pytest.mark.parametrize(
    'melting_dir', ['Monteux-600', None], ids=['melting-dir', 'no-melting-dir']
)
def test_two_mgsio3_sources_are_rejected_at_load(mantle, rejected, module, melting_dir):
    """A mixture with MgSiO3 components of different keys has no single melting curve,
    so the Zalmoxis structure rejects it, naming both, with or without melting_dir; one key
    repeated is one material. The dummy structure leaves the check to the energetics
    (Config validator)."""
    kwargs = dict(module=module, zalmoxis=Zalmoxis(mantle_eos=mantle), melting_dir=melting_dir)
    if rejected and module == 'zalmoxis':
        with pytest.raises(ValueError, match='MgSiO3 components from different sources') as exc:
            Struct(**kwargs)
        for key in mantle.replace(':0.5', '').split('+'):
            assert key in str(exc.value)
    else:
        Struct(**kwargs)


@pytest.mark.parametrize(
    'mantle, rejected',
    [
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:inf', True),
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:-Infinity', True),
        ('PALEOS:MgSiO3:0.9+PALEOS: H2O', True),
        ('PALEOS:MgSiO3:0.9+H2O:0.1', True),
        ('PALEOS:MgSiO3:0.9+:H2O:0.1', True),
        ('PALEOS:MgSiO3:0.9+PALEOS::0.1', True),
        ('PALEOS:MgSiO3:1.1+PALEOS:H2O:-0.1', True),
        ('PALEOS:MgSiO3:', True),
        ('PALEOS::MgSiO3', True),
        ('PALEOS:MgSiO3:foo', True),
        ('PALEOS:MgSiO3:bar:0.5', True),
        ('PALEOS:MgSiO3:0.5:0.5', True),
        ('PALEOS:MgSiO3: 0.9', True),
        ('PALEOS:nan', True),
        ('PALEOS:MgSiO3:nan', True),
        ('0.5:MgSiO3', True),
        ('PALEOS:MgSiO3:0.9+', True),
        ('PALEOS:MgSiO3:0.9++PALEOS:H2O:0.1', True),
        ('PALEOS:MgSiO3:0.9 + PALEOS:H2O:0.1', False),
        ('PALEOS:MgSiO3:0', True),
        ('PALEOS:MgSiO3:0+PALEOS:H2O:0.1', True),
        ('PALEOS:MgSiO3', False),
    ],
)
def test_an_eos_component_with_a_space_or_a_non_finite_fraction_is_rejected(mantle, rejected):
    """A component that is not '<source>:<material>' with at most one positive finite
    fraction, or that has an inner space, names no registry key or no valid mass fraction for
    Zalmoxis, so it is rejected at load; a zero fraction would leave a mixture member out of
    the structure while the energetics still follow it. Spaces around '+' are fine."""
    kwargs = dict(module='zalmoxis', zalmoxis=Zalmoxis(mantle_eos=mantle))
    if rejected:
        with pytest.raises(ValueError, match='with a positive finite fraction and no spaces'):
            Struct(**kwargs)
    else:
        assert Struct(**kwargs).zalmoxis.mantle_eos == mantle


def test_a_core_component_is_checked_like_a_mantle_component():
    """The core EOS components follow the same format rule as the mantle."""
    with pytest.raises(ValueError, match='`interior_struct.zalmoxis.core_eos` component'):
        Struct(module='zalmoxis', zalmoxis=Zalmoxis(core_eos='PALEOS:iron:foo'))
    loaded = Struct(module='zalmoxis', zalmoxis=Zalmoxis(core_eos='PALEOS:iron:0.5'))
    assert loaded.zalmoxis.core_eos == 'PALEOS:iron:0.5'


@pytest.mark.parametrize(
    'struct',
    [
        {'module': 'zalmoxis'},
        {'module': 'dummy', 'melting_dir': 'Monteux-600'},
        _spider_kwargs(),
    ],
    ids=['zalmoxis', 'dummy', 'spider'],
)
def test_a_config_file_with_an_ice_layer_does_not_load(tmp_path, struct):
    """A config file that names an ice layer stops at load for each structure module, and
    the same file loads after the 2 changes that the message asks for."""
    doc = tomlkit.parse((PROTEUS_ROOT / 'input' / 'all_options.toml').read_text())
    doc['interior_struct'].update(struct)
    zalmoxis = doc['interior_struct']['zalmoxis']
    zalmoxis.update(ice_layer_eos='PALEOS:H2O', mantle_mass_fraction=0.4)
    path = tmp_path / 'init_coupler.toml'
    path.write_text(tomlkit.dumps(doc))
    with pytest.raises(
        ValueError, match="ice_layer_eos = 'PALEOS:H2O'` is not supported"
    ) as err:
        read_config_object(path)
    assert '`ice_layer_eos = "none"` and `mantle_mass_fraction = 0`' in str(err.value)

    zalmoxis.update(ice_layer_eos='none', mantle_mass_fraction=0)
    path.write_text(tomlkit.dumps(doc))
    loaded = read_config_object(path).interior_struct
    assert (loaded.module, loaded.zalmoxis.ice_layer_eos) == (struct['module'], None)


def test_only_none_passes_as_ice_layer():
    """Every TOML value of ``ice_layer_eos`` except the word "none" is refused, the empty
    string, ``false`` and 0 included, also when it is set on a loaded config."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    loaded = Zalmoxis(ice_layer_eos='none')

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(
        st.one_of(
            st.sampled_from(['', 'None', 'NONE', 'PALEOS:H2O', 'Seager2007:H2O', 'H2O']),
            st.booleans(),
            st.integers(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.text().filter(lambda t: t != 'none'),
            st.lists(st.text()),
        )
    )
    def _check(value):
        with pytest.raises(ValueError, match='ice_layer_eos'):
            Zalmoxis(ice_layer_eos=value)
        with pytest.raises(ValueError, match='ice_layer_eos'):
            loaded.ice_layer_eos = value

    _check()
    assert loaded.ice_layer_eos is None
    assert Zalmoxis().ice_layer_eos is None


_MGSIO3_MANTLES = [
    'PALEOS:MgSiO3',
    'PALEOS-2phase:MgSiO3',
    'PALEOS-2phase:MgSiO3-highres',
    'PALEOS-API:MgSiO3',
    'Seager2007:MgSiO3',
    'WolfBower2018:MgSiO3',
    'RTPress100TPa:MgSiO3',
    'Analytic:MgSiO3',
]
_OTHER_MANTLES = [
    'PALEOS:H2O',
    'PALEOS:iron',
    'PALEOS-API:H2O',
    'Seager2007:H2O',
    'Chabrier:H',
    'Analytic:MgFeSiO3',
]


def _refusal_of_a_wet_mantle(mantle):
    """Message for ``mantle`` with ``dry_mantle = false``. It loads dry, and wet where another
    structure module ignores the switch."""
    with pytest.raises(ValueError, match='needs 1 component, and it must be MgSiO3') as err:
        Struct(module='zalmoxis', zalmoxis=Zalmoxis(mantle_eos=mantle, dry_mantle=False))
    dry = Struct(module='zalmoxis', zalmoxis=Zalmoxis(mantle_eos=mantle, dry_mantle=True))
    assert dry.zalmoxis.mantle_eos == mantle
    for kwargs in ({'module': 'dummy'}, _spider_kwargs()):
        wet = Zalmoxis(mantle_eos=mantle, dry_mantle=False)
        assert Struct(**kwargs, zalmoxis=wet).zalmoxis.dry_mantle is False
    return str(err.value)


@pytest.mark.parametrize('mantle', _OTHER_MANTLES)
def test_a_wet_mantle_that_is_not_mgsio3_is_refused(mantle):
    """With ``dry_mantle = false`` water, hydrogen, iron and another silicate do not load."""
    message = _refusal_of_a_wet_mantle(mantle)
    assert f'`interior_struct.zalmoxis.mantle_eos = "{mantle}"`' in message
    assert '`dry_mantle = true`' in message  # the way out


@pytest.mark.parametrize('second', ['PALEOS:H2O', 'PALEOS:iron', 'Analytic:MgFeSiO3'])
def test_a_wet_mantle_that_is_a_mixture_is_refused(second):
    """A mixture keeps its own fractions, so it would hold another mass of dissolved volatiles:
    it does not load wet, also when each component is MgSiO3 (that one has no dry form)."""
    mixture = f'PALEOS:MgSiO3:0.9 + {second}:0.1'
    message = _refusal_of_a_wet_mantle(mixture)
    assert f'mantle_eos = "{mixture}"' in message
    assert 'a mixture keeps its own fractions' in message
    both = Zalmoxis(mantle_eos='PALEOS:MgSiO3:0.9 + Seager2007:MgSiO3:0.1', dry_mantle=False)
    with pytest.raises(ValueError, match='needs 1 component, and it must be MgSiO3'):
        Struct(module='zalmoxis', zalmoxis=both)


@pytest.mark.parametrize('mantle', _MGSIO3_MANTLES)
def test_a_wet_mgsio3_mantle_loads(mantle):
    """Each MgSiO3 material loads with ``dry_mantle = false``, which is not the default."""
    loaded = Struct(module='zalmoxis', zalmoxis=Zalmoxis(mantle_eos=mantle, dry_mantle=False))
    assert (loaded.zalmoxis.mantle_eos, loaded.zalmoxis.dry_mantle) == (mantle, False)
    assert Zalmoxis().dry_mantle is True


def _config_with(gas_pressure, struct='zalmoxis', interior='aragog'):
    """The reference config with this gas pressure rule, structure and interior module."""
    import attrs

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'all_options.toml')
    zalmoxis = attrs.evolve(cfg.interior_struct.zalmoxis, gas_pressure=gas_pressure)
    melting_dir = None if struct == 'zalmoxis' else 'Monteux-600'
    return attrs.evolve(
        cfg,
        interior_struct=attrs.evolve(
            cfg.interior_struct, module=struct, zalmoxis=zalmoxis, melting_dir=melting_dir
        ),
        interior_energetics=attrs.evolve(cfg.interior_energetics, module=interior),
    )


@pytest.mark.parametrize(
    'struct, interior, loads',
    [('zalmoxis', 'aragog', True), ('dummy', 'aragog', False), ('zalmoxis', 'spider', False)],
    ids=['zalmoxis_aragog', 'dummy_structure', 'spider_interior'],
)
def test_a_mantle_that_follows_the_gas_needs_zalmoxis_and_aragog(struct, interior, loads):
    """``gas_pressure = 'follow'`` loads with the Zalmoxis structure and the Aragog interior, and
    every other pair is refused with the 2 modules it needs. The same pair loads with
    ``last_solve``, the default, so the refusal is of this rule alone."""
    assert Zalmoxis().gas_pressure == 'last_solve'
    assert _config_with('last_solve', struct, interior).interior_struct.module == struct
    if loads:
        built = _config_with('follow', struct, interior)
        assert built.interior_struct.zalmoxis.gas_pressure == 'follow'
    else:
        with pytest.raises(ValueError, match="gas_pressure = 'follow' needs") as err:
            _config_with('follow', struct, interior)
        assert f"not '{struct}' and '{interior}'" in str(err.value)


def test_a_mantle_that_follows_the_gas_needs_entropy_tables():
    """With ``const_properties = true`` the temperature of the rock does not depend on the
    pressure, so ``gas_pressure = 'follow'`` is refused and ``last_solve`` loads."""
    import attrs

    cfg = _config_with('last_solve')
    constant = attrs.evolve(
        cfg.interior_energetics,
        const_properties=True,
        aragog=attrs.evolve(cfg.interior_energetics.aragog, core_bc='energy_balance'),
    )
    cfg = attrs.evolve(cfg, interior_energetics=constant)
    assert cfg.interior_energetics.const_properties is True
    zalmoxis = attrs.evolve(cfg.interior_struct.zalmoxis, gas_pressure='follow')
    with pytest.raises(ValueError, match='const_properties = false'):
        attrs.evolve(cfg, interior_struct=attrs.evolve(cfg.interior_struct, zalmoxis=zalmoxis))


def test_no_other_value_is_a_gas_pressure_rule():
    """A TOML boolean, a number, a list, another text or another case of the 2 names is refused
    at load, over the whole range of wrong values."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    scalars = st.booleans() | st.integers() | st.floats() | st.text(max_size=12)
    names = st.sampled_from(['Follow', 'follow ', 'last solve', '', 'none', 'true'])

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(value=scalars | names | st.lists(scalars, max_size=2) | st.none())
    def refused(value):
        hypothesis.assume(value not in ('last_solve', 'follow'))
        with pytest.raises((ValueError, TypeError)):
            Zalmoxis(gas_pressure=value)

    refused()
    for value in ('last_solve', 'follow'):
        assert Zalmoxis(gas_pressure=value).gas_pressure == value
