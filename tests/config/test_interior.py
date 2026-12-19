"""Tests for ``proteus.config._interior``: the mush rheology section ``MushRheology``.

Covers the ``[interior_energetics.rheology]`` block: the default and the valid and invalid
inputs of the Nur model's critical melt volume fraction, the 'nur' profile requirements,
and the block in ``input/all_options.toml``.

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
    """rheology_elastic_prf = 'nur' is refused until the PALEOS moduli tables are released.
    After that, it fails without the critical fraction or without Aragog.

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
    # the remaining checks, as they apply once the PALEOS moduli tables are released
    monkeypatch.setattr('proteus.config._config.NUR_TABLES_AVAILABLE', True)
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


def test_surface_bc_mode_tangent_is_an_aragog_mode():
    """'tangent' is accepted with Aragog and refused with SPIDER, with the lid of the mush base,
    with the top-cell step limit and with the ultra-thin boundary layer, each by a message that
    names the other setting."""
    from proteus.config._interior import Aragog, Interior, Rheology

    assert Interior(module='aragog', surface_bc_mode='tangent').surface_bc_mode == 'tangent'
    with pytest.raises(ValueError, match="module = 'spider'"):
        Interior(module='spider', surface_bc_mode='tangent')
    with pytest.raises(ValueError, match='top_cell_dt_limit'):
        Interior(
            module='aragog', surface_bc_mode='tangent', aragog=Aragog(top_cell_dt_limit=True)
        )
    with pytest.raises(ValueError, match='param_utbl'):
        Interior(module='aragog', surface_bc_mode='tangent', param_utbl=True)
    assert Interior(module='aragog', surface_bc_mode='grey_body', param_utbl=True).param_utbl
    with pytest.raises(ValueError, match="surface_bc_mode = 'flux'"):
        Interior(
            module='aragog',
            surface_bc_mode='tangent',
            aragog=Aragog(lid_mush_base=True, rheology=Rheology(enabled=True)),
        )


@pytest.mark.parametrize('value', ['Tangent', 'tangent ', 'grey', '', True, 1, 1.0, None])
def test_surface_bc_mode_rejects_other_values(value):
    """surface_bc_mode takes the 3 mode names only, in lower case, and no other type."""
    from proteus.config._interior import Interior

    with pytest.raises((ValueError, TypeError)) as exc:
        Interior(module='aragog', surface_bc_mode=value)
    assert 'surface_bc_mode' in str(exc.value)
