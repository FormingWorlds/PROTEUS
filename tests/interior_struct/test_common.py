"""Unit tests for ``proteus.interior_struct.common``.

Covers ``solvus_radius``, the one gate every consumer of the global-miscibility
solvus frame uses (the atmosphere override in the main loop, the SPIDER domain,
the SPIDER entropy remap and the Zalmoxis mesh truncation). The invariant under
test is boundedness: a returned solvus radius lies strictly between the core
and the surface, R_core < R_solvus < R_int, and is finite; anything else keeps
the magma-ocean frame.
"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock

import numpy as np
import pytest

from proteus.config._struct import Struct, Zalmoxis
from proteus.interior_struct.common import (
    DRY_GRAVITY_WARN_SHARE,
    solvus_radius,
    stored_core_target,
    stored_dissolved_target,
    warn_dry_gravity,
)
from proteus.outgas.lid_seal import close_seal
from proteus.utils.constants import noble_gases, vol_element_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_INT = 6.371e6  # Earth radius [m]
R_CORE = 3.48e6  # Earth core radius [m]


def _config(miscibility: bool):
    """Stub config exposing the miscibility switch."""
    config = MagicMock()
    config.interior_struct.zalmoxis.global_miscibility = miscibility
    return config


@pytest.mark.physics_invariant
def test_valid_solvus_inside_the_planet_is_returned():
    """A solvus written by a structure solve, strictly inside the planet, is
    the radius the solvus frame uses, returned unchanged."""
    r = solvus_radius(_config(True), 0.9 * R_INT, R_INT, R_inner=R_CORE)
    assert r == pytest.approx(0.9 * R_INT, rel=1e-12)
    assert R_CORE < r < R_INT
    # Edge case just inside the surface still counts as a solvus.
    r_edge = solvus_radius(_config(True), R_INT * (1 - 1e-9), R_INT, R_inner=R_CORE)
    assert r_edge == pytest.approx(R_INT * (1 - 1e-9), rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'r_solvus',
    [0.0, -1.0e5, 0.3 * R_INT, R_CORE, R_INT, 1.1 * R_INT, np.nan, np.inf, None],
    ids=[
        'zero-initialised-row',
        'negative-radius',
        'inside-the-core',
        'at-the-core',
        'at-the-surface',
        'outside-the-planet',
        'nan',
        'infinite',
        'missing',
    ],
)
def test_unphysical_solvus_keeps_the_magma_ocean_frame(r_solvus):
    """A solvus that is zero (the helpfile initial value), negative, at or
    below the core, at or outside the surface, non-finite or absent is not a
    solvus: the helper returns None so no consumer uses it as a boundary
    radius (a solvus below the core would give SPIDER coresize > 1)."""
    assert solvus_radius(_config(True), r_solvus, R_INT, R_inner=R_CORE) is None
    # Discrimination: a valid solvus between the core and surface does switch frames.
    r = solvus_radius(_config(True), 0.7 * R_INT, R_INT, R_inner=R_CORE)
    assert r == pytest.approx(0.7 * R_INT, rel=1e-12)


@pytest.mark.physics_invariant
def test_miscibility_off_ignores_a_valid_solvus():
    """With global_miscibility off the helpfile solvus is never used, even
    when it holds a physical value."""
    assert solvus_radius(_config(False), 0.9 * R_INT, R_INT, R_inner=R_CORE) is None
    r = solvus_radius(_config(True), 0.9 * R_INT, R_INT, R_inner=R_CORE)
    assert r == pytest.approx(0.9 * R_INT, rel=1e-12)


@pytest.mark.physics_invariant
def test_missing_or_non_finite_bounds_keep_the_magma_ocean_frame():
    """Without a finite outer radius there is no frame to switch to, and a
    missing inner radius falls back to positivity alone."""
    assert solvus_radius(_config(True), 0.5 * R_INT, None) is None
    assert solvus_radius(_config(True), 0.5 * R_INT, np.nan) is None
    assert solvus_radius(_config(True), 0.5 * R_INT, R_INT, R_inner=np.nan) is None
    # Edge case: no inner bound given, so only 0 < R_solvus < R_outer applies.
    r = solvus_radius(_config(True), 0.1 * R_INT, R_INT, R_inner=None)
    assert r == pytest.approx(0.1 * R_INT, rel=1e-12)


@pytest.mark.physics_invariant
def test_negative_inner_radius_keeps_positivity():
    """A negative inner radius does not lower the floor below zero, so a
    negative or zero solvus is still rejected; a positive one is kept."""
    assert solvus_radius(_config(True), -5e4, R_INT, R_inner=-1e5) is None
    assert solvus_radius(_config(True), 0.0, R_INT, R_inner=-1e5) is None
    r = solvus_radius(_config(True), 5e4, R_INT, R_inner=-1e5)
    assert r == pytest.approx(5e4, rel=1e-12)


@pytest.mark.physics_invariant
def test_stored_core_target_returns_a_mass_or_zero_and_refuses_the_rest():
    """The stored core target is a mass: an absent key, None and 0 read as 0 kg (another
    structure module, an older helpfile), a positive value is returned to the last bit,
    and NaN, an infinite value and a negative value, however small, raise an error that
    names the column and the value. Zero itself is not refused."""
    assert stored_core_target({}) == pytest.approx(0.0, abs=0.0)
    assert stored_core_target({'M_core_target': None}) == pytest.approx(0.0, abs=0.0)
    assert stored_core_target({'M_core_target': 0.0}) == pytest.approx(0.0, abs=0.0)
    assert stored_core_target({'M_core_target': 1.9407e24}) == pytest.approx(
        1.9407e24, rel=1e-15
    )
    for bad in (float('nan'), float('inf'), float('-inf'), -1.9407e24, -1.0e-300):
        with pytest.raises(ValueError, match='M_core_target is not a core mass') as err:
            stored_core_target({'M_core_target': bad})
        assert repr(bad) in str(err.value)


@pytest.mark.physics_invariant
def test_stored_dissolved_target_returns_a_mass_or_zero_and_refuses_the_rest():
    """The stored dissolved target is a net mass: an absent key, None, and 0 read as 0 kg (a
    dry mantle, another structure module), a finite value is returned to the last bit, below 0
    as well (nitride weighs less than the O it replaces), and NaN and an infinite value raise
    an error that names the column and the value, so a corrupt row cannot move M_planet."""
    assert stored_dissolved_target({}) == pytest.approx(0.0, abs=0.0)
    assert stored_dissolved_target({'M_dissolved_target': None}) == pytest.approx(0.0, abs=0.0)
    assert stored_dissolved_target({'M_dissolved_target': 0.0}) == pytest.approx(0.0, abs=0.0)
    for mass in (4.29e21, -1.0e21):
        assert stored_dissolved_target({'M_dissolved_target': mass}) == pytest.approx(
            mass, rel=1e-15
        )
    for bad in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(
            ValueError, match='M_dissolved_target is not a dissolved mass'
        ) as err:
            stored_dissolved_target({'M_dissolved_target': bad})
        assert repr(bad) in str(err.value)


def _structure(module, dry_mantle=True, mantle_eos='PALEOS:MgSiO3'):
    """Stub config exposing the structure module and the mantle of the Zalmoxis solve."""
    config = MagicMock()
    config.interior_struct.module = module
    config.interior_struct.zalmoxis.dry_mantle = dry_mantle
    config.interior_struct.zalmoxis.mantle_eos = mantle_eos
    return config


def _melt_row(share):
    """Row of a 1 Earth mass interior whose melt holds ``share`` of ``M_int``: 60 % O, 30 % H
    and 10 % He, and 1 Earth mass of Si that is rock vapour and not a volatile."""
    m = 5.972e24
    parts = {'O': 0.6, 'H': 0.3, 'He': 0.1}
    row = {f'{e}_kg_liquid': x * share * m for e, x in parts.items()}
    return {'M_int': m, 'Si_kg_liquid': m, **row}


@pytest.mark.parametrize(
    ('module', 'share', 'warns'),
    [
        ('dummy', 0.0041, True),
        ('spider', 0.0041, True),
        ('zalmoxis', 0.0041, True),
        ('zalmoxis', 0.0039, False),
    ],
)
def test_a_dry_structure_warns_above_0_4_percent_of_dissolved_volatiles(
    module, share, warns, caplog
):
    """With a dry structure the warning starts at 0.4 % of M_int, counts the volatile elements
    and noble gases in the melt, and leaves the row as it was. The log names the share, the
    direction and the docs page, and no factor, as the factors depend on the planet."""
    row = _melt_row(share)
    before = dict(row)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.common'):
        assert warn_dry_gravity(_structure(module), row) is warns
    assert row == before
    assert ('0.41 % of M_int' in caplog.text) is warns
    assert ('gravity and P_surf are too high' in caplog.text) is warns
    assert ('/model.html#the-gravity-with-dissolved-volatiles' in caplog.text) is warns
    assert 'times' not in caplog.text
    # Only the Zalmoxis structure has a wet option to name.
    assert ('dry_mantle = false' in caplog.text) is (warns and module == 'zalmoxis')


@pytest.mark.parametrize(
    ('mantle_eos', 'can_be_wet'),
    [
        ('WolfBower2018:MgSiO3', True),
        ('PALEOS-2phase:MgSiO3', True),
        ('PALEOS:H2O', False),
        ('Analytic:MgFeSiO3', False),
        ('PALEOS:MgSiO3:0.9 + PALEOS:H2O:0.1', False),
        ('PALEOS:MgSiO3:0.5 + WolfBower2018:MgSiO3:0.5', False),
    ],
)
def test_the_dry_gravity_warning_names_the_wet_option_only_where_it_loads(
    mantle_eos, can_be_wet, caplog
):
    """The warning advises ``dry_mantle = false`` exactly for the mantles that the config
    accepts with it. For each other mantle it still gives the share and the direction."""
    wet = Zalmoxis(mantle_eos=mantle_eos, dry_mantle=False)
    with nullcontext() if can_be_wet else pytest.raises(ValueError, match='needs 1 component'):
        Struct(module='zalmoxis', zalmoxis=wet)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.common'):
        config = _structure('zalmoxis', mantle_eos=mantle_eos)
        assert warn_dry_gravity(config, _melt_row(0.0041)) is True
    assert '0.41 % of M_int' in caplog.text
    assert 'gravity and P_surf are too high' in caplog.text
    assert ('dry_mantle = false' in caplog.text) is can_be_wet


def test_the_dry_gravity_warning_starts_above_its_threshold_and_counts_the_sealed_melt():
    """A share equal to the threshold does not warn and the next larger number does. A lid that
    closes over the same melt changes neither answer, so the sealed melt counts once."""
    m = 5.972e24
    at = DRY_GRAVITY_WARN_SHARE * m
    assert warn_dry_gravity(_structure('dummy'), {'M_int': m, 'H_kg_liquid': at}) is False
    row = {'M_int': m, 'H_kg_liquid': float(np.nextafter(at, np.inf))}
    assert warn_dry_gravity(_structure('dummy'), row) is True
    close_seal(row)
    assert row['H_kg_liquid'] == pytest.approx(0.0, abs=0.0)
    assert warn_dry_gravity(_structure('dummy'), row) is True
    below = {'M_int': m, 'H_kg_liquid': 0.003 * m}
    close_seal(below)
    assert below['H_kg_sealed'] == pytest.approx(0.003 * m, rel=1e-12)
    assert warn_dry_gravity(_structure('dummy'), below) is False


@pytest.mark.parametrize('element', [*vol_element_list, *noble_gases])
def test_each_volatile_element_counts_in_the_dry_gravity_warning(element, caplog):
    """One element above the threshold warns and the log gives its mass; a column that the row
    lacks counts as 0. A NaN mass and a mass in the solid mantle or the atmosphere give none."""
    key = f'{element}_kg_liquid'
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.common'):
        for mass in (4000.0, float('nan')):
            row = {'M_int': 1e6, 'M_atm': 4100.0, key: mass}
            row |= {f'{element}_kg_{r}': 4100.0 for r in ('solid', 'atm')}
            assert warn_dry_gravity(_structure('dummy'), row) is False
        assert caplog.text == ''
        assert warn_dry_gravity(_structure('dummy'), {'M_int': 1e6, key: 4100.0}) is True
    assert 'The melt holds 4.100e+03 kg' in caplog.text
    assert [r.levelname for r in caplog.records] == ['WARNING']


def test_a_wet_zalmoxis_mantle_does_not_warn(caplog):
    """A wet Zalmoxis solve holds the dissolved mass and its volume; the dry_mantle value has
    no meaning for the dummy structure, which warns."""
    row = _melt_row(0.05)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.common'):
        assert warn_dry_gravity(_structure('zalmoxis', dry_mantle=False), row) is False
        assert caplog.text == ''
        assert warn_dry_gravity(_structure('dummy', dry_mantle=False), row) is True
    assert caplog.text.count('5.00 % of M_int') == 1
