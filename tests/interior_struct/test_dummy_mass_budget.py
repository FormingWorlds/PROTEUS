"""The dummy structure holds the planet mass without the volatile inventory.

``planet.mass_tot`` is the total planet mass; the dummy interior holds it less
the element inventory that ``M_ele`` sums, so ``M_planet = mass_tot + M_volatile_change``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from proteus.utils.constants import M_earth

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _config(mass_tot=1.0):
    return SimpleNamespace(
        planet=SimpleNamespace(
            mass_tot=mass_tot,
            temperature_mode='adiabatic',
            tsurf_init=4000.0,
            tcenter_init=6000.0,
            f_accretion=0.04,
            f_differentiation=0.50,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.325,
            core_frac_mode='mass',
            core_heatcap='self',
            eos_dir='PALEOS_MgSiO3',
        ),
        interior_energetics=SimpleNamespace(num_levels=50, module='aragog'),
    )


def _solve(config, hf_row, tmp_path):
    from proteus.interior_struct.dummy import solve_dummy_structure

    (tmp_path / 'data').mkdir(exist_ok=True)
    solve_dummy_structure(config, hf_row, str(tmp_path))
    return hf_row


@pytest.mark.physics_invariant
def test_the_dummy_interior_holds_the_planet_mass_without_the_inventory(tmp_path):
    hf_row = {'H_kg_total': 3.0e22, 'C_kg_total': 1.0e22, 'Ar_kg_total': 2.0e19}
    hf_row['M_volatile_change'] = -4.0e20
    _solve(_config(1.0), hf_row, tmp_path)
    expected = M_earth - 4.0e20 - (3.0e22 + 1.0e22 + 2.0e19)
    assert hf_row['M_int'] == pytest.approx(expected, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_planet_mass_is_mass_tot_plus_the_ledger_with_rock_vapour_present(tmp_path):
    from proteus.interior_energetics.wrapper import update_planet_mass

    hf_row = {'H_kg_total': 3.0e22, 'O_kg_total': 5.0e21, 'Ne_kg_total': 1.0e18}
    hf_row |= {'Si_kg_total': 2.0e21, 'Mg_kg_total': 1.5e21, 'Na_kg_total': 4.0e20}
    hf_row['M_volatile_change'] = 7.0e19
    _solve(_config(1.3), hf_row, tmp_path)
    update_planet_mass(hf_row)
    assert hf_row['M_planet'] == pytest.approx(1.3 * M_earth + 7.0e19, rel=1e-12)


def test_the_dummy_structure_records_the_volatile_ledger():
    from proteus.interior_struct.common import tracks_volatile_mass

    assert tracks_volatile_mass(_config()) is True
    spider = _config()
    spider.interior_struct.module = 'spider'
    assert tracks_volatile_mass(spider) is False
