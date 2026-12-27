"""Smoke test: CALLIOPE forms S3 to S8 in a PROTEUS outgassing step (``outgas.sulfur_vapour``).

``calc_surface_pressures`` runs the real equilibrium solver of CALLIOPE for a sulfur-rich
planet, and the row then holds the true pressures at the surface and the gas that AGNI takes.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import pytest

pytest.importorskip('calliope.sulfur')

from calliope.sulfur import allotrope_pressures

from proteus.outgas import sulfur_vapour as sv
from proteus.outgas.calliope import calc_surface_pressures
from proteus.outgas.common import expected_keys
from proteus.utils.constants import gas_list
from tests.outgas._calliope_helpers import (  # noqa: F401
    _cold_start_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

AREA = 4.0 * 3.141592653589793 * 6.37e6**2  # surface of the planet of the helpers [m2]


def _solve(on, T_magma, tmp_path, sulfur=2.0e22, phi=0.0, p_large=0.0):
    """Row of a planet of 0.75 Earth masses without melt, whose atmosphere is mostly sulfur."""
    config = _cold_start_config()
    config.outgas.sulfur_vapour = on
    row = dict.fromkeys(expected_keys(), 0.0) | _surface_pressure_hf_row()
    row |= {'T_magma': T_magma, 'Phi_global': phi, 'S3_S8_bar': p_large}
    row['S_kg_total'] = sulfur
    calc_surface_pressures({'output': str(tmp_path)}, config, row)
    assert row['outgas_converged'] > 0
    return config, row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_magma', [1400.0, 1900.0])
def test_the_solve_forms_s3_to_s8_in_equilibrium(T_magma, tmp_path):
    """The larger molecules follow their equilibrium with S2, and no mass or pressure is lost.

    The pressure of the gas carries its weight: P A = M g within 1 %, as without the setting. The
    mean molar mass counts all molecules, so it is above that of the model gas.
    """
    config, row = _solve(True, T_magma, tmp_path)
    p_large = sum(allotrope_pressures(row['S2_bar'], T_magma).values())
    assert row['S3_S8_bar'] == pytest.approx(p_large, rel=1e-9)
    assert row['S3_S8_bar'] > 0.05 * row['S2_bar']
    total = sum(row[f'{g}_bar'] for g in gas_list) + row['S3_S8_bar']
    assert total == pytest.approx(row['P_surf'], rel=1e-9)
    assert row['P_surf'] * 1e5 * AREA == pytest.approx(row['M_atm'] * row['gravity'], rel=1e-2)
    assert row['S_kg_atm'] + row['S_kg_liquid'] == pytest.approx(2.0e22, rel=1e-3)
    # sulfur atoms of the gases, with those of S2 to S8 counted as S2
    in_gas = 2 * row['S2_mol_atm'] + row['SO2_mol_atm'] + row['H2S_mol_atm']
    assert in_gas * 0.03206 == pytest.approx(row['S_kg_atm'], rel=1e-3)
    # the true molar mass, and the row that a restart rebuilds from the composition
    model = row['M_atm'] / sum(row[f'{g}_mol_atm'] for g in gas_list)
    n = sv.true_per_model(config, row)
    assert row['atm_kg_per_mol'] == pytest.approx(model / n, rel=1e-6)
    before = dict(row)
    sv.set_surface_gas(row, T_magma)
    for key in ('S2_bar', 'S3_S8_bar', 'H2S_bar'):
        assert row[key] == pytest.approx(before[key], rel=1e-6), key
    # CALLIOPE rounds the molar mass of S2 to 64.10 g/mol, PROTEUS has 64.12
    assert row['atm_kg_per_mol'] == pytest.approx(before['atm_kg_per_mol'], rel=5e-4)


@pytest.mark.physics_invariant
def test_s3_to_s8_take_s2_from_a_cool_dense_gas(tmp_path):
    """At 1400 K the setting lowers the pressure of S2 by more than half and the gas gets heavier.

    The mass of sulfur in the gas is the same with and without it. At a fixed oxygen fugacity less
    S2 also gives less SO2, and the surface pressure follows the mass of the gas.
    """
    _, on = _solve(True, 1400.0, tmp_path)
    _, off = _solve(False, 1400.0, tmp_path)
    assert on['S2_bar'] < 0.5 * off['S2_bar']
    assert on['atm_kg_per_mol'] > 1.5 * off['atm_kg_per_mol']
    assert on['S_kg_atm'] == pytest.approx(off['S_kg_atm'], rel=1e-3)
    assert on['P_surf'] / off['P_surf'] == pytest.approx(on['M_atm'] / off['M_atm'], rel=1e-3)
    assert on['SO2_bar'] < off['SO2_bar']


def test_without_the_setting_no_key_of_the_solve_changes(tmp_path, monkeypatch):
    """Off, the solve gets no option and the row no pressure of S3 to S8.

    The row starts with 100 bar of them, as in a run that is resumed with the setting off.
    """
    import proteus.outgas.calliope as wrapper

    seen = []
    real = wrapper.equilibrium_atmosphere
    monkeypatch.setattr(
        wrapper,
        'equilibrium_atmosphere',
        lambda t, d, **k: seen.append(dict(d)) or real(t, d, **k),
    )
    _, off = _solve(False, 1400.0, tmp_path, p_large=100.0)
    assert 'sulfur_vapour' not in seen[0]
    assert off['S3_S8_bar'] == 0.0 and off['S2_bar'] > 1000.0
    _solve(True, 1400.0, tmp_path)
    assert seen[1]['sulfur_vapour'] is True


@pytest.mark.physics_invariant
def test_a_planet_without_sulfur_keeps_its_row(tmp_path):
    """Without sulfur the setting changes no gas of the row, and S3 to S8 stay at 0 bar."""
    rows = [_solve(on, 1500.0, tmp_path, sulfur=0.0)[1] for on in (True, False)]
    assert rows[0]['S3_S8_bar'] == 0.0
    for gas in ('H2O', 'CO2', 'H2', 'N2', 'S2'):
        assert rows[0][f'{gas}_bar'] == pytest.approx(rows[1][f'{gas}_bar'], rel=1e-9), gas
    assert rows[0]['H2O_bar'] > 1.0
