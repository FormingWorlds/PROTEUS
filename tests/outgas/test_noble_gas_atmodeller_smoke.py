"""Noble gas outgassing through the atmodeller wrapper, with the real atmodeller solver.

Runs the wrapper with a helium budget and checks that it puts the noble gas into the
species network, the mass constraints and the output, and that the helium mass is
conserved. The helium dissolves by the Jambon et al. (1986) law of atmodeller.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import gravitational_constant

pytest.importorskip('atmodeller')
pytest.importorskip('calliope')  # the wrapper module imports calliope constants

from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller
from proteus.utils.constants import element_list, gas_list, noble_gases, vol_gas_list
from proteus.utils.coupler import assert_mass_conservation
from tests.outgas._atmodeller_fake import make_config

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _atmodeller_config():
    """Config of the atmodeller wrapper for C-H-O-N-S plus He, ideal gases, no reactive law."""
    config = make_config(shift=0.0)
    config.outgas.atmodeller.solubility_H2O = None
    config.outgas.atmodeller.solver_max_steps = 256
    config.outgas.atmodeller.solver_multistart = 20
    config.outgas.mass_thresh = 1e10
    return config


def _hf_row(He_kg):
    hf = {
        'M_mantle': 4.03e24,
        'M_core': 1.94e24,
        'M_int': 5.97e24,
        'M_planet': 5.97e24,
        'gravity': 9.81,
        'R_int': 6.37e6,
        'T_magma': 1800.0,
        'Phi_global': 1.0,
    }
    for e in element_list:
        hf[f'{e}_kg_total'] = 0.0
    hf['H_kg_total'] = 1.5e20
    hf['C_kg_total'] = 3.0e19
    hf['He_kg_total'] = He_kg
    for s in list(gas_list) + list(noble_gases):
        hf[f'{s}_bar'] = 0.0
    return hf


@pytest.mark.physics_invariant
def test_atmodeller_backend_conserves_helium_mass():
    """The atmodeller wrapper partitions a helium budget between atmosphere
    and melt and writes back masses that close against the supplied budget.
    Mass conservation is the contract: total helium out equals helium in.
    """
    He_kg = 3.0e16
    hf = _hf_row(He_kg)
    calc_surface_pressures_atmodeller({}, _atmodeller_config(), hf)

    reservoir = hf['He_kg_atm'] + hf['He_kg_liquid']
    assert reservoir == pytest.approx(He_kg, rel=1e-6)
    assert hf['He_kg_total'] == pytest.approx(He_kg, rel=1e-6)
    assert hf['He_kg_solid'] == 0.0
    # Both reservoirs are physical.
    assert hf['He_kg_atm'] > 0.0
    assert hf['He_kg_liquid'] > 0.0
    assert hf['He_bar'] > 0.0
    # The C-H-O-N-S background is still solved and present.
    assert hf['H2O_bar'] > 0.0
    assert hf['P_surf'] > 0.0


@pytest.mark.physics_invariant
def test_atmodeller_helium_partitioning_scales_with_budget():
    """A larger helium budget yields a larger helium partial pressure and a
    larger dissolved helium mass, both still closing against the budget.
    """
    out = []
    for He_kg in (3.0e15, 3.0e16, 3.0e17):
        hf = _hf_row(He_kg)
        calc_surface_pressures_atmodeller({}, _atmodeller_config(), hf)
        out.append(hf)
        assert hf['He_kg_atm'] + hf['He_kg_liquid'] == pytest.approx(He_kg, rel=1e-6)

    bars = [h['He_bar'] for h in out]
    diss = [h['He_kg_liquid'] for h in out]
    assert bars[0] < bars[1] < bars[2]
    assert diss[0] < diss[1] < diss[2]
    # A trace helium budget must not be dropped by the major-volatile
    # threshold: even 3e15 kg (well below outgas.mass_thresh) is partitioned.
    assert out[0]['He_bar'] > 0.0


def test_atmodeller_no_noble_budget_leaves_helium_absent():
    """With no helium budget, the atmodeller solve carries no helium: the
    tracked helium mass stays zero, so a run without a noble budget is
    unaffected by the noble gas wiring.
    """
    hf = _hf_row(0.0)
    calc_surface_pressures_atmodeller({}, _atmodeller_config(), hf)
    assert hf['He_kg_total'] == hf['He_kg_atm'] == hf['He_bar'] == 0.0
    # The C-H-O-N-S solve still ran.
    assert hf['H2O_bar'] > 0.0


@pytest.mark.physics_invariant
def test_a_helium_rest_below_the_mole_floor_passes_the_trapping_closure():
    """He of 3 kg (750 mol) stays out of the solve; booked in the atmosphere it closes, so the
    per-element check that runs with trapping on passes and escape can still remove it."""
    he = 3.0
    hf = _hf_row(he)
    calc_surface_pressures_atmodeller({}, _atmodeller_config(), hf)
    assert hf['He_kg_atm'] == hf['He_kg_total'] == he
    M_below = hf['M_int'] + sum(hf.get(f'{s}_kg_liquid', 0.0) for s in gas_list)
    R = hf['R_int']
    weight = he * gravitational_constant * M_below / R**2 / (4.0 * np.pi * R**2) / 1e5
    assert hf['He_bar'] == pytest.approx(weight, rel=1e-9, abs=0.0)  # booked at its weight
    hf['M_atm'] = hf['M_vol_atm'] = sum(hf.get(f'{s}_kg_atm', 0.0) for s in vol_gas_list)
    assert_mass_conservation(
        hf, check_element_closure=True, derived_elements=('O',), closure_rtol=1e-4
    )
