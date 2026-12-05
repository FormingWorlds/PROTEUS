"""Tests for the atmodeller outgassing wrapper's per-element reservoir accounting.

Module under test: ``proteus.outgas.atmodeller``.

The atmodeller solver reports per-species masses but not the per-element
reservoir masses that CALLIOPE writes natively. ``_populate_volatile_element_
reservoirs`` reconstructs the per-element ``{e}_kg_atm`` / ``_kg_liquid`` /
``_kg_solid`` fields from the per-species inventory by stoichiometry. It does
NOT write the per-element ``{e}_kg_total`` slot, which is owned by escape (the
running-budget owner) and, for oxygen, by the authoritative ``O_kg_total``
write. These tests pin that reconstruction and guard the coupling invariant
that motivates it: with the per-element atmospheric reservoir populated, the
escape step (``calc_new_elements`` under the default ``reservoir = "outgas"``)
keeps a live element budget instead of collapsing it to zero (which would
otherwise make atmodeller skip and freeze the atmosphere).

Invariants exercised:

* Stoichiometric fidelity / analytic limit: each element's mass fraction in a
  species equals the closed-form ``n * m_element / m_species`` (pinned for H/O
  in water against IUPAC atomic masses; reference_pinned).
* Mass conservation: the species mass split among constituent elements sums
  back to the total species mass.
* Positivity / boundedness: an empty inventory yields exactly zero per element.
* Coupling regression: a populated element budget survives a non-negligible
  outgas-reservoir escape debit, whereas the zeroed-reservoir bug state
  collapses it.

See ``docs/How-to/testing.md``,
``docs/Explanations/test_framework.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.escape.wrapper import calc_new_elements
from proteus.outgas.atmodeller import (
    _VOLATILE_ELEMENT_STOICH,
    _populate_volatile_element_reservoirs,
    calc_surface_pressures_atmodeller,
)
from proteus.utils.constants import element_mmw, gas_list, noble_gases, secs_per_year, vol_list
from proteus.utils.helper import eval_gas_mmw

# NOTE: do NOT importorskip('atmodeller') at module scope. The helper tests below
# exercise only pure-Python reconstruction (`_populate_volatile_element_reservoirs`,
# `_cached_model`, the stoichiometry table) and must stay collectable on CI
# runners that omit atmodeller. The end-to-end tests that patch
# `atmodeller.EquilibriumModel` call `importorskip` locally instead.

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _element_total(hf_row: dict, e: str) -> float:
    """Sum the per-reservoir element masses the helper writes."""
    return sum(float(hf_row.get(f'{e}_kg_{r}', 0.0)) for r in ('atm', 'liquid', 'solid'))


def test_stoich_table_covers_exactly_the_volatile_species():
    """The composition table must match constants.vol_list exactly.

    A species in ``vol_list`` absent from the table would have its element mass
    silently dropped (a mass leak); an extra species would track an element the
    rest of the pipeline ignores. The import-time assertion enforces this; this
    test pins the contract and documents the deliberate exclusion of the SiO
    vapour species, which atmodeller does not outgas.
    """
    assert set(_VOLATILE_ELEMENT_STOICH) == set(vol_list)
    assert 'SiO' not in _VOLATILE_ELEMENT_STOICH  # vapour, not outgassed here
    # Every element referenced has a molar mass available (no KeyError path).
    for comp in _VOLATILE_ELEMENT_STOICH.values():
        assert all(element_mmw[el] > 0.0 for el in comp)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_water_split_matches_closed_form_mass_fractions(validation_plot):
    """A pure-water inventory splits into H and O by the closed-form fractions.

    For H2O the atomic-O mass fraction is m_O / (2 m_H + m_O) = 0.88809 and the
    H fraction is the complement, 0.11191 (analytic limit from IUPAC atomic
    masses, https://iupac.qmul.ac.uk/AtWt/). The discrimination guard rules out
    a naive equal (0.5/0.5) split, which would put H and O each at half the
    water mass and miss the pinned fractions by ~0.39 (far above tolerance).
    The helper writes the reservoir split only; the element total is its sum.
    """
    m_h2o = 4.0e21  # kg, both reservoirs populated to exercise atm+liquid
    hf_row = {
        'H2O_kg_atm': 2.5e21,
        'H2O_kg_liquid': 1.5e21,
        'H2O_kg_solid': 0.0,
    }
    _populate_volatile_element_reservoirs(hf_row, element_mmw)

    o_total = _element_total(hf_row, 'O')
    h_total = _element_total(hf_row, 'H')

    # Pinned closed-form fractions (hand-computed from IUPAC atomic masses).
    frac_o, frac_h, equal = 0.88809, 0.11191, 0.5
    assert o_total == pytest.approx(m_h2o * frac_o, rel=1e-4)
    assert h_total == pytest.approx(m_h2o * frac_h, rel=1e-4)

    # Discrimination guard: an equal-split (0.5 each) would place H at 2.0e21 kg,
    # differing from the correct 4.47e20 kg by >> tol.
    assert abs(h_total - m_h2o * equal) > 0.3 * m_h2o

    # Mass conservation: the split conserves the water mass exactly.
    assert h_total + o_total == pytest.approx(m_h2o, rel=1e-12)
    # The atmospheric reservoir (the field escape reads) carries its share.
    assert hf_row['H_kg_atm'] == pytest.approx(2.5e21 * frac_h, rel=1e-4)
    # Crucially the total slot is NOT written by the helper (escape owns it).
    assert 'H_kg_total' not in hf_row

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(['O', 'H'], [o_total / m_h2o, h_total / m_h2o], width=0.5, label='Helper split')
        ax.plot(['O', 'H'], [frac_o, frac_h], 's', mfc='none', ms=12, label='Closed form')
        ax.axhline(equal, ls='--', label='Equal split')
        ax.set_ylabel('Mass fraction of the water')
        ax.set_ylim(0.0, 1.0)
        ax.legend()
        fig.tight_layout()
        return fig

    validation_plot(figure, 'outgas_atmodeller_water_split')


@pytest.mark.physics_invariant
def test_mixed_inventory_conserves_total_mass_across_elements():
    """A multi-species inventory conserves total mass when split to elements.

    The sum of all per-element reservoir masses must equal the sum of all
    per-species masses: splitting molecules into atoms moves mass between
    bookkeeping slots but creates and destroys none. Water, carbon dioxide and
    nitrogen exercise H, O, C and N with distinct, non-degenerate stoichiometry.
    """
    hf_row = {
        'H2O_kg_atm': 3.0e20,
        'H2O_kg_liquid': 1.0e20,
        'H2O_kg_solid': 0.0,
        'CO2_kg_atm': 2.0e20,
        'CO2_kg_liquid': 0.0,
        'CO2_kg_solid': 0.0,
        'N2_kg_atm': 5.0e19,
        'N2_kg_liquid': 0.0,
        'N2_kg_solid': 0.0,
    }
    species_total = 4.0e20 + 2.0e20 + 5.0e19  # H2O + CO2 + N2
    _populate_volatile_element_reservoirs(hf_row, element_mmw)

    element_total = sum(_element_total(hf_row, e) for e in ('H', 'O', 'C', 'N', 'S', 'Si'))
    assert element_total == pytest.approx(species_total, rel=1e-12)

    # Nitrogen is elemental in N2, so its whole mass maps to N (a non-trivial
    # check distinct from the fractional H/O split), and C is strictly positive.
    assert _element_total(hf_row, 'N') == pytest.approx(5.0e19, rel=1e-12)
    assert _element_total(hf_row, 'C') > 0.0
    assert _element_total(hf_row, 'S') == 0.0  # no S-bearing species present


@pytest.mark.physics_invariant
def test_empty_inventory_yields_zero_per_element():
    """An inventory with no volatile species mass leaves every element at zero.

    Boundary case: the desiccated / pre-outgas limit. Every per-element
    reservoir must be exactly zero (not a stale or negative value), so a
    genuinely empty atmosphere is reported as empty rather than carrying phantom
    mass. A NaN species mass must also not leak into the reservoirs.
    """
    hf_row = {
        f'{sp}_kg_{r}': 0.0
        for sp in _VOLATILE_ELEMENT_STOICH
        for r in ('atm', 'liquid', 'solid')
    }
    hf_row['H2O_kg_atm'] = float('nan')  # a non-finite input must be rejected
    _populate_volatile_element_reservoirs(hf_row, element_mmw)

    for e in ('H', 'O', 'C', 'N', 'S', 'Si'):
        assert _element_total(hf_row, e) == 0.0
    # The atmospheric reservoir specifically is a hard zero (the field escape
    # reads), and the NaN did not propagate.
    assert hf_row['H_kg_atm'] == 0.0


@pytest.mark.physics_invariant
def test_element_budget_survives_outgas_reservoir_escape():
    """A populated element budget survives a real outgas-escape debit.

    Regression for the frozen-atmosphere defect: escape's ``calc_new_elements``
    under ``reservoir = "outgas"`` reads ``{e}_kg_atm``. When atmodeller leaves
    those at zero, the routine sees an empty reservoir and returns a zeroed
    inventory, after which atmodeller is skipped and the atmosphere freezes.
    With the per-element atmospheric reservoir populated from species, the debit
    is applied (not collapsed) and matches the closed-form escape attribution.
    """
    hf_row = {
        'H2O_kg_atm': 2.0e21,
        'H2O_kg_liquid': 2.0e21,
        'H2O_kg_solid': 0.0,
        'CO2_kg_atm': 1.0e20,
        'CO2_kg_liquid': 0.0,
        'CO2_kg_solid': 0.0,
        # A deliberately large rate so the debit is a few percent of the budget,
        # not a negligible perturbation the tolerance would hide.
        'esc_rate_total': 3.0e12,  # kg/s
    }
    _populate_volatile_element_reservoirs(hf_row, element_mmw)
    # Whole-planet element budget (escape's old_total) = the reservoir sum.
    for e in ('H', 'O', 'C'):
        hf_row[f'{e}_kg_total'] = _element_total(hf_row, e)
    h_budget = hf_row['H_kg_total']
    assert h_budget > 1.0e20  # sanity

    dt = 1.0  # yr
    esc_mass = 3.0e12 * secs_per_year * dt
    m_vols_atm = sum(float(hf_row.get(f'{e}_kg_atm', 0.0)) for e in ('H', 'O', 'C'))
    if m_vols_atm > 0:
        expected_h = h_budget - esc_mass * (hf_row['H_kg_atm'] / m_vols_atm)
    else:
        expected_h = h_budget  # No escape debit when no volatile atmosphere

    tgt = calc_new_elements(hf_row, dt=dt, reservoir='outgas')

    # The debit is non-negligible AND matches the closed-form attribution.
    assert (h_budget - tgt['H']) > 0.01 * h_budget  # a real, resolvable debit
    assert tgt['H'] == pytest.approx(expected_h, rel=1e-9)

    # An empty atmospheric reservoir provides no escape losses,
    # preserving the planet-level budget without collapsing to zero.
    empty_row = dict(hf_row)
    for e in element_mmw:
        empty_row[f'{e}_kg_atm'] = 0.0
    tgt_empty = calc_new_elements(empty_row, dt=dt, reservoir='outgas')
    assert (h_budget - tgt_empty['H']) == pytest.approx(0.0, abs=1e-6)
    assert tgt_empty['H'] == pytest.approx(h_budget, rel=1e-12)
    assert tgt_empty['H'] > 1.0e20  # discriminates against the zero collapse


@pytest.mark.physics_invariant
def test_o2_endpoint_keeps_live_budget_no_false_desiccation():
    """A desiccated-to-O2 atmosphere keeps a live budget (no false refusal).

    The T1 desiccation endpoint: H/C/N/S deplete and the atmosphere becomes
    nearly pure O2. O2 is pure oxygen, so the reservoir reconstruction maps its
    whole mass to O_kg_atm. Escape's outgas reservoir then sees a non-empty O
    reservoir and debits it normally; the per-element budget does NOT collapse to
    zero, which is what previously zeroed the whole inventory and made the
    desiccation gate read a spurious 'unexplained loss' on the O2 endpoint.
    """
    hf_row = {
        'O2_kg_atm': 9.0e21,
        'O2_kg_liquid': 0.0,
        'O2_kg_solid': 0.0,
        # H/C/N/S species depleted to trace amounts (below mass_thresh).
        'H2O_kg_atm': 1.0e2,
        'H2O_kg_liquid': 0.0,
        'H2O_kg_solid': 0.0,
        'esc_rate_total': 1.0e3,  # kg/s, modest escape
    }
    _populate_volatile_element_reservoirs(hf_row, element_mmw)

    # O2 is pure oxygen, so its whole mass maps to the O atmospheric reservoir.
    assert hf_row['O_kg_atm'] == pytest.approx(9.0e21, rel=1e-12)
    # H is only the trace water, far below the O inventory (asymmetric endpoint).
    assert hf_row['H_kg_atm'] < 1.0e2

    # Whole-planet budget = reservoir sum; escape then debits without collapse.
    for e in ('O', 'H'):
        hf_row[f'{e}_kg_total'] = _element_total(hf_row, e)
    tgt = calc_new_elements(hf_row, dt=1.0, reservoir='outgas')

    # The O budget survives the escape call (does NOT collapse to zero); this is
    # the mechanism that keeps the desiccation gate from a spurious refusal at
    # the O2 endpoint.
    assert tgt['O'] > 0.99 * 9.0e21

    # With no atmospheric oxygen, escape draws nothing and preserves
    # the total oxygen budget against false refusal.
    o_budget = hf_row['O_kg_total']
    empty_row = dict(hf_row)
    for e in element_mmw:
        empty_row[f'{e}_kg_atm'] = 0.0
    tgt_empty = calc_new_elements(empty_row, dt=1.0, reservoir='outgas')
    assert (o_budget - tgt_empty['O']) == pytest.approx(0.0, abs=1e-6)
    assert tgt_empty['O'] == pytest.approx(o_budget, rel=1e-12)
    assert tgt_empty['O'] > 8.0e21  # discriminates against the zero collapse
    # rel=1e-4 because the debit is a 3e10 kg difference between two 9e21 kg
    # totals, where double precision resolves only about 2e6 kg (rel 6e-5).
    assert (o_budget - tgt['O']) == pytest.approx(1.0e3 * secs_per_year * 1.0, rel=1e-4)


def test_model_cache_builds_once_per_species_network():
    """The solver model is built once per species network and then reused.

    atmodeller compiles its JIT solver on first build and caches it on the model
    instance; constructing a fresh model every solve forces a recompile whose
    compilation memory accumulates to an out-of-memory kill after a few dozen
    steps. The cache must return the identical instance for a repeated species
    signature (built once) and build a fresh instance only when the active
    network changes, while keeping earlier networks cached (not evicted).
    """
    from proteus.outgas.atmodeller import _MODEL_CACHE, _cached_model

    _MODEL_CACHE.clear()
    builds = []

    def build():
        builds.append(1)
        return object()

    sig_full = ('H2O', 'CO2', 'O2')
    m1 = _cached_model(sig_full, build)
    m2 = _cached_model(sig_full, build)  # repeat signature -> cache hit
    assert m1 is m2  # same instance reused (solver not rebuilt)
    assert len(builds) == 1  # built exactly once for the repeated network

    # A reduced network (an element dropped below threshold) builds a distinct
    # model; the build runs again only for the new signature.
    sig_reduced = ('H2O', 'O2')
    m3 = _cached_model(sig_reduced, build)
    assert m3 is not m1
    assert len(builds) == 2

    # The original network is still cached (not evicted by the new one).
    assert _cached_model(sig_full, build) is m1
    assert len(builds) == 2

    # Boundary: the empty species network (no active species) is a legal,
    # distinct key and is cached like any other.
    empty = _cached_model((), build)
    assert empty is not m1
    assert _cached_model((), build) is empty
    assert len(builds) == 3
    _MODEL_CACHE.clear()


# ---------------------------------------------------------------------------
# Atmospheric-mass sourcing + species-key mapping regression
# (calc_surface_pressures_atmodeller end-to-end with atmodeller mocked)
# ---------------------------------------------------------------------------


def _species_mass_frac(stoich: dict, el: str) -> float:
    """Mass fraction of element ``el`` in a species, from ``element_mmw``."""
    sp_mmw = sum(n * element_mmw[e] for e, n in stoich.items())
    return stoich.get(el, 0) * element_mmw[el] / sp_mmw


# proteus name -> (atmodeller output key, stoichiometry). Sulfur dioxide is
# keyed 'O2S_g' by atmodeller (Hill notation), the case the wrapper must map.
_SP_INFO = {
    'H2O': ('H2O_g', {'H': 2, 'O': 1}),
    'H2': ('H2_g', {'H': 2}),
    'S2': ('S2_g', {'S': 2}),
    'SO2': ('O2S_g', {'S': 1, 'O': 2}),
    'O2': ('O2_g', {'O': 2}),
}

# Single partial pressure fed for every species, deliberately inconsistent with
# the gas masses so the p*A/g reconstruction cannot reproduce the conserving
# split (see _build_conserving_output).
_FIXED_PRESSURE_BAR = 5.0

# Each scenario hand-builds the species distribution that atmodeller's solver
# WOULD produce at the named redox regime (the solver itself is mocked, so the
# IW label documents which speciation the case represents, it is not computed
# from fO2 here; the real solver-driven fO2 sweep is covered by the integration
# test test_atmodeller_dummy_two_timesteps). Reducing keeps S in S2 and H in H2;
# oxidising moves H into H2O and S into the Hill-keyed SO2 ('O2S_g'); the middle
# case mixes both. Each species' assigned element mass and atmosphere/melt split
# set its atmodeller ``gas_mass`` / ``dissolved_mass`` so the per-element split
# must sum back to the budget.
_REGRESSION_SCENARIOS = {
    'reducing_IWm2': {
        'fO2': -2.0,
        # proteus_name: (primary_element, element_mass_assigned, atm_fraction)
        'assign': {
            'H2': ('H', 1.2e22, 0.6),
            'S2': ('S', 1.92e21, 0.6),
        },
    },
    'mid_IW0': {
        'fO2': 0.0,
        'assign': {
            'H2O': ('H', 0.5 * 1.2e22, 0.6),
            'H2': ('H', 0.5 * 1.2e22, 0.6),
            'S2': ('S', 0.4 * 1.92e21, 0.6),
            'SO2': ('S', 0.6 * 1.92e21, 0.6),
        },
    },
    'oxidising_IWp4': {
        'fO2': 4.0,
        'assign': {
            'H2O': ('H', 1.2e22, 0.6),
            'SO2': ('S', 1.92e21, 0.6),
        },
    },
}

_H_BUDGET = 1.2e22
_S_BUDGET = 1.92e21


def _make_user_constant_config(fO2_shift_IW: float):
    """MagicMock Config for the atmodeller backend under user_constant fO2."""
    config = MagicMock()
    config.outgas.module = 'atmodeller'
    config.outgas.fO2_shift_IW = fO2_shift_IW
    config.outgas.T_floor = 1200.0
    config.outgas.mass_thresh = 1e8
    config.outgas.solver_atol = 1e-8
    config.outgas.solver_rtol = 1e-5
    config.outgas.atmodeller.solver_max_steps = 100
    config.outgas.atmodeller.solver_multistart = 1
    config.outgas.atmodeller.solver_mode = 'robust'
    config.outgas.atmodeller.include_condensates = False
    for name in ('H2O', 'CO2', 'H2', 'N2', 'S2', 'CO', 'CH4'):
        setattr(config.outgas.atmodeller, f'solubility_{name}', None)
    for name in ('H2O', 'CO2', 'H2', 'CH4', 'CO'):
        setattr(config.outgas.atmodeller, f'eos_{name}', None)
    config.planet.fO2_source = 'user_constant'
    config.interior_struct.core_frac = 0.3
    return config


def _hf_row_with_HS_budget() -> dict:
    """Helpfile row seeded up to the outgas call, only H and S above threshold."""
    hf: dict = {
        'M_planet': 5.97e24,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'T_magma': 2200.0,
        'Phi_global': 1.0,
    }
    for e in element_mmw:
        hf[f'{e}_kg_total'] = 0.0
    hf['H_kg_total'] = _H_BUDGET
    hf['S_kg_total'] = _S_BUDGET
    for s in gas_list:
        for r in ('atm', 'liquid', 'solid'):
            hf[f'{s}_kg_{r}'] = 0.0
        hf[f'{s}_bar'] = 0.0
        hf[f'{s}_vmr'] = 0.0
    return hf


def _build_conserving_output(assign: dict, fixed_pressure: float = _FIXED_PRESSURE_BAR):
    """Build a fake atmodeller output that conserves the assigned element budgets.

    For each species the assigned element mass divided by that element's mass
    fraction gives the species total mass; the atmosphere/melt split sets
    ``gas_mass`` / ``dissolved_mass``. Partial pressures are deliberately a
    single fixed value, INDEPENDENT of the masses, so a regression that reverts
    to the p*A/g reconstruction (which would assign every species the same
    column mass) cannot reproduce the conserving split.
    """
    asdict: dict = {'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)}}
    quick_look: dict = {'O2_g': np.array(1.0e-6)}
    # Record the intended gas_mass per proteus species for the test's asserts.
    gas_by_species: dict = {}
    for proteus_name, (element, el_mass, atm_frac) in assign.items():
        atmod_key, stoich = _SP_INFO[proteus_name]
        sp_total = el_mass / _species_mass_frac(stoich, element)
        gas = atm_frac * sp_total
        dissolved = (1.0 - atm_frac) * sp_total
        asdict[atmod_key] = {
            'gas_mass': np.array(gas),
            'dissolved_mass': np.array(dissolved),
        }
        quick_look[atmod_key] = np.array(fixed_pressure)
        gas_by_species[proteus_name] = gas
    out = MagicMock()
    out.quick_look.return_value = quick_look
    out.total_pressure.return_value = np.array(fixed_pressure * len(quick_look))
    out.asdict.return_value = asdict
    return out, gas_by_species


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scenario', sorted(_REGRESSION_SCENARIOS), ids=lambda s: s)
def test_element_split_closes_against_budget_across_redox(scenario):
    """The per-element reservoir split closes to the conserved budget across fO2.

    Regression for two atmospheric-mass bugs in the atmodeller wrapper:

    1. ``{sp}_kg_atm`` is sourced from atmodeller's per-species ``gas_mass``,
       not the thin-atmosphere reconstruction ``p*1e5*A/g``. That
       reconstruction recovers the species' MOLE-fraction share of the column
       (``x_i * M_atm``), mis-weighting each species by ``mu_mean / mu_i``, so
       the per-element split would not close against the conserved element
       budget. The reducing case (H carried by light H2) is where the
       mis-weighting is largest.
    2. Sulfur dioxide is keyed ``'O2S_g'`` by atmodeller (Hill notation), so the
       wrapper must map ``SO2 -> 'O2S'``. With the stale ``'SO2'`` key the
       species' atmospheric mass is silently dropped and S under-counts in an
       SO2-dominated oxidising atmosphere (the IW+4 case here).

    Verifies for H and S (the constrained elements; their ``{e}_kg_total`` is
    the input budget, NOT recomputed by the wrapper under user_constant):
    - ``{e}_kg_atm + {e}_kg_liquid + {e}_kg_solid == {e}_kg_total`` to 1e-9.
    - O closure as a guard (its total IS recomputed, so closure is consistency).
    - Discrimination guard 1: the p*A/g reconstruction for an H-carrying species
      differs from the sourced ``gas_mass`` by far more than the closure
      tolerance, so a revert to p*A/g would break closure.
    - Discrimination guard 2 (oxidising/mid): ``SO2_kg_atm`` is non-zero, i.e.
      the Hill-keyed species was captured rather than dropped.
    - Every assigned species' ``{sp}_kg_atm`` equals its ``gas_mass`` (pins the
      gas/dissolved partition per species, not just the per-element total, so a
      gas<->dissolved swap on any single species is caught).
    """
    pytest.importorskip('atmodeller')  # patches atmodeller.EquilibriumModel below
    spec = _REGRESSION_SCENARIOS[scenario]
    config = _make_user_constant_config(spec['fO2'])
    hf_row = _hf_row_with_HS_budget()
    fake_out, gas_by_species = _build_conserving_output(spec['assign'])

    fake_model = MagicMock()
    fake_model.output = fake_out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    # A static-network mock would otherwise be served from a prior scenario's
    # cached model (the active element set {H, S} is identical across scenarios).
    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    # Per-element closure on the constrained elements. The equality form (tight
    # rel) discriminates a factor / exponent error in the split.
    for el, budget in (('H', _H_BUDGET), ('S', _S_BUDGET)):
        split = sum(float(hf_row[f'{el}_kg_{r}']) for r in ('atm', 'liquid', 'solid'))
        assert split == pytest.approx(budget, rel=1e-9), (
            f'{scenario}: {el} split {split:.6e} != budget {budget:.6e}'
        )

    # O closure: O_kg_total is recomputed by the wrapper from the same species
    # masses, so the split must agree with it (internal consistency guard). O is
    # present at least as the buffer O2 floor in every scenario.
    o_split = sum(float(hf_row[f'O_kg_{r}']) for r in ('atm', 'liquid', 'solid'))
    assert o_split == pytest.approx(float(hf_row['O_kg_total']), rel=1e-9)
    assert float(hf_row['O_kg_total']) > 0.0  # O-bearing species present

    # Per-species pin: every assigned species' atmospheric mass equals its
    # gas_mass, so a gas<->dissolved swap on any single species (which preserves
    # the species total and would slip past the per-element closure above) is
    # caught. This covers S2 in the reducing case, which the closure alone leaves
    # unpinned.
    for sp_name, gas_mass in gas_by_species.items():
        assert hf_row[f'{sp_name}_kg_atm'] == pytest.approx(gas_mass, rel=1e-9), (
            f'{scenario}: {sp_name}_kg_atm != sourced gas_mass'
        )

    # Discrimination 1: the sourced atmospheric mass is gas_mass, and the p*A/g
    # reconstruction would differ by >> the closure tolerance. Pick an
    # H-carrying species present in this scenario.
    h_species = next(s for s in spec['assign'] if 'H' in _SP_INFO[s][1])
    area = 4.0 * np.pi * hf_row['R_int'] ** 2
    recon = _FIXED_PRESSURE_BAR * 1e5 * area / hf_row['gravity']
    gas_mass = gas_by_species[h_species]
    assert abs(gas_mass - recon) > 0.1 * gas_mass, (
        f'{scenario}: p*A/g recon {recon:.3e} too close to gas_mass {gas_mass:.3e} '
        'to discriminate the fix'
    )

    # Discrimination 2: when S sits in SO2, its Hill-keyed atmospheric mass must
    # be captured (non-zero), not dropped by a stale 'SO2_g' lookup.
    if 'SO2' in spec['assign']:
        assert hf_row['SO2_kg_atm'] > 0.0


@pytest.mark.physics_invariant
def test_atm_mass_falls_back_to_thin_atm_recon_when_gas_mass_absent(caplog):
    """When atmodeller omits gas_mass, the wrapper falls back to p*A/g and warns.

    The primary path sources ``{sp}_kg_atm`` from ``gas_mass``; the fallback
    (kept for an atmodeller output-schema change that drops the field) must
    reconstruct the column mass as ``p*1e5*A/g`` and emit a warning so the
    degraded, mis-weighted accounting is not silent. Exercises the branch that
    the conserving-output tests never hit (they always supply gas_mass).
    """
    import logging

    pytest.importorskip('atmodeller')
    config = _make_user_constant_config(0.0)
    hf_row = _hf_row_with_HS_budget()

    # H2O present with a partial pressure but NO gas_mass field -> fallback.
    out = MagicMock()
    out.quick_look.return_value = {'H2O_g': np.array(40.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(40.0)
    out.asdict.return_value = {
        'H2O_g': {'dissolved_mass': np.array(1.0e20)},  # no 'gas_mass'
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.atmodeller'):
        with patch('atmodeller.EquilibriumModel', return_value=fake_model):
            calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    area = 4.0 * np.pi * hf_row['R_int'] ** 2
    expected = 40.0 * 1e5 * area / hf_row['gravity']  # p*1e5*A/g
    assert hf_row['H2O_kg_atm'] == pytest.approx(expected, rel=1e-9)
    # The fallback must be loud, not silent.
    assert any(
        "missing 'gas_mass'" in r.getMessage() and 'p*A/g' in r.getMessage()
        for r in caplog.records
    ), 'fallback to p*A/g did not emit the expected warning'
    # Discrimination: the reconstruction is NOT a no-op zero and NOT the dissolved
    # mass; it is the column mass from the partial pressure.
    assert hf_row['H2O_kg_atm'] > 0.0
    assert hf_row['H2O_kg_atm'] != pytest.approx(1.0e20, rel=1e-3)


@pytest.mark.physics_invariant
def test_condensed_mass_enters_condensed_reservoir_and_closes_carbon():
    """Condensed (graphite) carbon is routed to C_kg_condensed so C still closes.

    atmodeller reports condensed-phase mass separately (``element_C.
    condensed_mass``); the gas-species inventory does not carry it. Without
    its own ``C_kg_condensed`` reservoir, ``C_kg_atm + C_kg_liquid + C_kg_solid``
    would under-count the carbon budget exactly like the SO2 atmospheric drop.
    Here graphite holds part of the carbon budget; the split must still close.
    """
    pytest.importorskip('atmodeller')
    mC, mO = element_mmw['C'], element_mmw['O']
    c_frac_co2 = mC / (mC + 2 * mO)
    C_BUDGET = 5.0e21
    # Split the carbon budget: 30% in gas/dissolved CO2, 70% condensed graphite.
    co2_total = 0.3 * C_BUDGET / c_frac_co2
    co2_gas = 0.6 * co2_total
    co2_dissolved = 0.4 * co2_total
    condensed_C = 0.7 * C_BUDGET

    config = _make_user_constant_config(0.0)
    config.outgas.atmodeller.include_condensates = True
    hf_row = _hf_row_with_HS_budget()
    hf_row['H_kg_total'] = 0.0  # carbon-only so the active network is C-bearing
    hf_row['S_kg_total'] = 0.0
    hf_row['C_kg_total'] = C_BUDGET

    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {
        'CO2_g': {'gas_mass': np.array(co2_gas), 'dissolved_mass': np.array(co2_dissolved)},
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
        'element_C': {'condensed_mass': np.array(condensed_C)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    # The condensed carbon lands in its own reservoir, not the solid mantle.
    assert hf_row['C_kg_condensed'] == pytest.approx(condensed_C, rel=1e-9)
    assert hf_row['C_kg_solid'] == 0.0
    # Full closure: atmosphere + melt + solid + condensed == the carbon budget.
    c_split = sum(float(hf_row[f'C_kg_{r}']) for r in ('atm', 'liquid', 'solid', 'condensed'))
    assert c_split == pytest.approx(C_BUDGET, rel=1e-9), (
        f'C split {c_split:.6e} != budget {C_BUDGET:.6e}'
    )
    # Discrimination: dropping the condensed term (the pre-fix state) under-counts
    # by the graphite mass, i.e. the gas+liquid part alone misses 70% of carbon.
    c_gas_liquid = float(hf_row['C_kg_atm']) + float(hf_row['C_kg_liquid'])
    assert c_gas_liquid == pytest.approx(0.3 * C_BUDGET, rel=1e-6)
    assert abs(c_gas_liquid - C_BUDGET) > 0.5 * C_BUDGET


def _carbon_only_condensate_case():
    """Config and helpfile row for a carbon-only solve with condensates enabled."""
    config = _make_user_constant_config(0.0)
    config.outgas.atmodeller.include_condensates = True
    hf_row = _hf_row_with_HS_budget()
    hf_row['H_kg_total'] = 0.0
    hf_row['S_kg_total'] = 0.0
    hf_row['C_kg_total'] = 5.0e21
    return config, hf_row


def test_graphite_creation_failure_warns_and_drops_condensate(caplog):
    """A failure to build graphite is logged, and the solve runs without it.

    With ``include_condensates`` on, the run must not quietly lose graphite: the
    warning names the condensate and carries the underlying error, and the
    species network handed to atmodeller holds no condensed species.
    """
    import logging

    atmodeller = pytest.importorskip('atmodeller')
    config, hf_row = _carbon_only_condensate_case()

    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {}
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.atmodeller'):
        with (
            patch.object(
                atmodeller.ChemicalSpecies,
                'create_condensed',
                side_effect=RuntimeError('no C_cd data'),
            ),
            patch('atmodeller.EquilibriumModel', return_value=fake_model) as model_cls,
        ):
            calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    assert any(
        'Could not add condensate C_cd' in r.getMessage() and 'no C_cd data' in r.getMessage()
        for r in caplog.records
    ), 'graphite creation failure was not logged'
    network = model_cls.call_args.args[0]
    assert network.condensed_species_names == ()


def test_graphite_activity_logged_each_solve(caplog):
    """The graphite activity and condensed mass are logged at INFO when C_cd is solved for.

    The species, solve-input, result and surface-pressure summaries of the same
    solve are logged at DEBUG only.
    """
    import logging

    pytest.importorskip('atmodeller')
    config, hf_row = _carbon_only_condensate_case()

    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {
        'C_cd': {'activity': np.array(0.25), 'total_mass': np.array(3.0e-6)},
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with caplog.at_level(logging.DEBUG, logger='fwl.proteus.outgas.atmodeller'):
        with patch('atmodeller.EquilibriumModel', return_value=fake_model):
            calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    graphite_lines = [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith('Condensate C:')
    ]
    assert graphite_lines == [
        (logging.INFO, 'Condensate C: activity=0.250, condensed mass=3.00e-06 kg')
    ]
    # The per-solve species, inputs, result and surface summaries are debug-only, so
    # the condensate line is the one atmodeller record an INFO log shows each solve.
    summaries = (
        'Atmodeller species:',
        'Atmodeller solve:',
        'Atmodeller result:',
        'Atmodeller: P_surf=',
    )
    summary_levels = {
        prefix: [r.levelno for r in caplog.records if r.getMessage().startswith(prefix)]
        for prefix in summaries
    }
    assert summary_levels == {prefix: [logging.DEBUG] for prefix in summaries}
    assert hf_row['C_cd_activity'] == pytest.approx(0.25, rel=1e-12)
    assert hf_row['C_cd_kg'] == pytest.approx(3.0e-6, rel=1e-12)


def test_unavailable_condensate_values_log_as_na(caplog):
    """A non-finite activity and a missing mass log as n/a and record zero.

    Edge case: the float formats of the condensate line reject None, so without
    the guard the record cannot be formatted and logging prints a traceback.
    """
    import logging

    pytest.importorskip('atmodeller')
    config, hf_row = _carbon_only_condensate_case()

    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {
        'C_cd': {'activity': np.array(np.nan)},
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with caplog.at_level(logging.INFO, logger='fwl.proteus.outgas.atmodeller'):
        with patch('atmodeller.EquilibriumModel', return_value=fake_model):
            calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    graphite_lines = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith('Condensate C:')
    ]
    assert graphite_lines == ['Condensate C: activity=n/a, condensed mass=n/a kg']
    assert hf_row['C_cd_activity'] == 0.0
    assert hf_row['C_cd_kg'] == 0.0


def test_condensate_tables_hold_every_atmodeller_condensate_of_the_outgassing_elements():
    """include_condensates adds all of atmodeller's condensates the chemistry can form.

    A condensate can only join a solve when every element it holds has a budget,
    so the ones that can are those built from the volatile elements and noble
    gases. The list PROTEUS writes helpfile columns for must be exactly those: a
    condensate added to atmodeller's data would otherwise be left out without any
    notice, and one PROTEUS lists that atmodeller lacks could never join.
    """
    pytest.importorskip('atmodeller')
    from atmodeller import ChemicalSpecies, SpeciesNetwork

    from proteus.utils.constants import (
        condensate_conductivity,
        condensate_density,
        condensate_names,
        vol_element_list,
    )

    allowed = set(vol_element_list) | set(noble_gases)
    available = [
        s[: -len('_cd')] for s in SpeciesNetwork.available_species() if s.endswith('_cd')
    ]
    reachable = {
        f
        for f in available
        if set(ChemicalSpecies.create_condensed(f).data.elements) <= allowed
    }
    # Discrimination: atmodeller also has condensates of rock-forming elements
    # (e.g. FeO, SiO2), which the element filter must leave out.
    assert len(available) > len(reachable)
    assert reachable == set(condensate_density)
    # The condensates are the keys of condensate_density; the other tables match them
    assert set(condensate_names) == set(condensate_conductivity) == set(condensate_density)


def test_condensates_need_their_elements_and_their_data_range():
    """Only condensates whose elements have budgets and whose data cover T_magma join.

    With H and C budgets at 2200 K: graphite (data to 6000 K) joins; water is built
    from H, which has a budget, but its data stop at 600 K, so it is left out
    rather than extrapolated; sulfur and sulfuric acid need S, which has none.
    """
    pytest.importorskip('atmodeller')
    config, hf_row = _carbon_only_condensate_case()
    hf_row['H_kg_total'] = _H_BUDGET
    assert hf_row['T_magma'] == pytest.approx(2200.0, rel=1e-12)

    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {}
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model) as model_cls:
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    network = model_cls.call_args.args[0]
    assert network.condensed_species_names == ('C_cd',)
    # Discrimination: the gas network does carry H, so water was refused on its range.
    assert 'H2O_g' in [s.name for s in network.data]


@pytest.mark.parametrize('source', ['from_O_budget', 'user_constant'])
def test_no_budget_left_resets_every_condensate_column_to_zero(source):
    """With no budget above threshold every condensate column reads 0.

    Under ``from_O_budget`` no solve runs in the init stage (after it the run stops);
    under ``user_constant`` the O2-only network is solved against the buffer and carries
    no condensate. Edge case: stale
    values from an earlier solve, which must not survive the step and leak into the
    element closure.
    """
    pytest.importorskip('atmodeller')
    from proteus.utils.constants import condensate_density, vol_element_list

    config, hf_row = _carbon_only_condensate_case()
    config.planet.fO2_source = source
    hf_row['C_kg_total'] = 0.0  # every element, O included, now below threshold
    hf_row['O_kg_total'] = 0.0
    stale = [f'{c}_cd_{q}' for c in condensate_density for q in ('activity', 'kg')]
    stale += [f'{e}_kg_condensed' for e in vol_element_list]
    hf_row.update(dict.fromkeys(stale, 1.0e20))

    out = MagicMock()
    out.quick_look.return_value = {'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(1.0e-6)
    out.asdict.return_value = {'O2_g': {'gas_mass': np.array(1.0e10)}}
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model) as model_cls:
        calc_surface_pressures_atmodeller(
            {'output': '/tmp/test'}, config, hf_row, initial=source == 'from_O_budget'
        )
    _MODEL_CACHE.clear()

    assert [hf_row[k] for k in stale] == [0.0] * len(stale)
    if source == 'from_O_budget':
        assert not model_cls.called
    else:
        assert model_cls.call_args.args[0].condensed_species_names == ()


@pytest.mark.physics_invariant
def test_condensed_columns_present_and_zero_when_condensates_disabled():
    """Every volatile element has a condensed column, held at 0 without condensates.

    The helpfile always carries ``{e}_kg_condensed``. With
    ``include_condensates`` off, the wrapper writes 0 to each of them even if
    the solver output reports a condensed mass, so a stale or spurious value
    cannot enter the element closure; the carbon split then closes on
    atmosphere and melt alone.
    """
    pytest.importorskip('atmodeller')
    from proteus.utils.constants import vol_element_list
    from proteus.utils.coupler import GetHelpfileKeys

    keys = set(GetHelpfileKeys())
    assert {f'{e}_kg_condensed' for e in vol_element_list} <= keys

    config, hf_row = _carbon_only_condensate_case()
    config.outgas.atmodeller.include_condensates = False
    for e in vol_element_list:
        hf_row[f'{e}_kg_condensed'] = 1.0e20  # stale value from an earlier step

    c_frac_co2 = element_mmw['C'] / (element_mmw['C'] + 2 * element_mmw['O'])
    co2_total = hf_row['C_kg_total'] / c_frac_co2
    out = MagicMock()
    out.quick_look.return_value = {'CO2_g': np.array(20.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(20.0)
    out.asdict.return_value = {
        'CO2_g': {'gas_mass': np.array(co2_total), 'dissolved_mass': np.array(0.0)},
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
        'element_C': {'condensed_mass': np.array(4.0e21)},  # ignored without condensates
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    assert [hf_row[f'{e}_kg_condensed'] for e in vol_element_list] == [0.0] * len(
        vol_element_list
    )
    c_split = sum(float(hf_row[f'C_kg_{r}']) for r in ('atm', 'liquid', 'solid', 'condensed'))
    assert c_split == pytest.approx(hf_row['C_kg_total'], rel=1e-9)


@pytest.mark.physics_invariant
def test_mol_columns_written_across_solve_noble_and_excluded_species():
    """The ``{sp}_mol_*`` columns are populated in each of the three species branches.

    ``PROTEUS/#842``: the helpfile schema declares ``{sp}_mol_atm`` /
    ``_mol_liquid`` / ``_mol_total`` / ``_mol_solid`` for every gas species, but
    the atmodeller wrapper only ever wrote the ``_kg_*`` columns, leaving the
    mole-count columns at their zeroed default regardless of the solve. Pins
    the mole-count write in each of the three branches the species loop takes.
    ``_mol_solid`` is set to 0.0 for every species in every branch, matching
    ``_kg_solid``; this test pins that value rather than leaving it unchecked.

    * H2O is in the solve output: its mole counts are read directly from
      atmodeller's own ``gas_number`` / ``dissolved_number`` / ``total_number``,
      pinned independently of the mass values so a mass-derived mole count
      (dividing by a molar mass) would not accidentally satisfy this test.
    * He is an inactive noble gas absent from the solve output: its
      atmospheric and dissolved moles are zero, and its total moles are
      recovered from the escape-owned ``He_kg_total`` budget via the element
      molar mass (the species and the element are the same monatomic entity).
    * NH3 is a reactive species outside the solve: its atmosphere mass and every
      mole column are 0, as CALLIOPE reports them.
    """
    pytest.importorskip('atmodeller')
    config = _make_user_constant_config(0.0)
    hf_row = _hf_row_with_HS_budget()

    he_kg_total = 1.0e19
    nh3_kg_atm = 3.0e18
    hf_row['He_kg_total'] = he_kg_total
    hf_row['NH3_kg_atm'] = nh3_kg_atm

    h2o_total_mass, h2o_dissolved_mass, h2o_gas_mass = 5.0e20, 1.0e20, 4.0e20
    h2o_total_mol, h2o_dissolved_mol, h2o_gas_mol = 2.7e22, 5.0e21, 2.0e22

    out = MagicMock()
    out.quick_look.return_value = {
        'H2O_g': np.array(40.0),
        'O2_g': np.array(1.0e-6),
    }
    out.total_pressure.return_value = np.array(40.0)
    out.asdict.return_value = {
        'H2O_g': {
            'gas_mass': np.array(h2o_gas_mass),
            'dissolved_mass': np.array(h2o_dissolved_mass),
            'total_mass': np.array(h2o_total_mass),
            'gas_number': np.array(h2o_gas_mol),
            'dissolved_number': np.array(h2o_dissolved_mol),
            'total_number': np.array(h2o_total_mol),
        },
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    # H2O: in-solve species, mole counts read directly from atmodeller's own
    # gas_number / dissolved_number / total_number, independent of the kg split.
    assert hf_row['H2O_mol_liquid'] == pytest.approx(h2o_dissolved_mol, rel=1e-9)
    assert hf_row['H2O_mol_atm'] == pytest.approx(h2o_gas_mol, rel=1e-9)
    assert hf_row['H2O_mol_total'] == pytest.approx(h2o_total_mol, rel=1e-9)
    assert hf_row['H2O_mol_solid'] == 0.0

    # He: inactive noble gas absent from the solve output. Atmospheric and
    # dissolved moles are zero; total moles come from the escape-owned kg
    # budget via the element molar mass.
    assert hf_row['He_mol_liquid'] == 0.0
    assert hf_row['He_mol_atm'] == 0.0
    assert hf_row['He_mol_total'] == pytest.approx(he_kg_total / eval_gas_mmw('He'), rel=1e-9)
    assert hf_row['He_mol_solid'] == 0.0

    # NH3: a reactive species outside the solve reports 0 atmosphere mass and 0 in
    # every mole column, as CALLIOPE does.
    assert hf_row['NH3_kg_atm'] == 0.0
    for col in ('liquid', 'atm', 'total', 'solid'):
        assert hf_row[f'NH3_mol_{col}'] == 0.0


@pytest.mark.physics_invariant
def test_mol_columns_derived_from_kg_when_solve_omits_mole_count():
    """An in-solve species with a mass output but no mole count falls back to kg.

    ``PROTEUS/#842`` follow-up: the in-solve branch reads mole counts directly
    from atmodeller's own ``gas_number`` / ``dissolved_number`` / ``total_number``
    output. If a future atmodeller version reports ``total_mass`` for a species
    without also reporting ``total_number``, the mole columns must still be
    populated, matching the fallback convention already used by the noble-gas
    and excluded-species branches: divide the kg values just written by the
    species' own molar mass.
    """
    pytest.importorskip('atmodeller')
    config = _make_user_constant_config(0.0)
    hf_row = _hf_row_with_HS_budget()

    co2_total_mass, co2_dissolved_mass, co2_gas_mass = 6.0e20, 2.0e20, 4.0e20
    hf_row['C_kg_total'] = co2_total_mass * element_mmw['C'] / eval_gas_mmw('CO2')

    out = MagicMock()
    out.quick_look.return_value = {
        'H2O_g': np.array(40.0),
        'O2_g': np.array(1.0e-6),
    }
    out.total_pressure.return_value = np.array(40.0)
    out.asdict.return_value = {
        'CO2_g': {
            'gas_mass': np.array(co2_gas_mass),
            'dissolved_mass': np.array(co2_dissolved_mass),
            'total_mass': np.array(co2_total_mass),
        },
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    co2_mmw = eval_gas_mmw('CO2')
    assert hf_row['CO2_kg_liquid'] == pytest.approx(co2_dissolved_mass, rel=1e-9)
    assert hf_row['CO2_kg_atm'] == pytest.approx(co2_gas_mass, rel=1e-9)
    assert hf_row['CO2_kg_total'] == pytest.approx(co2_total_mass, rel=1e-9)
    assert hf_row['CO2_mol_liquid'] == pytest.approx(co2_dissolved_mass / co2_mmw, rel=1e-9)
    assert hf_row['CO2_mol_atm'] == pytest.approx(co2_gas_mass / co2_mmw, rel=1e-9)
    assert hf_row['CO2_mol_total'] == pytest.approx(co2_total_mass / co2_mmw, rel=1e-9)
    assert hf_row['CO2_mol_solid'] == 0.0


_CALLIOPE_SPECIES_FIELDS = ('bar', 'vmr', 'kg_atm', 'kg_liquid', 'kg_solid', 'kg_total',
                            'mol_atm', 'mol_liquid', 'mol_solid', 'mol_total')  # fmt: skip


@pytest.mark.physics_invariant
@pytest.mark.parametrize('with_output', [('H2O', 'S2'), ('S2',), ('H2O',)])
def test_a_species_that_leaves_the_solve_reports_zero_in_every_field(with_output):
    """Every species carried from an earlier call without output from this solve (N2 and
    NH3 with N now below mass_thresh, and each species with no output entry, H2O and S2
    included in turn) reports 0 in every field CALLIOPE zero-initialises, except that a
    noble gas keeps its kg_total with the matching mol_total; the N atmosphere mass is 0,
    the mixing ratios sum to 1 and the partial pressures to P_surf."""
    pytest.importorskip('atmodeller')
    config = _make_user_constant_config(0.0)
    hf_row = _hf_row_with_HS_budget()
    carried = [s for s in vol_list + noble_gases if s not in with_output + ('O2',)]
    for k, sp in enumerate(carried):
        hf_row.update({f'{sp}_{f}': 1.0e10 * (10 * k + i + 1)
                       for i, f in enumerate(_CALLIOPE_SPECIES_FIELDS)})  # fmt: skip
    hf_row['N_kg_atm'] = 8.8e15
    noble_kg = {g: hf_row[f'{g}_kg_total'] for g in noble_gases}
    assign = {'H2O': ('H', _H_BUDGET, 0.5), 'S2': ('S', _S_BUDGET, 0.5)}
    out, _ = _build_conserving_output({sp: assign[sp] for sp in with_output})
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    [(solved, *_)] = _MODEL_CACHE
    _MODEL_CACHE.clear()

    assert 'H2O_g' in solved and not {'N2_g', 'H3N_g'} & set(solved)
    stale = {
        f'{sp}_{f}': hf_row[f'{sp}_{f}']
        for sp in carried
        for f in _CALLIOPE_SPECIES_FIELDS
        if not (sp in noble_gases and f in ('kg_total', 'mol_total'))
    }
    assert stale == dict.fromkeys(stale, 0.0)
    assert {g: hf_row[f'{g}_kg_total'] for g in noble_gases} == noble_kg
    mol = {g: hf_row[f'{g}_mol_total'] for g in noble_gases}
    assert mol == pytest.approx(
        {g: noble_kg[g] / eval_gas_mmw(g) for g in noble_gases}, rel=1e-12
    )
    assert hf_row['N_kg_atm'] == 0.0
    assert sum(hf_row[f'{s}_vmr'] for s in gas_list) == pytest.approx(1.0, rel=1e-12)
    assert sum(hf_row[f'{s}_bar'] for s in gas_list) == pytest.approx(
        hf_row['P_surf'], rel=1e-12
    )


@pytest.mark.physics_invariant
def test_noble_gas_without_total_mass_reports_zero_atmosphere():
    """A noble gas in quick_look with no output entry ends with 0 in its pressure,
    mixing ratio, atmosphere, melt and solid columns, not the quick_look values, keeps
    its escape-owned kg_total and derives mol_total from it."""
    pytest.importorskip('atmodeller')
    config = _make_user_constant_config(0.0)
    hf_row = _hf_row_with_HS_budget()
    he_kg_total = 1.0e19
    hf_row['He_kg_total'] = he_kg_total
    seeded = ('kg_liquid', 'kg_solid', 'mol_atm', 'mol_liquid', 'mol_solid')
    hf_row.update({f'He_{f}': 1.0e10 for f in seeded})

    out = MagicMock()
    out.quick_look.return_value = {
        'H2O_g': np.array(40.0),
        'He_g': np.array(10.0),
        'O2_g': np.array(1.0e-6),
    }
    out.total_pressure.return_value = np.array(50.0)
    out.asdict.return_value = {
        'H2O_g': {
            'gas_mass': np.array(4.0e20),
            'dissolved_mass': np.array(1.0e20),
            'total_mass': np.array(5.0e20),
        },
        'O2_g': {'log10dIW_1_bar': np.array(-0.1), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    with patch('atmodeller.EquilibriumModel', return_value=fake_model):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    zeroed = ('bar', 'vmr', 'kg_atm', *seeded)
    assert {f: hf_row[f'He_{f}'] for f in zeroed} == dict.fromkeys(zeroed, 0.0)
    assert hf_row['He_kg_total'] == he_kg_total
    assert hf_row['He_mol_total'] == pytest.approx(he_kg_total / eval_gas_mmw('He'), rel=1e-12)


def _solve_with_solver_status(status, hf_row: dict) -> None:
    """Run the wrapper on the reducing scenario, with ``status`` as atmodeller's
    solver status (``None`` leaves it out of the output)."""
    pytest.importorskip('atmodeller')  # patches atmodeller.EquilibriumModel below
    config = _make_user_constant_config(-2.0)
    fake_out, _ = _build_conserving_output(_REGRESSION_SCENARIOS['reducing_IWm2']['assign'])
    if status is not None:
        fake_out.asdict.return_value['solver'] = {'status': np.array(status)}
    fake_model = MagicMock()
    fake_model.output = fake_out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    try:
        with patch('atmodeller.EquilibriumModel', return_value=fake_model):
            calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    finally:
        _MODEL_CACHE.clear()


def test_a_solve_that_did_not_converge_raises_and_writes_nothing():
    """An atmodeller release that does not raise on its own keeps the start guess as
    the output when no attempt converges, with solver status False. The wrapper
    refuses it, naming the attempt budget, before any of it reaches the row."""
    hf_row = _hf_row_with_HS_budget()
    before = dict(hf_row)
    with pytest.raises(RuntimeError, match=r'did not converge.*solver_multistart = 1 '):
        _solve_with_solver_status([False], hf_row)
    assert hf_row == before

    # Discrimination: the same output with status True is written to the row.
    _solve_with_solver_status([True], hf_row)
    assert hf_row['H2_kg_atm'] > 0.0


def test_a_solve_without_a_solver_status_warns_and_is_written(caplog):
    """Edge case: an output without the solver status cannot be checked. The solve is
    still written, and a warning says its convergence was not checked."""
    import logging

    hf_row = _hf_row_with_HS_budget()
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.atmodeller'):
        _solve_with_solver_status(None, hf_row)
    assert any('convergence not checked' in r.getMessage() for r in caplog.records)
    assert hf_row['H2_kg_atm'] > 0.0


@pytest.mark.unit
def test_mantle_redox_offset_sets_the_atmodeller_fugacity_constraint():
    """Under from_mantle_redox the O2 fugacity constraint is the IW buffer
    shifted by the tracked melt-redox offset, not the configured one."""
    pytest.importorskip('atmodeller')
    import atmodeller.thermodata

    config = _make_user_constant_config(-2.5)
    config.planet.fO2_source = 'from_mantle_redox'
    hf_row = _hf_row_with_HS_budget()
    hf_row['fO2_shift_IW_mantle'] = 1.7

    out = MagicMock()
    out.quick_look.return_value = {'H2O_g': np.array(40.0), 'O2_g': np.array(1.0e-6)}
    out.total_pressure.return_value = np.array(40.0)
    out.asdict.return_value = {
        'H2O_g': {'dissolved_mass': np.array(1.0e20), 'gas_mass': np.array(1.0e18)},
        'O2_g': {'log10dIW_1_bar': np.array(1.7), 'gas_mass': np.array(1.0e10)},
    }
    fake_model = MagicMock()
    fake_model.output = out

    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    real_buffer = atmodeller.thermodata.IronWustiteBuffer
    with (
        patch('atmodeller.EquilibriumModel', return_value=fake_model),
        patch('atmodeller.thermodata.IronWustiteBuffer', side_effect=real_buffer) as buffer,
    ):
        calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)
    _MODEL_CACHE.clear()

    shifts = [c.args[0] for c in buffer.call_args_list]
    assert shifts and all(s == pytest.approx(1.7) for s in shifts)
