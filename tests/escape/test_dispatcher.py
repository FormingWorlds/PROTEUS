"""Unit tests for ``proteus.escape.dispatcher``, the coupling to the ZEPHYRUS dispatcher.

The dispatcher itself is validated in ZEPHYRUS; these tests check what PROTEUS
adds around it: the unit conversion of the settings, the atmosphere column it
is given, the helpfile record of its verdict, and the hysteresis memory that
record carries from one step to the next.

Invariants checked: the per-element rates sum to the bulk rate; the rate of a
state the dispatcher labels energy-limited equals the energy-limited formula
at the photospheric radius; pressures reach ZEPHYRUS in Pa.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.config._escape import Escape, Zephyrus
from proteus.escape.dispatcher import (
    PROFILE_ISOTHERMAL,
    PROFILE_KEPT,
    PROFILE_SOLVE,
    REGIME_CODES,
    dispatch_settings,
    escape_inputs,
    escape_profile,
    mass_ratio,
    run_dispatcher,
    store_result,
)
from proteus.utils.constants import M_sun, element_list, gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

M_EARTH = 5.972e24  # kg
R_EARTH = 6.371e6  # m
AU = 1.495978707e11  # m


def _config(sulfur_vapour=False, **zephyrus):
    """Config stub carrying the escape block, the star mass and the profile top."""
    return SimpleNamespace(
        escape=Escape(module='zephyrus', zephyrus=Zephyrus(**zephyrus)),
        star=SimpleNamespace(mass=1.0),
        outgas=SimpleNamespace(sulfur_vapour=sulfur_vapour, T_floor=700.0),
        atmos_clim=SimpleNamespace(module='agni', p_top=1e-10),
    )


def _row(F_xuv=10.0, T_eqm=800.0):
    """Helpfile row of a 5 Earth-mass, 1.5 Earth-radius H2-He planet at 0.1 au."""
    row = {f'{g}_vmr': 0.0 for g in gas_list}
    row.update({f'{e}_kg_atm': 0.0 for e in element_list})
    row.update(
        {
            'M_planet': 5.0 * M_EARTH,
            'R_int': 1.5 * R_EARTH,
            'semimajorax': 0.1 * AU,
            'eccentricity': 0.0,
            'T_eqm': T_eqm,
            'F_xuv': F_xuv,
            'F_ins': 1.0e5,
            'F_int': 1.0,
            'age_star': 1.0e8,
            'P_surf': 100.0,
            'H2_vmr': 0.83,
            'He_vmr': 0.17,
            'H_kg_atm': 1.0e21,
            'He_kg_atm': 3.0e20,
            'R_xuv': 0.0,
            'p_xuv': 0.0,
        }
    )
    return row


def _atmos(row, current=True):
    """Atmosphere state holding an isothermal H2-He column at the row's T_eqm."""
    from zephyrus.profiles import isothermal_profile

    prof = isothermal_profile(
        row['M_planet'],
        row['R_int'],
        row['T_eqm'],
        {'H2': 0.83, 'He': 0.17},
        row['P_surf'] * 1e5,
        1e-5,
        n_levels=150,
    )
    column = {'p': prof.p, 'r': prof.r, 'T': prof.T, 'vmr': prof.vmr}
    return SimpleNamespace(escape_profile=column, escape_profile_current=current)


def test_settings_reach_zephyrus_in_pa_with_the_tidal_default_resolved():
    """Pressures are configured in bar and passed in Pa; an unset tidal flag is on.

    ``P_photo`` = 0.02 bar is 2000 Pa and ``Pxuv`` = 5e-5 bar is 5 Pa. Passing
    the bar value unconverted would put the photosphere at 0.02 Pa, five
    decades too high, which is the mistake this guards against.
    """
    st = dispatch_settings(Zephyrus())
    assert st.P_photo == pytest.approx(2000.0, rel=1e-12)
    assert st.P_base_fixed == pytest.approx(5.0, rel=1e-12)
    assert st.tidal is True
    assert abs(st.P_photo - 0.02) > 1e3
    assert st.T_anchor_decades == pytest.approx(3.0, rel=1e-15)
    st_el = dispatch_settings(Zephyrus(scheme='el', P_photo=0.1, tidal=False, T_exo=1500.0))
    assert st_el.P_photo == pytest.approx(1.0e4, rel=1e-12)
    assert st_el.tidal is False
    assert st_el.T_exo_value == pytest.approx(1500.0, rel=1e-12)


def test_regime_codes_cover_every_zephyrus_label_once():
    """Every label ZEPHYRUS can return has one nonzero helpfile code.

    Zero is the code of a row the dispatcher did not set, so a label that
    mapped to zero would read back as no previous branch and silently drop the
    hysteresis memory.
    """
    from zephyrus.dispatcher import REGIME_LABELS

    assert set(REGIME_CODES) == set(REGIME_LABELS)
    codes = list(REGIME_CODES.values())
    assert len(set(codes)) == len(codes)
    assert min(codes) >= 1


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_energy_limited_state_matches_the_energy_limited_formula(validation_plot):
    """A state the dispatcher labels energy-limited escapes at the energy-limited rate.

    Physical scenario: a 5 Earth-mass, 1.5 Earth-radius planet with an
    isothermal 800 K H2-He envelope at 0.1 au, with the photon and
    recombination limits off so that the wind rate is the energy-limited one.
    Reference: the released ``zephyrus.escape.EL_escape`` with ``scaling = 2``,
    epsilon pi R_xuv^2 F_xuv R_p / (G M_p), at the radius of the 0.02 bar
    level of the column (Erkaev et al. 2007, without the tidal factor). The
    per-element rates must sum to the bulk rate, and the rate must scale
    linearly with the XUV flux. Discrimination: the R_xuv^3 form, which uses
    the XUV radius in place of R_p, sits above it by R_xuv / R_p.
    """
    from zephyrus.escape import EL_escape

    config = _config(photon_limit=False, recombination_limit=False, tidal=False)
    fluxes = np.array([1.0, 10.0, 100.0])
    rates, refs, wrong = [], [], []
    for F in fluxes:
        row = _row(F_xuv=F)
        atmos = _atmos(row)
        mdot = run_dispatcher(config, row, atmos_o=atmos, dt=1.0e3)
        col = atmos.escape_profile
        r_xuv = np.interp(np.log(2000.0), np.log(col['p'][::-1]), col['r'][::-1])
        ref = EL_escape(False, row['semimajorax'], 0.0, row['M_planet'], M_sun, 0.1,
                        row['R_int'], r_xuv, F, scaling=2)  # fmt: skip
        assert row['esc_regime'] == REGIME_CODES['hydrodynamic:EL']
        assert mdot == pytest.approx(ref, rel=1e-12)
        assert row['esc_rate_total'] == pytest.approx(mdot, rel=1e-15)
        total = sum(row[f'esc_rate_{e}'] for e in element_list)
        assert total == pytest.approx(mdot, rel=1e-12)
        assert row['esc_rate_H'] > row['esc_rate_He'] > 0.0
        rates.append(mdot)
        refs.append(ref)
        wrong.append(ref * r_xuv / row['R_int'])
    assert rates[2] / rates[0] == pytest.approx(100.0, rel=1e-9)
    assert all(abs(w / r - 1.0) > 0.05 for w, r in zip(wrong, refs))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog(fluxes, refs, '-', label=r'$\epsilon \pi R_\mathrm{xuv}^2 F R_p / (G M_p)$')
        ax.loglog(fluxes, wrong, '--', label=r'$R_\mathrm{xuv}^3$ form')
        ax.loglog(fluxes, rates, 'o', label='Dispatcher through PROTEUS')
        ax.set_xlabel(r'XUV flux $F_\mathrm{xuv}$ [W m$^{-2}$]')
        ax.set_ylabel(r'Escape rate [kg s$^{-1}$]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'escape_dispatcher_energy_limited')


@pytest.mark.physics_invariant
def test_without_a_solved_column_escape_reads_an_isothermal_one():
    """With no converged climate column, an isothermal one at T_eqm stands in.

    The column starts at the surface pressure and stops at ``p_top`` or where
    the gas becomes unbound, whichever comes first; its temperature is T_eqm
    throughout and pressure falls while radius rises.
    """
    row = _row()
    profile, source = escape_profile(_config(), row, None)
    assert source == PROFILE_ISOTHERMAL
    assert profile.p[0] == pytest.approx(row['P_surf'] * 1e5, rel=1e-12)
    assert profile.r[0] == pytest.approx(row['R_int'], rel=1e-12)
    np.testing.assert_allclose(profile.T, row['T_eqm'], rtol=1e-12)
    assert np.all(np.diff(profile.p) < 0.0)
    assert np.all(np.diff(profile.r) > 0.0)
    # Mean particle mass of 83 % H2 and 17 % He, about 2.36 amu.
    assert profile.mmw[0] == pytest.approx(2.36 * 1.6605e-27, rel=5e-3)

    empty = {k: (0.0 if k.endswith('_vmr') else v) for k, v in row.items()}
    assert escape_profile(_config(), empty, None)[0] is None
    thin = dict(row, P_surf=1e-12)  # below the 1e-10 bar top
    assert escape_profile(_config(), thin, None)[0] is None
    at_top = dict(row, P_surf=1e-10)  # at the top: no column either
    assert escape_profile(_config(), at_top, None)[0] is None
    above = escape_profile(_config(), dict(row, P_surf=1.1e-10), None)[0]
    assert above.p[0] == pytest.approx(1.1e-5, rel=1e-12)


def test_column_source_is_recorded():
    """A column kept from an earlier solve is read, and recorded as such.

    The record lets a reader see from the helpfile alone which escape rates
    rest on a column the latest climate solve did not confirm.
    """
    row = _row()
    _, fresh = escape_profile(_config(), row, _atmos(row, current=True))
    _, kept = escape_profile(_config(), row, _atmos(row, current=False))
    assert (fresh, kept) == (PROFILE_SOLVE, PROFILE_KEPT)
    # The helpfile codes are part of the output record; 0 means not set.
    assert (PROFILE_SOLVE, PROFILE_KEPT, PROFILE_ISOTHERMAL) == (1, 2, 3)

    run_dispatcher(_config(), row, atmos_o=_atmos(row, current=True), dt=1.0)
    assert row['esc_profile_source'] == pytest.approx(1.0, rel=0.0, abs=0.0)

    run_dispatcher(_config(), row, atmos_o=_atmos(row, current=False), dt=1.0)
    assert row['esc_profile_source'] == PROFILE_KEPT


def test_the_rate_branch_is_remembered_for_the_next_step():
    """The branch that set the rate is read back as the next step's hysteresis memory.

    A row the dispatcher has not set (code zero, as on the first step or on
    resume from an older helpfile) gives no memory, so the switch is sharp.
    """
    config = _config()
    row = _row()
    atmos = _atmos(row)
    first = escape_inputs(config, row, escape_profile(config, row, atmos)[0], 1.0)
    assert first.prev_regime is None

    run_dispatcher(config, row, atmos_o=atmos, dt=1.0)
    code = row['esc_rate_branch']
    label = {v: k for k, v in REGIME_CODES.items()}[int(code)]
    second = escape_inputs(config, row, escape_profile(config, row, atmos)[0], 1.0)
    assert second.prev_regime == label
    assert second.dt == pytest.approx(1.0 * 365.25 * 86400.0, rel=1e-12)


def test_a_rate_for_an_untracked_element_is_refused():
    """An element PROTEUS does not track has no inventory to debit, so it fails loudly.

    Dropping it would let the per-element rates fall short of the bulk rate
    without a trace. The row is left as it was.
    """
    result = SimpleNamespace(
        regime='hydrostatic',
        rate_branch='hydrostatic',
        mdot=2.0,
        per_species={'H': 1.0, 'Xx': 1.0},
        flags={},
        diagnostics={},
    )
    row = {'esc_rate_total': 0.0}
    with pytest.raises(ValueError, match='untracked elements') as err:
        store_result(row, result, PROFILE_SOLVE)
    assert "'Xx'" in str(err.value)
    assert "'H'" not in str(err.value)
    assert row == {'esc_rate_total': 0.0}


def test_diagnostics_the_dispatcher_did_not_evaluate_read_as_minus_one():
    """A missing or infinite diagnostic is written as -1, never as inf or nan.

    An infinite sonic-point Knudsen number (no wind evaluated) would otherwise
    reach the helpfile, where it breaks plots and comparisons.
    """
    result = SimpleNamespace(
        regime='boiloff',
        rate_branch='boiloff',
        mdot=5.0,
        per_species={'H': 5.0},
        flags={},
        diagnostics={
            'knudsen': {'kn_sc': float('inf')},
            'base_level': {'p_Pa': 1e-4, 'r_m': 2.0e7, 'clamp_decades': None},
        },
    )
    row = {'R_xuv': 0.0, 'p_xuv': 0.0}
    store_result(row, result, PROFILE_SOLVE)
    assert row['esc_kn_sonic'] == pytest.approx(-1.0)
    assert row['esc_T_exo'] == pytest.approx(-1.0)
    assert row['esc_base_clamp_dex'] == pytest.approx(0.0)
    assert row['p_xuv'] == pytest.approx(1e-9, rel=1e-12)
    assert row['R_xuv'] == pytest.approx(2.0e7, rel=1e-12)
    assert row['esc_regime'] == REGIME_CODES['boiloff']


def test_every_setting_reaches_zephyrus_with_its_own_value():
    """Each dispatcher setting is passed under its own name, with pressures in Pa.

    Every field takes a value distinct from its default and from the other
    fields of its type, so a swapped or hard-coded field fails.
    """
    z = Zephyrus(
        base_method='fixed_pressure',
        base_out_of_range='extend',
        P_photo=0.05,
        Pxuv=2e-4,
        kn_crit=0.7,
        kn_hysteresis=2.5,
        gate='plasma',
        efficiency=0.23,
        efficiency_mode='caldiroli',
        T_exo_mode='thermostat',
        T_exo=1234.0,
        cool_atomic=False,
        cool_co2_band=True,
        cool_o_finestructure=False,
        cool_recombination=True,
        fractionate=False,
        tidal=False,
        photon_limit=False,
        recombination_limit=True,
        nozzle_temperature='wind',
        residual_mode='luminosity_capped',
        lambda_crit=17.0,
        kzz=55.0,
        hydrostatic_levels_min=50,
        hydrostatic_levels_max=900,
        hydrostatic_rtol=0.03,
        T_anchor_decades=1.5,
    )
    st = dispatch_settings(z)
    expected = dict(
        base_method='fixed_pressure',
        base_out_of_range='extend',
        gate='plasma',
        efficiency_mode='caldiroli',
        T_exo_mode='thermostat',
        cool_atomic=False,
        cool_co2_band=True,
        cool_o_finestructure=False,
        cool_recombination=True,
        fractionate=False,
        tidal=False,
        photon_limit=False,
        recombination_limit=True,
        nozzle_temperature='wind',
        residual_mode='luminosity_capped',
        hydrostatic_levels_min=50,
        hydrostatic_levels_max=900,
    )
    for name, value in expected.items():
        assert getattr(st, name) == value, name
    floats = dict(
        P_photo=5000.0,
        P_base_fixed=20.0,
        kn_crit=0.7,
        kn_hysteresis=2.5,
        efficiency=0.23,
        T_exo_value=1234.0,
        lambda_crit=17.0,
        kzz=55.0,
        hydrostatic_rtol=0.03,
        T_anchor_decades=1.5,
    )
    for name, value in floats.items():
        assert getattr(st, name) == pytest.approx(value, rel=1e-12), name


def test_inputs_carry_the_planet_in_si():
    """The dispatcher inputs are the row's state in SI, with the fluxes floored.

    The stellar mass arrives in kg, the age and step in seconds, the
    bolometric flux from F_ins, the negative interior flux and a zero
    instellation at the floor, the eccentricity and opacity as given, and the
    reservoirs without the elements the atmosphere does not hold.
    """
    from proteus.escape.dispatcher import F_FLOOR

    config = _config(kappa_photo=3e-3)
    row = dict(_row(), eccentricity=0.2, F_int=-4.0, F_ins=0.0, age_star=2.0e8)
    profile, _source = escape_profile(config, row, _atmos(row))
    inp = escape_inputs(config, row, profile, 10.0)
    assert inp.M_star == pytest.approx(M_sun, rel=1e-12)
    assert inp.age == pytest.approx(2.0e8 * 365.25 * 86400.0, rel=1e-12)
    assert inp.dt == pytest.approx(10.0 * 365.25 * 86400.0, rel=1e-12)
    assert inp.F_bol == pytest.approx(F_FLOOR, rel=1e-12)
    assert inp.F_int == pytest.approx(F_FLOOR, rel=1e-12)
    assert inp.F_xuv == pytest.approx(10.0, rel=1e-12)
    assert inp.e == pytest.approx(0.2, rel=1e-12)
    assert inp.kappa_photo == pytest.approx(3e-3, rel=1e-12)
    assert set(inp.reservoirs) == {'H', 'He'}
    assert inp.reservoirs['H'] == pytest.approx(1.0e21, rel=1e-12)
    assert inp.M_p == pytest.approx(5.0 * M_EARTH, rel=1e-12)
    assert inp.R_p == pytest.approx(1.5 * R_EARTH, rel=1e-12)


@pytest.mark.physics_invariant
def test_argon_and_neon_cross_to_zephyrus_atom_for_atom():
    """Argon and neon keep their number of atoms across the two mass conventions.

    ZEPHYRUS weighs argon and neon as 36Ar and 20Ne (35.968 and 19.992 amu),
    PROTEUS at the standard weights (39.95 and 20.1797). A reservoir of one
    mole of each enters ZEPHYRUS as one mole. A hydrostatic rate of one mole
    per second returns as one mole per second, so the bulk rate grows by the
    mass difference. A wind keeps its bulk rate, which an energy budget set,
    and only the split between the elements follows the atom counts.
    Discrimination: passing the kilograms through unchanged would move argon by
    11 percent and neon by 0.9 percent.
    """
    from zephyrus.composition import ELEMENT_AMU

    from proteus.utils.constants import element_mmw

    config = _config()
    row = dict(_row(), Ar_kg_atm=element_mmw['Ar'], Ne_kg_atm=element_mmw['Ne'])
    inp = escape_inputs(config, row, escape_profile(config, row, _atmos(row))[0], 1.0)
    assert inp.reservoirs['Ar'] == pytest.approx(ELEMENT_AMU['Ar'] * 1e-3, rel=1e-12)
    assert inp.reservoirs['Ne'] == pytest.approx(ELEMENT_AMU['Ne'] * 1e-3, rel=1e-12)

    per_mole = {e: ELEMENT_AMU[e] * 1e-3 for e in ('Ar', 'Ne', 'H')}
    result = SimpleNamespace(
        regime='hydrostatic',
        rate_branch='hydrostatic',
        mdot=sum(per_mole.values()),
        per_species=per_mole,
        flags={},
        diagnostics={},
    )
    out = {}
    store_result(out, result, PROFILE_SOLVE)
    for e in ('Ar', 'Ne', 'H'):
        assert out[f'esc_rate_{e}'] == pytest.approx(element_mmw[e], rel=1e-12), e
    assert out['esc_rate_total'] == pytest.approx(
        sum(element_mmw[e] for e in per_mole), rel=1e-12
    )
    assert mass_ratio('Ar') == pytest.approx(1.1107, rel=1e-4)
    assert mass_ratio('Ne') == pytest.approx(1.0094, rel=1e-4)

    wind = SimpleNamespace(**{**vars(result), 'regime': 'hydrodynamic:EL'})
    wind.rate_branch = 'hydrodynamic:EL'
    out = {}
    store_result(out, wind, PROFILE_SOLVE)
    assert out['esc_rate_total'] == pytest.approx(wind.mdot, rel=1e-12)
    assert sum(out[f'esc_rate_{e}'] for e in per_mole) == pytest.approx(wind.mdot, rel=1e-12)
    assert out['esc_rate_Ar'] / out['esc_rate_H'] == pytest.approx(
        element_mmw['Ar'] / element_mmw['H'], rel=1e-12
    )


@pytest.mark.physics_invariant
def test_tidal_eccentric_state_matches_the_tidal_energy_limited_formula():
    """With the tidal factor on an eccentric orbit, the rate is the tidal energy-limited one.

    Physical scenario: the energy-limited state of the reference test at
    e = 0.3, where the Hill radius at periapsis is about 27 planetary radii and
    the Erkaev tidal factor lowers the barrier by about 6%. The reference is
    ``EL_escape`` with the tidal factor. The stellar mass enters through the
    Hill radius, so a mass passed in solar masses instead of kg would put the
    factor at 1 and miss by about 6%.
    """
    from zephyrus.escape import EL_escape

    config = _config(photon_limit=False, recombination_limit=False, tidal=True)
    row = dict(_row(F_xuv=10.0), eccentricity=0.3)
    atmos = _atmos(row)
    mdot = run_dispatcher(config, row, atmos_o=atmos, dt=1.0e3)
    col = atmos.escape_profile
    r_xuv = np.interp(np.log(2000.0), np.log(col['p'][::-1]), col['r'][::-1])
    tidal = EL_escape(True, row['semimajorax'], 0.3, row['M_planet'], M_sun, 0.1,
                      row['R_int'], r_xuv, 10.0, scaling=2)  # fmt: skip
    plain = EL_escape(False, row['semimajorax'], 0.3, row['M_planet'], M_sun, 0.1,
                      row['R_int'], r_xuv, 10.0, scaling=2)  # fmt: skip
    assert row['esc_regime'] == REGIME_CODES['hydrodynamic:EL']
    assert mdot == pytest.approx(tidal, rel=1e-9)
    assert tidal / plain > 1.03


def test_a_renamed_state_records_its_rate_branch_and_every_diagnostic():
    """The row keeps the branch that set the rate apart from the label, with each diagnostic.

    A wind relabeled as Roche-lobe overflow keeps hydrodynamic:EL as its rate
    branch, which is the hysteresis memory of the next step. Each diagnostic
    takes a distinct value, so a crossed key fails.
    """
    result = SimpleNamespace(
        regime='roche_overflow',
        rate_branch='hydrodynamic:EL',
        mdot=7.0,
        per_species={'H': 4.0, 'O': 3.0},
        flags={},
        diagnostics={
            'knudsen': {'kn_sc': 0.11},
            'lambda_gate': 23.0,
            'hydrostatic': {
                'T_exo': 1100.0,
                'T_esc_neutral': 5300.0,
                'T_esc_plasma': 2650.0,
                'f_plus_exo': 0.004,
            },
            'hydrodynamic': {'efficiency': 0.23, 'T_wind': 8800.0},
            'base_level': {'p_Pa': 2.0e-4, 'r_m': 9.0e6, 'clamp_decades': 0.7},
        },
    )
    row = {}
    store_result(row, result, PROFILE_KEPT)
    assert row['esc_regime'] == REGIME_CODES['roche_overflow']
    assert row['esc_rate_branch'] == REGIME_CODES['hydrodynamic:EL']
    got = {k: row[k] for k in ('esc_kn_sonic', 'esc_lambda', 'esc_T_exo', 'esc_T_esc_neutral',
                               'esc_T_esc_plasma', 'esc_f_ion_exo', 'esc_base_clamp_dex',
                               'esc_efficiency', 'esc_T_wind')}  # fmt: skip
    want = dict(esc_kn_sonic=0.11, esc_lambda=23.0, esc_T_exo=1100.0, esc_T_esc_neutral=5300.0,
                esc_T_esc_plasma=2650.0, esc_f_ion_exo=0.004, esc_base_clamp_dex=0.7,
                esc_efficiency=0.23, esc_T_wind=8800.0)  # fmt: skip
    assert got == pytest.approx(want, rel=1e-12)
    assert row['esc_profile_source'] == PROFILE_KEPT
    assert row['p_xuv'] == pytest.approx(2.0e-9, rel=1e-12)
    assert row['esc_rate_H'] + row['esc_rate_O'] == pytest.approx(7.0, rel=1e-12)

    no_base = SimpleNamespace(**{**vars(result), 'diagnostics': {}})
    kept = {'p_xuv': 5e-5, 'R_xuv': 7.0e6}
    store_result(kept, no_base, PROFILE_SOLVE)
    assert kept['p_xuv'] == pytest.approx(5e-5, rel=1e-15)
    assert kept['R_xuv'] == pytest.approx(7.0e6, rel=1e-15)


def test_no_atmosphere_or_a_broken_flux_means_no_escape_this_step(caplog):
    """A step with no column to escape from, or a non-finite flux, records no escape.

    Below the column top there is no atmosphere for the dispatcher to read,
    and a NaN flux means an upstream failure; either way the bulk and element
    rates are zero and the verdict codes read "not set". The NaN case warns.
    """
    import logging

    config = _config()
    thin = dict(_row(), P_surf=1e-12)
    assert run_dispatcher(config, thin, atmos_o=None, dt=1.0) == 0.0
    assert thin['esc_rate_total'] == 0.0 and thin['esc_rate_H'] == 0.0
    assert (thin['esc_regime'], thin['esc_profile_source']) == (0.0, 0.0)
    for key in ('F_xuv', 'F_ins', 'F_int'):
        for bad in (float('nan'), float('inf')):
            broken = dict(_row(), **{key: bad})
            with caplog.at_level(logging.WARNING):
                assert run_dispatcher(config, broken, atmos_o=_atmos(_row()), dt=1.0) == 0.0
            assert key in caplog.text
            assert broken['esc_rate_total'] == 0.0
            caplog.clear()
    # A finite row escapes, so the zeros above are the guard and not the planet.
    assert run_dispatcher(config, _row(), atmos_o=_atmos(_row()), dt=1.0) > 1.0


@pytest.mark.physics_invariant
def test_the_helpfile_records_the_efficiency_and_wind_temperature_in_use():
    """esc_efficiency is the efficiency the energy-limited rate used, esc_T_wind the wind's.

    Physical scenario: the 5 Earth-mass H2-He planet of this file. With a fixed
    efficiency the column holds the setting, 0.1. With the Caldiroli et al.
    (2022) fit it holds the fitted value converted to the energy-limited
    geometry, which differs from the setting, so a column copying the setting
    would fail. Both columns match what the dispatcher itself reports.
    """
    from zephyrus import dispatch

    row = _row()
    run_dispatcher(_config(), row, atmos_o=_atmos(row), dt=1.0)
    assert row['esc_efficiency'] == pytest.approx(0.1, rel=1e-12)

    config = _config(efficiency_mode='caldiroli')
    row = _row()
    atmos = _atmos(row)
    run_dispatcher(config, row, atmos_o=atmos, dt=1.0)
    profile, _source = escape_profile(config, row, atmos)
    hydro = dispatch(escape_inputs(config, row, profile, 1.0)).diagnostics['hydrodynamic']
    assert row['esc_efficiency'] == pytest.approx(hydro['efficiency'], rel=1e-12)
    assert abs(row['esc_efficiency'] / 0.1 - 1.0) > 1e-3
    assert 0.0 < row['esc_efficiency'] < 1.0
    assert row['esc_T_wind'] == pytest.approx(hydro['T_wind'], rel=1e-12)
    assert row['esc_T_wind'] > 1000.0


def test_a_skipped_step_leaves_no_diagnostic_of_the_step_before():
    """A step without escape reads as not evaluated, not as the previous verdict.

    Physical scenario: the 5 Earth-mass H2-He planet escapes on one step, and
    on the next its surface pressure has fallen below the column top. The
    rates are zero, every dispatcher diagnostic reads -1, the base clamp reads
    0, the regime memory is cleared, and the wind base sits at the surface as
    under the dummy module.
    """
    row = _row()
    run_dispatcher(_config(), row, atmos_o=_atmos(row), dt=1.0)
    assert row['esc_rate_branch'] > 0.0 and row['esc_lambda'] > 0.0
    row['esc_base_clamp_dex'] = 0.7  # as left by a step whose wind base was clamped
    row['P_surf'] = 1e-12
    run_dispatcher(_config(), row, atmos_o=None, dt=1.0)
    for key in (
        'esc_kn_sonic',
        'esc_lambda',
        'esc_T_exo',
        'esc_T_esc_neutral',
        'esc_T_esc_plasma',
        'esc_f_ion_exo',
        'esc_efficiency',
        'esc_T_wind',
    ):
        assert row[key] == pytest.approx(-1.0, rel=0.0, abs=0.0), key
    assert (row['esc_base_clamp_dex'], row['esc_rate_branch'], row['esc_regime']) == (0, 0, 0)
    assert row['esc_flags'] == 0.0
    assert row['p_xuv'] == pytest.approx(1e-12, rel=1e-15)
    assert row['R_xuv'] == row['R_int']

    # A resumed run reads the same keys as -1 when its helpfile predates them.
    from proteus.utils.coupler import ESCAPE_NOT_EVALUATED_KEYS

    assert {k for k, v in row.items() if k.startswith('esc_') and v == -1.0} == set(
        ESCAPE_NOT_EVALUATED_KEYS
    )


def test_raised_flags_reach_the_helpfile_as_bits():
    """Each raised flag sets its own bit of esc_flags, and the bits decode to the same names.

    A flag with a value (the Roche subflag) counts as raised, False and None do
    not, and a name outside the documented list sets the reserved bit, so a
    finished run can be searched for any flag without its log.
    """
    from proteus.escape.dispatcher import (
        FLAG_NAMES,
        FLAG_UNKNOWN_BIT,
        decode_flags,
        encode_flags,
    )

    flags = {
        'hydrostatic_lower_limit': True,
        'roche_subflag': 'dynamical',
        'base_clamped': False,
        'thermostat_clamped': None,
        'a_flag_added_later': True,
    }
    value = encode_flags(flags)
    assert decode_flags(value) == ['hydrostatic_lower_limit', 'roche_subflag', 'unknown']
    assert value < 2.0**53 and value == float(int(value))
    assert len(set(FLAG_NAMES)) == len(FLAG_NAMES)
    assert encode_flags({}) == 0.0 and decode_flags(0.0) == []
    assert decode_flags(float(FLAG_UNKNOWN_BIT)) == ['unknown']
    assert decode_flags(-1.0) == [] and decode_flags(float('nan')) == []

    result = SimpleNamespace(
        regime='hydrostatic',
        rate_branch='hydrostatic',
        mdot=1.0,
        per_species={'H': 1.0},
        flags={'hydrostatic_lower_limit': True},
        diagnostics={},
    )
    row = {}
    store_result(row, result, PROFILE_SOLVE)
    assert decode_flags(row['esc_flags']) == ['hydrostatic_lower_limit']


def test_the_flag_bits_keep_their_positions():
    """The bit of each flag is fixed, so a helpfile written now decodes the same later.

    New flags may only be appended; the unknown-flag bit sits at 52, out of the
    way of appended names.
    """
    from proteus.escape.dispatcher import FLAG_BITS, FLAG_NAMES, FLAG_UNKNOWN_BIT

    frozen = (
        'base_clamped', 'base_clamp_decades', 'base_extended', 'base_extension_truncated',
        'base_method_fallback', 'photo_clamped', 'bondi_inflated', 'thermostat_clamped',
        'subcritical_sonic', 'caldiroli_out_of_box', 'caldiroli_below_flux_bound',
        'efficiency_fallback_fixed', 'bolometric_residual', 'gate_rerouted', 'contested_ion',
        'hysteresis_active', 'hydrostatic_lower_limit', 'volkov_extrapolated',
        'exobase_not_reached', 'exobase_at_anchor', 'extension_unbound', 'roche_overflow',
        'roche_subflag', 'nozzle_saturated', 'nozzle_orbit_averaged', 'nozzle_partial_orbit',
        'near_roche', 't_exo_floored_to_profile_top', 'luminosity_capped', 'k_tide_undefined',
        'split_from_base_composition', 'rock_former_bij', 'substituted_bij',
        'closure_trace_resolve_failed', 'stale_input',
    )  # fmt: skip
    assert FLAG_NAMES[: len(frozen)] == frozen
    assert FLAG_BITS['base_clamped'] == 1 and FLAG_BITS['stale_input'] == 1 << 34
    assert FLAG_UNKNOWN_BIT == 1 << 52 and len(FLAG_NAMES) < 52


def test_every_flag_zephyrus_sets_by_name_has_a_bit():
    """Every flag key the installed ZEPHYRUS source assigns by subscript is in FLAG_NAMES.

    A scan of ``flags['name'] = ...`` assignments, which is how ZEPHYRUS raises
    most of its flags; flags built in dict literals are not seen by it, so the
    list is also checked against the ZEPHYRUS results reference by hand.
    """
    import re
    from pathlib import Path

    import zephyrus

    from proteus.escape.dispatcher import FLAG_NAMES

    pattern = re.compile(r"flags\[['\"]([a-z_0-9]+)['\"]\]\s*=")
    found = set()
    for path in Path(zephyrus.__file__).parent.glob('*.py'):
        found |= set(pattern.findall(path.read_text()))
    assert len(found) >= 20
    assert found <= set(FLAG_NAMES), sorted(found - set(FLAG_NAMES))


def test_a_flag_outside_the_list_is_recorded_and_warned(caplog):
    """A flag a newer ZEPHYRUS adds sets the unknown bit and is named in a warning."""
    import logging
    from unittest.mock import patch

    from proteus.escape.dispatcher import FLAG_UNKNOWN_BIT, decode_flags

    result = SimpleNamespace(
        regime='hydrostatic',
        rate_branch='hydrostatic',
        mdot=1.0,
        per_species={'H': 1.0},
        flags={'a_flag_added_later': True, 'hydrostatic_lower_limit': True},
        diagnostics={},
    )
    row = _row()
    with patch('zephyrus.dispatch', return_value=result), caplog.at_level(logging.WARNING):
        run_dispatcher(_config(), row, atmos_o=_atmos(row), dt=1.0)
    assert int(row['esc_flags']) & FLAG_UNKNOWN_BIT
    assert decode_flags(row['esc_flags']) == ['hydrostatic_lower_limit', 'unknown']
    assert 'a_flag_added_later' in caplog.text


def test_the_flags_of_real_dispatches_have_bits(caplog):
    """The flags real dispatches raise are all in the documented list, none in the reserved bit.

    Runs the dispatcher on the test planets of this file and checks that no
    raised flag falls outside FLAG_NAMES. These states raise only a few of the
    flags; the source scan above covers the rest.
    """
    import logging

    from proteus.escape.dispatcher import FLAG_UNKNOWN_BIT

    rows = [_row(), _row(F_xuv=1.0e3), _mars_row(), _mars_row(H2_vmr=0.0, CO2_vmr=1.0)]
    seen = 0
    for row in rows:
        with caplog.at_level(logging.WARNING):
            run_dispatcher(_config(), row, atmos_o=None, dt=1.0)
        assert not int(row['esc_flags']) & FLAG_UNKNOWN_BIT
        seen |= int(row['esc_flags'])
    assert 'outside the esc_flags bits' not in caplog.text
    assert seen > 0


def _mars_row(**gases):
    """Mars-mass planet with a thin hot envelope, unbound at its surface; H2 by default."""
    row = _row(F_xuv=1.0, T_eqm=1500.0)
    row.update(
        M_planet=0.107 * M_EARTH,
        R_int=0.532 * R_EARTH,
        semimajorax=0.03 * AU,
        P_surf=0.05,
        H2_vmr=1.0,
        He_vmr=0.0,
        H_kg_atm=1.0e16,
        He_kg_atm=0.0,
    )
    row.update({f'{g}_vmr': x for g, x in gases.items()})
    return row


def _isothermal_inverse_radius(row, mu, p):
    """Closed-form 1/r of an isothermal column at T_eqm, from the surface up [m-1]."""
    from zephyrus.constants import G, kb

    scale = kb * row['T_eqm'] / (G * row['M_planet'] * mu)
    return 1.0 / row['R_int'] - scale * np.log(row['P_surf'] * 1e5 / p)


@pytest.mark.physics_invariant
def test_an_envelope_unbound_at_the_surface_boils_off():
    """An H2 envelope whose surface Jeans parameter is about 2 gets a boil-off verdict.

    Physical scenario: 0.05 bar of H2 at 1500 K on a Mars-mass planet
    (0.107 Earth masses, 0.532 Earth radii), whose surface Jeans parameter
    G M mu / (k T R) is 2.03, too small for the bound isothermal stand-in.
    The stand-in follows the closed-form isothermal column from the surface
    out to twice the surface radius, where ln(p_surf / p) has reached half the
    surface Jeans parameter, at T_eqm throughout. The dispatcher labels it
    boil-off, and its activation Jeans parameter, read at the 0.02 bar launch
    level, is the surface value less ln(0.05 / 0.02) = 0.92, so 1.12. The rate
    is set at the launch level, so a column that runs on to ln(p_surf / p) =
    0.8 of the surface Jeans parameter gives the same rate.
    """
    from types import SimpleNamespace

    from zephyrus.constants import G, amu, kb

    row = _mars_row()
    mu = 2.016 * amu
    lam = G * row['M_planet'] * mu / (kb * 1500.0 * row['R_int'])
    assert lam == pytest.approx(2.03, abs=0.01)

    profile, source = escape_profile(_config(), row, None)
    assert source == PROFILE_ISOTHERMAL
    assert profile.p[0] == pytest.approx(5.0e3, rel=1e-12)
    assert profile.p[-1] == pytest.approx(5.0e3 * np.exp(-0.5 * lam), rel=1e-9)
    assert profile.r[-1] == pytest.approx(2.0 * row['R_int'], rel=1e-9)
    np.testing.assert_allclose(
        1.0 / profile.r, _isothermal_inverse_radius(row, mu, profile.p), rtol=1e-9
    )
    np.testing.assert_allclose(profile.T, 1500.0, rtol=1e-15)
    mdot = run_dispatcher(_config(), row, atmos_o=None, dt=1.0)
    assert row['esc_regime'] == REGIME_CODES['boiloff']
    assert row['esc_lambda'] == pytest.approx(lam - np.log(2.5), rel=1e-3)
    assert mdot > 1.0e10

    depth = np.linspace(0.0, 0.8 * lam, 12)
    r = 1.0 / (1.0 / row['R_int'] - kb * 1500.0 / (G * row['M_planet'] * mu) * depth)
    col = {
        'p': 5.0e3 * np.exp(-depth),
        'r': r,
        'T': np.full(12, 1500.0),
        'vmr': {'H2': np.ones(12)},
    }
    other = SimpleNamespace(escape_profile=col, escape_profile_current=True)
    assert run_dispatcher(_config(), _mars_row(), atmos_o=other, dt=1.0) == pytest.approx(
        mdot, rel=1e-9
    )


@pytest.mark.physics_invariant
def test_the_unbound_column_stops_at_p_top_and_weights_a_mixture():
    """The unbound column stops at the column top, and carries the mixture's mean mass.

    Physical scenario: the same Mars-mass planet at 2000 K with H2 and He mixing
    ratios of 0.45 and 0.05 on the row, which the stand-in renormalizes to 90%
    and 10%, mean mass 0.9 x 2.016 + 0.1 x 4.003 = 2.215 amu and surface Jeans
    parameter 1.67. With 0.05 bar at the surface the column reaches twice the
    surface radius; with 1.1e-10 bar, just above the 1e-10 bar top, it stops at
    the top, about 4% out in radius. Either way 1/r follows the closed form at
    the mixture's mean mass, and the mixing ratios sum to one.
    """
    from zephyrus.constants import G, amu, kb

    mu = (0.9 * 2.016 + 0.1 * 4.0026) * amu
    for p_surf in (0.05, 1.1e-10):
        row = _mars_row(H2=0.45, He=0.05)
        row.update(T_eqm=2000.0, P_surf=p_surf)
        lam = G * row['M_planet'] * mu / (kb * 2000.0 * row['R_int'])
        assert lam == pytest.approx(1.67, abs=0.01)
        profile, _ = escape_profile(_config(), row, None)
        np.testing.assert_allclose(
            1.0 / profile.r, _isothermal_inverse_radius(row, mu, profile.p), rtol=1e-9
        )
        np.testing.assert_allclose(profile.vmr['H2'] + profile.vmr['He'], 1.0, rtol=1e-12)
        np.testing.assert_allclose(profile.mmw, mu, rtol=1e-3)
        if p_surf > 1e-3:
            assert profile.r[-1] == pytest.approx(2.0 * row['R_int'], rel=1e-9)
        else:
            assert profile.p[-1] == pytest.approx(1e-5, rel=1e-12)
            assert profile.r[-1] == pytest.approx(
                row['R_int'] / (1.0 - np.log(1.1) / lam), rel=1e-9
            )


def test_a_stand_in_failure_other_than_unbound_is_raised(monkeypatch):
    """Only the unbound case falls back to the short column; other errors surface."""
    import zephyrus.profiles

    def broken(*args, **kwargs):
        raise ValueError('composition is empty')

    assert escape_profile(_config(), _row(), None)[1] == PROFILE_ISOTHERMAL
    monkeypatch.setattr(zephyrus.profiles, 'isothermal_profile', broken)
    with pytest.raises(ValueError, match='composition is empty'):
        escape_profile(_config(), _row(), None)


def test_every_gas_proteus_tracks_has_a_mass_in_zephyrus():
    """The dispatcher reads every PROTEUS gas; ZEPHYRUS must know its mass.

    ZEPHYRUS gives neon and argon the 20Ne and 36Ar masses of a primordial
    inventory, by its own convention; every other gas carries the standard
    atomic weights PROTEUS uses.
    """
    from zephyrus.composition import species_mass_amu

    from proteus.utils.helper import eval_gas_mmw

    isotopic = {'Ne': 19.992, 'Ar': 35.968}
    assert set(isotopic) <= set(gas_list)
    for g in gas_list:
        expected = isotopic.get(g, eval_gas_mmw(g) * 1e3)
        assert species_mass_amu(g) == pytest.approx(expected, rel=2e-3), g


@pytest.mark.physics_invariant
def test_escape_reads_the_molecules_of_sulfur_vapour():
    """The column of the dispatcher holds S2 to S8 apart, live and in the isothermal stand-in.

    A gas of S2 and N2 at 1100 K and 100 bar holds most of its sulfur in S6 to S8. The stand-in
    has this gas of the magma surface at each level, and follows the hydrostatic law of its
    particle mass at T_eqm: ln(p) falls as 1/r with the slope G M m / (k T). The mass of the
    stored gas alone would give a slope lower by 1 / n. A solved column splits its sulfur at the
    state of each level.
    """
    from zephyrus.composition import atomize
    from zephyrus.constants import G, kb

    pytest.importorskip('calliope.sulfur')
    from proteus.outgas.sulfur_vapour import split

    row = dict(_row(), H2_vmr=0.0, He_vmr=0.0, S2_vmr=0.4, N2_vmr=0.6, T_magma=1100.0)
    on, off = _config(sulfur_vapour=True), _config()
    n, p_sulfur = split(0.4, 100.0, 1100.0)
    assert n < 0.85 and split(0.4, 100.0, row['T_eqm'])[0] < 0.95 * n
    true, source = escape_profile(on, row, None)
    model, _ = escape_profile(off, row, None)
    assert source == PROFILE_ISOTHERMAL
    np.testing.assert_allclose(true.mmw, model.mmw[0] / n, rtol=1e-9)
    np.testing.assert_allclose(true.vmr['N2'], 0.6 / n, rtol=1e-9)
    np.testing.assert_allclose(true.vmr['S8'], p_sulfur[6] / 100.0, rtol=1e-9)
    np.testing.assert_allclose(true.T, row['T_eqm'], rtol=1e-12)
    slope = np.diff(np.log(true.p)) / np.diff(1.0 / true.r)
    # the molar masses of ZEPHYRUS and PROTEUS differ by 1.3e-4
    expected = G * row['M_planet'] * true.mmw[0] / (kb * row['T_eqm'])
    np.testing.assert_allclose(slope, expected, rtol=3e-4)

    column = {'p': model.p, 'r': model.r, 'T': np.linspace(900.0, 400.0, len(model.p))}
    column['vmr'] = {'S2': np.full(len(model.p), 0.4), 'H2': np.full(len(model.p), 0.6)}
    solved = SimpleNamespace(escape_profile=column, escape_profile_current=True)
    profile, _ = escape_profile(on, row, solved)
    levels = np.array([split(0.4, p / 1e5, T)[0] for p, T in zip(column['p'], column['T'])])
    assert np.ptp(levels) > 0.1  # the split of one level would miss the others
    np.testing.assert_allclose(profile.vmr['H2'], 0.6 / levels, rtol=1e-9)
    stored, _ = escape_profile(off, row, solved)
    np.testing.assert_allclose(profile.mmw, stored.mmw / levels, rtol=1e-9)
    # the atoms are those of the stored gas, for an outflow of atoms
    for i in (0, -1):
        atoms = [atomize({g: x[i] for g, x in q.vmr.items()}) for q in (profile, stored)]
        assert atoms[0]['H'] == pytest.approx(atoms[1]['H'], rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('s2', [0.0, 0.2])
def test_a_step_with_sulfur_vapour_takes_the_atoms_of_the_molecules(s2):
    """Sulfur escapes from a gas that holds it, and the column has the molecules of its split.

    A strong XUV flux drags sulfur along with hydrogen. The rates of the elements add up to the
    total. Swapped rates of S and H would give sulfur loss from a gas without sulfur.
    """
    pytest.importorskip('calliope.sulfur')
    from proteus.outgas.sulfur_vapour import split

    row = _row(F_xuv=1000.0) | {'S2_vmr': s2, 'H2_vmr': 0.9 - s2, 'He_vmr': 0.1}
    row |= {'S_kg_atm': 1e20 * s2, 'H_kg_atm': 1e19, 'T_magma': 900.0}
    profile, _ = escape_profile(_config(sulfur_vapour=True), row, None)
    p_sulfur = split(s2, row['P_surf'], 900.0)[1] if s2 else np.zeros(7)
    for k, p in enumerate(p_sulfur, start=2):
        np.testing.assert_allclose(profile.vmr.get(f'S{k}', 0.0), p / row['P_surf'], rtol=1e-9)
    mdot = run_dispatcher(_config(sulfur_vapour=True), row, None, dt=1e3)
    assert row['esc_rate_H'] > row['esc_rate_He'] > 0.0
    assert (row['esc_rate_S'] > 0.01 * mdot) if s2 else (row['esc_rate_S'] == 0.0)
    rates = sum(row[f'esc_rate_{e}'] for e in element_list)
    assert rates == pytest.approx(mdot, rel=1e-9, abs=0.0)


@pytest.mark.physics_invariant
def test_an_unbound_sulfur_gas_reaches_twice_the_surface_radius():
    """The short stand-in column of an unbound gas uses the true particle mass too.

    A Mars-mass planet at 40000 K has no bound level in S2 and N2. The column still ends at
    2 surface radii at T_eqm, and 1/r follows the closed form at the true mass.
    """
    pytest.importorskip('calliope.sulfur')
    row = dict(_mars_row(H2=0.0, He=0.0), S2_vmr=0.4, N2_vmr=0.6)
    row |= {'T_eqm': 4.0e4, 'P_surf': 1.0, 'T_magma': 800.0}
    profile, _ = escape_profile(_config(sulfur_vapour=True), row, None)
    np.testing.assert_allclose(
        1.0 / profile.r, _isothermal_inverse_radius(row, profile.mmw[0], profile.p), rtol=1e-9
    )
    assert profile.r[-1] == pytest.approx(2.0 * row['R_int'], rel=1e-9)
    np.testing.assert_allclose(profile.T, 4.0e4, rtol=1e-12)
