"""Check the pressure shift in the Aragog budget and the Zalmoxis core table."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import attrs
import numpy as np
import pytest
from aragog.core.profiles import DEFAULT_ADIABAT_EXPONENT, DEFAULT_ADIABAT_PRESSURE_SHIFT

from proteus.config import read_config_object
from proteus.config._interior import AragogCoreModule
from proteus.interior_energetics.aragog_core import (
    SOLVER_ONLY_KEYS,
    config_core_params,
    fitted_core_budget,
)
from proteus.interior_struct.core_temperature import structure_core_table

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROW = {'M_core': 1.94e24, 'P_center': 3.676e11, 'R_core': 3.4387e6, 'P_cmb': 1.333e11}
T_CMB = 4300.0


def _config(**core):
    """Select the Gaussian core profile in the structure solver."""
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            aragog=SimpleNamespace(
                core_bc='energy_balance', core_module=AragogCoreModule(**core)
            )
        )
    )


def test_core_module_section_has_the_adiabat_mode_and_exponent():
    """The mode takes 'exact' or 'power_law' (an introspectable in_ validator) and the exponent
    and shift have the liquid iron defaults. Reject unknown modes and invalid exponents."""
    fields = attrs.fields_dict(AragogCoreModule)
    assert set(fields['adiabat_mode'].validator.options) == {'exact', 'power_law'}
    core = AragogCoreModule()
    assert core.adiabat_mode == 'exact'
    assert core.adiabat_exponent == pytest.approx(0.37, rel=0, abs=0)
    assert core.adiabat_pressure_shift is None
    power = AragogCoreModule(adiabat_mode='power_law')
    assert power.adiabat_pressure_shift == pytest.approx(21e9, rel=0, abs=0)
    # The defaults repeat the fit of Aragog and must follow it.
    assert core.adiabat_exponent == DEFAULT_ADIABAT_EXPONENT
    assert power.adiabat_pressure_shift == DEFAULT_ADIABAT_PRESSURE_SHIFT
    for bad in (0.0, -0.35, True, '0.37', np.inf, np.nan):
        with pytest.raises(ValueError, match='adiabat_exponent'):
            AragogCoreModule(adiabat_mode='power_law', adiabat_exponent=bad)
    with pytest.raises(ValueError, match='adiabat_mode'):
        AragogCoreModule(adiabat_mode='small_radius')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_structure_core_table_follows_the_power_law(validation_plot):
    """Check the shifted power law at every Zalmoxis pressure in Pa, including the CMB."""
    config = read_config_object(
        Path(__file__).parents[2] / 'input/tutorials/tutorial_core_table.toml'
    )
    _, t_exact = structure_core_table(config, dict(ROW), T_CMB)
    config.interior_energetics.aragog.core_module = AragogCoreModule(adiabat_mode='power_law')
    p, t = structure_core_table(config, dict(ROW), T_CMB)
    expected = T_CMB * ((p + 21e9) / (ROW['P_cmb'] + 21e9)) ** 0.37
    np.testing.assert_allclose(t, expected, rtol=1e-12, atol=0.0)
    assert abs(t[-1] / (T_CMB * (p[-1] / ROW['P_cmb']) ** 0.37) - 1) > 0.01
    assert p[0] == pytest.approx(ROW['P_cmb'], rel=1e-12)
    assert p[-1] == pytest.approx(ROW['P_center'], rel=1e-6)
    assert t[-1] > t_exact[-1]

    def figure():
        """Compare the table and the analytic law with a common anchor in K."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(p / 1e9, expected, label='Shifted pressure law')
        ax.plot(p[::10] / 1e9, t[::10], 'o', mfc='none', label='Core table')
        ax.plot(p / 1e9, t_exact, '--', label='Constant expansivity')
        ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [K]')
        legend = ax.legend(
            loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, fontsize=8, frameon=False
        )
        fig.tight_layout()
        fig.canvas.draw()
        for artist in (legend, ax.xaxis.label, ax.yaxis.label):
            assert not artist.get_window_extent().overlaps(ax.get_window_extent())
        return fig

    validation_plot(figure, 'structure_core_shift')


@pytest.mark.physics_invariant
def test_unshifted_core_table_preserves_the_pressure_ratio():
    """The zero-shift law with exponent 0.35 exceeds constant alpha by over 2% at the centre."""
    config = _config(
        adiabat_mode='power_law', adiabat_exponent=0.35, adiabat_pressure_shift=0.0
    )
    p, t = structure_core_table(config, dict(ROW), T_CMB)
    np.testing.assert_allclose(t, T_CMB * (p / ROW['P_cmb']) ** 0.35, rtol=1e-12, atol=0.0)
    _, t_exact = structure_core_table(_config(), dict(ROW), T_CMB)
    assert t[-1] > 1.02 * t_exact[-1]


@pytest.mark.physics_invariant
def test_structure_core_table_takes_the_configured_exponent():
    """A positive anchor in K fixes the CMB value for any valid shift in Pa."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=25, deadline=None)
    @hypothesis.given(
        n=st.floats(0.1, 0.8), shift=st.floats(0, 2.5e12), anchor=st.floats(500, 3e4)
    )
    def check(n, shift, anchor):
        """Check each generated input against the core law."""
        config = _config(
            adiabat_mode='power_law', adiabat_exponent=n, adiabat_pressure_shift=shift
        )
        p, t = structure_core_table(config, dict(ROW), anchor)
        assert t[0] == pytest.approx(anchor, rel=1e-12)
        assert t[-1] == pytest.approx(
            anchor * ((p[-1] + shift) / (ROW['P_cmb'] + shift)) ** n, rel=1e-12
        )

    check()


def test_core_pressure_shift_rejects_invalid_values():
    """A pressure in Pa must be finite and nonnegative, including at config load."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=30, deadline=None)
    @hypothesis.given(
        bad=st.one_of(
            st.booleans(),
            st.text().filter(lambda value: value != 'none'),
            st.none(),
            st.floats(max_value=-np.nextafter(0.0, 1.0)),
            st.sampled_from([np.nan, np.inf, -np.inf]),
        )
    )
    def check(bad):
        """Check each generated input against the core law."""
        with pytest.raises(ValueError, match='adiabat_pressure_shift'):
            AragogCoreModule(adiabat_mode='power_law', adiabat_pressure_shift=bad)
        power = AragogCoreModule(adiabat_mode='power_law', adiabat_pressure_shift=0)
        assert power.adiabat_pressure_shift == 0

    check()


@pytest.mark.parametrize('shift', [0.0, 21e9])
def test_exact_refuses_a_pressure_shift(shift):
    """Only the power law accepts an explicit shift in Pa."""
    power = AragogCoreModule(adiabat_mode='power_law', adiabat_pressure_shift=shift)
    assert power.adiabat_pressure_shift == shift
    with pytest.raises(ValueError, match='adiabat_pressure_shift'):
        AragogCoreModule(adiabat_mode='exact', adiabat_pressure_shift=shift)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resume', [False, True])
def test_the_solver_setup_builds_a_core_on_the_configured_law(monkeypatch, resume):
    """The settings a solver starts with give a core budget on the pressure law [K, Pa], for the
    profile fitted at the start and for the profile a resume restores."""
    from aragog.core import build_core_module_budget

    from proteus.interior_energetics import aragog_core

    core = AragogCoreModule(
        adiabat_mode='power_law', adiabat_exponent=0.33, adiabat_pressure_shift=7e9
    )
    config = SimpleNamespace(
        params=SimpleNamespace(resume=resume),
        interior_energetics=SimpleNamespace(aragog=SimpleNamespace(core_module=core)),
    )
    stored = dict(rho_cen=13559.79, length_scale=6281400.0, m_core=1.9e24, p_cen=3.4e11)
    monkeypatch.setattr(aragog_core, '_snapshot_frozen_profile', lambda *_: stored)
    params = aragog_core.core_module_params(
        config, {**ROW, 'Time': 200.0}, SimpleNamespace(), ''
    )
    assert ('rho_cen' in params) is resume
    params = {k: v for k, v in params.items() if k not in SOLVER_ONLY_KEYS}
    prof = build_core_module_budget(
        params, r_cmb=ROW['R_core'], p_cmb_fallback=ROW['P_cmb']
    ).profiles
    ratio = (float(prof.pressure(0.0)) + 7e9) / (float(prof.p_cmb) + 7e9)
    assert float(prof.adiabat(0.0, T_CMB)) == pytest.approx(T_CMB * ratio**0.33, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('shift', [0.0, 7e9])
def test_fitted_core_budget_and_structure_table_use_one_law(shift):
    """The core budget fitted for the solver carries the mode and exponent of the config, and
    its adiabat at the centre equals the centre of the Zalmoxis table of the same structure."""
    core = AragogCoreModule(
        adiabat_mode='power_law', adiabat_exponent=0.33, adiabat_pressure_shift=shift
    )
    params = config_core_params(core)
    solver = SimpleNamespace(
        parameters=SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_module_params=params)
        ),
        _r_basic_flat=np.array([ROW['R_core']]),
        _P_basic_flat=np.array([ROW['P_cmb']]),
    )
    budget, _ = fitted_core_budget(solver, ROW['M_core'], ROW['P_center'])
    prof = budget.profiles
    assert prof.adiabat_mode == 'power_law' and prof.adiabat_exponent == pytest.approx(0.33)
    assert prof.adiabat_pressure_shift == pytest.approx(shift, rel=0, abs=0)
    _, t = structure_core_table(
        _config(adiabat_mode='power_law', adiabat_exponent=0.33, adiabat_pressure_shift=shift),
        dict(ROW),
        T_CMB,
    )
    assert float(prof.adiabat(0.0, T_CMB)) == pytest.approx(t[-1], rel=1e-9)
    assert not set(SOLVER_ONLY_KEYS) & {
        'adiabat_mode',
        'adiabat_exponent',
        'adiabat_pressure_shift',
    }


def test_config_core_params_passes_the_exponent_with_the_power_law_only():
    """The flat Aragog keys of the section drop the diagnostics-only keys always and the
    exponent with 'exact', so that Aragog's refusal of a stray exponent never fires."""
    exact = config_core_params(AragogCoreModule())
    power = config_core_params(AragogCoreModule(adiabat_mode='power_law', adiabat_exponent=0.3))
    assert exact['adiabat_mode'] == 'exact' and 'adiabat_exponent' not in exact
    assert 'adiabat_pressure_shift' not in exact
    assert power['adiabat_pressure_shift'] == pytest.approx(21e9, rel=0, abs=0)
    assert power['adiabat_exponent'] == pytest.approx(0.3, rel=0, abs=0)
    for params in (exact, power):
        assert not {'f_ohm', 'flux_geometry'} & set(params)
        assert params['c_p'] == pytest.approx(840.0, rel=0, abs=0)


@pytest.mark.parametrize(
    'mode, setting, shift',
    [
        ('exact', '', None),
        ('power_law', '', 21e9),
        ('power_law', '0', 0),
        ('power_law', '7e9', 7e9),
    ],
)
def test_core_pressure_shift_round_trip(tmp_path, mode, setting, shift):
    """Check the default and the TOML snapshot of each core profile."""

    path = tmp_path / 'core.toml'
    template = Path(__file__).parents[2] / 'input' / 'dummy.toml'
    path.write_text(
        template.read_text()
        + f'\n[interior_energetics.aragog.core_module]\nadiabat_mode = "{mode}"\n'
        + (f'adiabat_pressure_shift = {setting}\n' if setting else '')
    )
    config = read_config_object(path)
    core = config.interior_energetics.aragog.core_module
    assert core.adiabat_pressure_shift == shift
    config.write(str(path))
    assert read_config_object(path).interior_energetics.aragog.core_module == core


@pytest.mark.parametrize('mode, expected', [('exact', None), ('power_law', 21e9)])
def test_resetting_the_pressure_shift_uses_the_mode_default(mode, expected):
    """Grid assignments and TOML input use the same missing-value convention."""
    core = AragogCoreModule(adiabat_mode=mode)
    if mode == 'power_law':
        core.adiabat_pressure_shift = 0
    core.adiabat_pressure_shift = 'none'
    assert core.adiabat_pressure_shift == expected
    assert config_core_params(core).get('adiabat_pressure_shift') == expected


@pytest.mark.parametrize('shift', [0.0, 7e9, 21e9])
def test_mode_assignment_keeps_the_core_config_valid(tmp_path, shift):
    """Changing the law resets the shift in Pa only when the mode changes."""
    config = read_config_object(Path(__file__).parents[2] / 'input/dummy.toml')
    core = config.interior_energetics.aragog.core_module
    path = tmp_path / 'core.toml'
    core.adiabat_mode = 'power_law'
    assert core.adiabat_pressure_shift == pytest.approx(21e9)
    core.adiabat_pressure_shift = shift
    core.adiabat_mode = 'power_law'
    assert config_core_params(core)['adiabat_pressure_shift'] == shift
    with pytest.raises(ValueError, match='adiabat_mode'):
        core.adiabat_mode = 'unknown'
    assert core.adiabat_mode == 'power_law' and core.adiabat_pressure_shift == shift
    core.adiabat_mode = 'exact'
    assert core.adiabat_pressure_shift is None
    assert 'adiabat_pressure_shift' not in config_core_params(core)
    config.write(str(path))
    assert read_config_object(path).interior_energetics.aragog.core_module == core


@pytest.mark.parametrize('mode', ['exact', 'power_law'])
def test_shift_assignment_accepts_the_same_values_as_construction(mode):
    """Check the valid pressure shifts in Pa before and after a grid assignment."""
    expected = {'none': None}
    if mode == 'power_law':
        expected = {'none': 21e9, 0: 0, 7e9: 7e9}
    initial, assigned = {}, {}
    for value in ('none', -1, 0, 7e9):
        try:
            core = AragogCoreModule(adiabat_mode=mode, adiabat_pressure_shift=value)
            initial[value] = core.adiabat_pressure_shift
        except ValueError:
            pass
        try:
            core = AragogCoreModule(adiabat_mode=mode)
            core.adiabat_pressure_shift = value
            assigned[value] = core.adiabat_pressure_shift
        except ValueError:
            pass
    assert initial == expected
    assert assigned == expected


def test_exact_table_does_not_read_an_inactive_shift(monkeypatch):
    """The constant expansivity fit requires no pressure shift, even at zero Pa."""
    from unittest.mock import PropertyMock

    config = _config(adiabat_mode='exact')
    shift = PropertyMock(return_value=None)
    monkeypatch.setattr(AragogCoreModule, 'adiabat_pressure_shift', shift)
    pressure, temperature = structure_core_table(config, dict(ROW), T_CMB)
    assert shift.call_count == 0
    assert pressure[0] == pytest.approx(ROW['P_cmb'])
    assert temperature[0] == pytest.approx(T_CMB)
