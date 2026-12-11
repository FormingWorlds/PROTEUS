"""Tests for ``proteus.interior_energetics.rheology_prf``.

Source under test: the Kervazo et al. (2021) melt-fraction fits and their update of the
interior arrays; the melt volume fraction, the Hashin-Shtrikman bounds, the bulk viscosity,
and the Nur et al. (1998) critical-porosity model with its update of the interior arrays.

Invariants checked:
- Kervazo fits: the Costa et al. (2009) form with the Table 3 critical crystal fraction
  phi_* (phist = 1 - phi_*), the melt reference values for pure melt, positivity and
  monotonic fall with melt fraction;
- volume fraction: 0 and 1 at the end members, equal to the mass fraction for equal
  densities, and inverted by the mass-fraction formula;
- Nur model: the modified Voigt formula of the paper, its Gassmann saturation, the HS
  bounds and the monotonic fall of the frame moduli, the suspension shear modulus at the HS
  lower bound of the melt.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from proteus.interior_energetics import rheology_prf as rm

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# 25 GPa-like end members: nu_sol = 0.32, kappa_liq / kappa_sol = 0.5, G_inf / kappa_sol = 0.033
EM = {
    'rho_sol': 4100.0,
    'rho_liq': 3300.0,
    'kappa_sol': 300e9,
    'mu_sol': 120e9,
    'kappa_liq': 150e9,
    'mu_liq': 1e10,
}
G_INF = EM['mu_liq']


def _em(n):
    return {k: np.full(n, v) for k, v in EM.items()}


@pytest.mark.physics_invariant
def test_volume_fraction_limits_and_inverse():
    """v(phi) is 0 and 1 at the end members, phi for equal densities, and inverts exactly."""
    phi = np.array([0.0, 0.2, 0.5, 1.0])
    v = rm.volume_fraction(phi, 4100.0, 3300.0)
    assert v[0] == pytest.approx(0.0) and v[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(rm.volume_fraction(phi, 3500.0, 3500.0), phi, rtol=1e-12)
    back = v * 3300.0 / (v * 3300.0 + (1 - v) * 4100.0)
    np.testing.assert_allclose(back, phi, rtol=1e-12)
    assert np.all(v[1:-1] > phi[1:-1])  # a lighter melt occupies more volume than mass


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_hs_shear_bounds_analytical_limits(validation_plot):
    """Hashin and Shtrikman (1963): equal shear moduli make both bounds that modulus, and the
    bounds lie inside the Voigt and Reuss averages (Hill 1952).

    The bounds equal the closed form of Berryman (1995): with zeta(K, mu) = mu/6 (9K + 8mu)
    / (K + 2mu), the bound is [(1 - v)/(mu_s + zeta) + v/(mu_l + zeta)]^-1 - zeta, with zeta of
    the melt for the lower and of the solid for the upper bound, to 1e-12. At v = 0.5 with
    mu_liq = mu_sol / 12 the Reuss average (0.154 mu_sol) falls well below the HS lower
    bound, so a Reuss-for-HS substitution is excluded.
    """
    v = np.array([0.1, 0.5, 0.9])
    lo, hi = rm.hs_shear_bounds(v, 300e9, 120e9, 150e9, 120e9 * (1 - 1e-9))
    np.testing.assert_allclose(lo, 120e9, rtol=1e-8)
    np.testing.assert_allclose(hi, 120e9, rtol=1e-8)
    # exactly equal moduli, as plain floats too: the common modulus, no division by zero
    for vv in (0.3, v):
        lo, hi = rm.hs_shear_bounds(vv, 300e9, 120e9, 150e9, 120e9)
        np.testing.assert_allclose([lo, hi], 120e9, rtol=1e-15)
    lo, hi = rm.hs_shear_bounds(v, 300e9, 120e9, 150e9, 10e9)
    voigt = (1 - v) * 120e9 + v * 10e9
    reuss = 1.0 / ((1 - v) / 120e9 + v / 10e9)
    assert np.all(lo > reuss) and np.all(hi < voigt)
    assert lo[1] / reuss[1] > 1.2  # the HS lower bound differs from Reuss by more than 20 %

    def _zeta(k, mu):
        return mu / 6.0 * (9.0 * k + 8.0 * mu) / (k + 2.0 * mu)

    def _berryman(zeta):
        return 1.0 / ((1 - v) / (120e9 + zeta) + v / (10e9 + zeta)) - zeta

    # moduli far apart (K_s/K_l = 2, mu_s/mu_l = 12), so a changed coefficient or a swapped
    # phase in zeta moves both bounds by percent, far above the 1e-12 tolerance
    np.testing.assert_allclose(lo, _berryman(_zeta(150e9, 10e9)), rtol=1e-12)
    np.testing.assert_allclose(hi, _berryman(_zeta(300e9, 120e9)), rtol=1e-12)
    assert np.all(hi - lo > 1e9)

    def figure():
        import matplotlib.pyplot as plt

        x = np.linspace(0.0, 1.0, 101)
        lo_x, hi_x = rm.hs_shear_bounds(x, 300e9, 120e9, 150e9, 10e9)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, (1 - x) * 120 + x * 10, ':', label='Voigt average')
        ax.plot(x, 1.0 / ((1 - x) / 120 + x / 10), '-.', label='Reuss average')
        ax.plot(x, hi_x / 1e9, label='HS upper bound (code)')
        ax.plot(x, lo_x / 1e9, '--', label='HS lower bound (code)')
        ax.plot(
            v, _berryman(_zeta(300e9, 120e9)) / 1e9, 'o', mfc='none', label='Berryman, upper'
        )
        ax.plot(
            v, _berryman(_zeta(150e9, 10e9)) / 1e9, 's', mfc='none', label='Berryman, lower'
        )
        ax.set_xlabel('Melt volume fraction $v$')
        ax.set_ylabel('Shear modulus [GPa]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'rheology_prf_hs_bounds')


@pytest.mark.physics_invariant
def test_interior_porosity_is_the_volume_fraction_from_the_phase_densities(caplog):
    """With Aragog's phase-boundary densities the porosity is the melt volume fraction,
    with the densities averaged from the basic nodes to each layer; it equals the lever
    rule (rho_s - rho)/(rho_s - rho_l) on the harmonic-mean mush density.

    Without the densities (SPIDER, dummy), with equal phase densities, or with unusable
    ones (a warning) the mass fraction is returned. At phi = 0.1 and a melt 20 % lighter
    the volume fraction is 0.122, so the mass fraction is excluded by 22 %.
    """
    phi = np.array([0.0, 0.1, 0.5, 1.0])
    rs_b = np.array([4400.0, 4200.0, 4000.0, 3800.0, 3600.0])  # basic nodes, one more
    rl_b = 0.8 * rs_b
    io = types.SimpleNamespace(phi=phi, rho_solid_b=rs_b, rho_melt_b=rl_b)
    v = rm.interior_porosity(io)
    rs, rl = 0.5 * (rs_b[1:] + rs_b[:-1]), 0.5 * (rl_b[1:] + rl_b[:-1])
    rho = 1.0 / (phi / rl + (1.0 - phi) / rs)
    np.testing.assert_allclose(v, (rs - rho) / (rs - rl), rtol=1e-12)
    assert v[1] == pytest.approx(0.1 / (0.1 + 0.9 * 0.8), rel=1e-12)
    assert v[1] / phi[1] - 1.0 > 0.2
    np.testing.assert_allclose(v[[0, -1]], [0.0, 1.0], atol=1e-15)  # pure phases unchanged

    for bad in (
        types.SimpleNamespace(phi=phi),  # no densities
        types.SimpleNamespace(phi=phi, rho_solid_b=rs_b, rho_melt_b=None),
        types.SimpleNamespace(phi=phi, rho_solid_b=rs_b, rho_melt_b=rs_b),  # equal
    ):
        np.testing.assert_allclose(rm.interior_porosity(bad), phi, rtol=1e-12)
    assert 'unusable' not in caplog.text
    with caplog.at_level('WARNING'):
        short = types.SimpleNamespace(phi=phi, rho_solid_b=rs_b[:-1], rho_melt_b=rl_b[:-1])
        np.testing.assert_allclose(rm.interior_porosity(short), phi, rtol=1e-12)
        nan = types.SimpleNamespace(phi=phi, rho_solid_b=rs_b, rho_melt_b=rl_b * np.nan)
        np.testing.assert_allclose(rm.interior_porosity(nan), phi, rtol=1e-12)
    assert caplog.text.count('unusable') == 2


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bulk_viscosity_prudhomme_bird_form(validation_plot):
    """zeta = (4/3) eta (1 - v) / v (Prud'homme and Bird 1978; Simpson et al. 2010, eq. 11b).

    At v = 0.25 this is 4 eta; Taylor's dilute form (4/3) eta / v gives 5.33 eta, 33 % more.
    For pure melt the value is floored at (4/3) eta V_FLOOR, positive (Obliqua reads a
    non-positive value as missing) but negligible; it stays finite in the solid and lies
    below the empty-pore HS bound (4/3) eta_sol (1 - v) / v for any eta below eta_sol.
    """
    eta = 1e18
    assert float(rm.bulk_viscosity(eta, 0.25)) == pytest.approx(4.0 * eta, rel=1e-12)
    assert abs(4.0 / 3.0 * eta / 0.25 - 4.0 * eta) / (4.0 * eta) > 0.3
    melt = float(rm.bulk_viscosity(eta, 1.0))
    assert melt == pytest.approx(4.0 / 3.0 * eta * rm.V_FLOOR, rel=1e-12)
    assert 0.0 < melt < 1e-12 * eta
    solid = float(rm.bulk_viscosity(eta, 0.0))
    assert np.isfinite(solid) and solid > 1e14 * eta
    v = np.linspace(0.05, 0.95, 10)
    assert np.all(rm.bulk_viscosity(eta, v) <= 4.0 / 3.0 * 1e22 * (1 - v) / v)

    def figure():
        import matplotlib.pyplot as plt

        x = np.logspace(-3, np.log10(0.99), 200)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog(x, rm.bulk_viscosity(eta, x) / eta, label='Code')
        ax.loglog(x, 4.0 / 3.0 / x, '--', label=r'Taylor dilute, $(4/3)\,\eta/v$')
        ax.loglog([0.25], [4.0], 'o', mfc='none', ms=9, label=r'Pinned, $4\eta$ at $v$ = 0.25')
        ax.set_xlabel('Melt volume fraction $v$')
        ax.set_ylabel(r'Bulk viscosity / shear viscosity, $\zeta/\eta$')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'rheology_prf_bulk_viscosity')


@pytest.mark.physics_invariant
def test_hs_bounds_bracket_and_meet_at_end_members():
    """HS shear bounds: lower <= upper, both equal mu_sol at v = 0 and mu_liq at v = 1."""
    v = np.linspace(0.0, 1.0, 11)
    lo, hi = rm.hs_shear_bounds(v, 300e9, 120e9, 150e9, G_INF)
    assert np.all(lo <= hi * (1 + 1e-12))
    assert (lo[0], hi[0]) == (pytest.approx(120e9), pytest.approx(120e9))
    assert (lo[-1], hi[-1]) == (pytest.approx(G_INF), pytest.approx(G_INF))
    kd, mud = rm.hs_void_upper(np.array([0.0, 1.0]), 300e9, 120e9)
    assert (kd[0], mud[0]) == (pytest.approx(300e9), pytest.approx(120e9))
    assert (kd[1], mud[1]) == (pytest.approx(0.0, abs=1e-3), pytest.approx(0.0, abs=1e-3))
    # inside the range the empty-pore shear bound is the upper HS bound with a void
    # (kappa = mu = 0) second phase; the linear (1 - v) mu_sol is 27 % stiffer at v = 0.3
    v_mid = np.array([0.1, 0.3, 0.6])
    _, mu_void = rm.hs_void_upper(v_mid, 300e9, 120e9)
    with np.errstate(divide='ignore', invalid='ignore'):  # the lower bound is 0/0 here
        _, hi_void = rm.hs_shear_bounds(v_mid, 300e9, 120e9, 0.0, 0.0)
    np.testing.assert_allclose(mu_void, hi_void, rtol=1e-12)
    assert (1 - 0.3) * 120e9 > 1.2 * mu_void[1]


# ============================================================================
# Kervazo et al. (2021) fits
# ============================================================================

# Kervazo et al. (2021, A&A 650, A72) Table 3: (dotl, delta, xi, gamma, phi_*), phi_* the
# critical crystal fraction
KERVAZO_TABLE3 = {
    'visc': (1.0, 25.7, 1.17e-9, 5.0, 0.569),
    'shear': (10.0, 2.10, 7.08e-7, 5.0, 0.597),
    'bulk': (1e9, 2.62, 0.102, 5.0, 0.712),
}


def _costa(crystal, dotl, delta, xi, gamma, phi_c):
    """Costa et al. (2009) relative law in the crystal fraction, written out independently."""
    from scipy.special import erf

    theta = crystal / phi_c
    f = (1.0 - xi) * erf(np.sqrt(np.pi) / (2.0 * (1.0 - xi)) * theta * (1.0 + theta**gamma))
    return dotl * (1.0 + theta**delta) / (1.0 - f) ** (2.5 * phi_c)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('which', ['visc', 'shear', 'bulk'])
def test_kervazo_table3_critical_crystal_fraction(which, validation_plot):
    """Kervazo et al. (2021) Table 3 enters as the critical crystal fraction phi_*.

    The law takes the melt fraction, so it must equal the Costa et al. (2009) form in the
    crystal fraction 1 - phi with critical fraction phi_*. For pure melt it returns the
    melt reference value (the analytical limit Theta = 0). Reading phi_* as a critical melt
    fraction instead moves the value at phi = 0.5 by a factor of at least 2.6 for every
    channel, far outside the 1e-10 tolerance.
    """
    dotl, delta, xi, gamma, phi_c = KERVAZO_TABLE3[which]
    par = {'visc': rm.par_visc, 'shear': rm.par_shear, 'bulk': rm.par_bulk}[which]
    assert par.phist == pytest.approx(1.0 - phi_c, rel=1e-12)
    phi = np.array([0.0, 0.1, 0.3, 0.5, 0.8])
    expected = _costa(1.0 - phi, dotl, delta, xi, gamma, phi_c)
    np.testing.assert_allclose(rm.eval_rheoparam(phi, which), expected, rtol=1e-10)
    assert rm.eval_rheoparam(1.0, which) == pytest.approx(dotl, rel=1e-12)
    swapped = _costa(0.5, dotl, delta, xi, gamma, 1.0 - phi_c)
    ratio = swapped / rm.eval_rheoparam(0.5, which)
    assert max(ratio, 1.0 / ratio) > 2.5

    def figure():
        import matplotlib.pyplot as plt

        x = np.linspace(0.0, 1.0, 201)
        unit = {'visc': 'Viscosity [Pa s]', 'shear': 'Shear modulus [Pa]'}
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.semilogy(x, rm.eval_rheoparam(x, which), label='Code')
        ax.semilogy(phi, expected, 'o', mfc='none', ms=9, label=r'Costa form, Table 3 $\phi_*$')
        # the swapped reading, shown where its crystal fraction is below its critical one
        sub = 1.0 - x < 1.0 - phi_c
        wrong = _costa(1.0 - x[sub], dotl, delta, xi, gamma, 1.0 - phi_c)
        ax.semilogy(x[sub], wrong, '--', label=r'$\phi_*$ read as a melt fraction')
        ax.axvline(1.0 - phi_c, ls=':', label=f'phist = {1.0 - phi_c:.3f}')
        ax.set_xlabel(r'Melt fraction $\phi$')
        ax.set_ylabel(unit.get(which, 'Bulk modulus [Pa]'))
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, f'rheology_prf_kervazo_{which}')


@pytest.mark.physics_invariant
def test_kervazo_solid_branch_and_monotonic_fall():
    """All channels are positive, fall with melt fraction and span many decades for eta.

    At phi = 0 every channel lies above its melt reference; eta(0) of about 1e19 Pa s
    excludes a regression that returns the melt value 1 Pa s.
    """
    phis = np.linspace(0.0, 1.0, 21)
    for which in ('visc', 'shear', 'bulk'):
        vals = rm.eval_rheoparam(phis, which)
        assert np.all(vals > 0.0)
        assert np.all(np.diff(vals) <= 0.0), f'{which} must not rise with melt fraction'
    assert rm.eval_rheoparam(0.0, 'visc') > 1e18
    assert rm.eval_rheoparam(0.0, 'shear') > 100.0 * rm.par_shear.dotl
    assert rm.eval_rheoparam(0.0, 'bulk') > rm.par_bulk.dotl


def test_kervazo_invalid_channel_raises():
    """An unknown or empty channel name raises; the valid channels stay finite."""
    with pytest.raises(ValueError, match='Invalid rheological parameter'):
        rm.eval_rheoparam(0.3, 'this_is_not_a_channel')
    with pytest.raises(ValueError):
        rm.eval_rheoparam(0.3, '')
    for which in ('visc', 'shear', 'bulk'):
        val = rm.eval_rheoparam(0.3, which)
        assert np.isfinite(val) and val > 0.0


@pytest.mark.physics_invariant
def test_update_rheology_kervazo_sets_interior_arrays():
    """The Kervazo profile sets the shear and bulk moduli per layer and the bulk viscosity
    eta / phi; as one-phase fits it leaves the drained and melt bulk moduli at
    zero in every layer, replacing any earlier profile.

    The viscosity array is left as given; in a solid layer (phi = 0) the bulk viscosity
    stays finite through the 1e-15 floor.
    """
    phi = np.array([0.0, 0.2, 0.6, 1.0])
    visc = np.array([1e21, 1e17, 1e3, 1.0])
    # earlier two-phase profiles (e.g. a previous step), which the fits must not keep
    interior = types.SimpleNamespace(
        phi=phi, visc=visc.copy(), shear=np.zeros(4), bulk=np.zeros(4),
        bulkd=np.full(4, 2e11), bulk_liq=np.full(4, 1e9),
    )  # fmt: skip
    rm.update_rheology_kervazo(interior)
    for name in ('bulkd', 'bulk_liq'):
        profile = np.asarray(getattr(interior, name))
        assert profile.shape == phi.shape, name
        np.testing.assert_array_equal(profile, 0.0, err_msg=name)
    np.testing.assert_allclose(interior.shear, rm.eval_rheoparam(phi, 'shear'), rtol=1e-12)
    np.testing.assert_allclose(interior.bulk, rm.eval_rheoparam(phi, 'bulk'), rtol=1e-12)
    assert interior.bulk[-1] == pytest.approx(rm.par_bulk.dotl, rel=1e-12)
    np.testing.assert_allclose(interior.visc, visc)
    np.testing.assert_allclose(interior.bulk_visc[1:], visc[1:] / phi[1:], rtol=1e-12)
    assert np.isfinite(interior.bulk_visc[0]) and interior.bulk_visc[0] > 1e14 * visc[0]
    assert interior.shear[-1] == pytest.approx(rm.par_shear.dotl, rel=1e-12)


@pytest.mark.physics_invariant
def test_update_viscosity_kervazo_follows_melt_fraction():
    """The dummy-interior viscosity falls from the solid value to the 1 Pa s melt value."""
    interior = types.SimpleNamespace(phi=np.array([0.0, 0.3, 1.0]), visc=np.zeros(3))
    rm.update_viscosity_kervazo(interior)
    np.testing.assert_allclose(
        interior.visc, rm.eval_rheoparam(interior.phi, 'visc'), rtol=1e-12
    )
    assert interior.visc[0] / interior.visc[1] > 1e3
    assert interior.visc[-1] == pytest.approx(1.0, rel=1e-12)


# ============================================================================
# Nur et al. (1998) critical-porosity model
# ============================================================================


def _nur_inputs(v, v_crit=0.45):
    """Melt mass fractions for the volume fractions ``v`` and the end members of ``EM``."""
    phi = v * EM['rho_liq'] / (v * EM['rho_liq'] + (1.0 - v) * EM['rho_sol'])
    return phi, _em(len(v))


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_nur_modified_voigt_matches_paper_formula(validation_plot):
    """Nur et al. (1998, p. 361): K_eff = (1 - v/v_c) K_s + (v/v_c) K_c, K_c = Reuss at v_c.

    At v = 0.15, v_c = 0.45 the bulk modulus is 2/3 K_s + 1/3 K_c; the plain Voigt
    average (1 - v) K_s + v K_l, which ignores the critical porosity, is 3 % higher. The
    shear modulus of a melt of vanishing rigidity is (1 - v/v_c) mu_s, to 1e-8 relative.
    """
    v = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 1.0])
    phi, em = _nur_inputs(v)
    em['mu_liq'] = np.full(v.size, 1e-3)
    out = rm.nur_effective_moduli(phi, em, 0.45)
    k_c = 1.0 / (0.55 / EM['kappa_sol'] + 0.45 / EM['kappa_liq'])
    expect_k = np.where(
        v <= 0.45,
        (1 - v / 0.45) * EM['kappa_sol'] + v / 0.45 * k_c,
        1.0 / ((1 - v) / EM['kappa_sol'] + v / EM['kappa_liq']),
    )
    np.testing.assert_allclose(out['bulk'], expect_k, rtol=1e-12)
    np.testing.assert_allclose(
        out['shear'][:4], np.maximum(1 - v[:4] / 0.45, 0.0) * EM['mu_sol'], rtol=1e-6, atol=1.0
    )
    voigt = (1 - v[1]) * EM['kappa_sol'] + v[1] * EM['kappa_liq']
    assert voigt / out['bulk'][1] > 1.03
    assert out['bulk'][3] == pytest.approx(k_c, rel=1e-12)  # continuous at v_c
    assert out['shear'][-1] < 1e-2 * EM['mu_sol']

    def figure():
        import matplotlib.pyplot as plt

        x = np.linspace(0.0, 1.0, 201)
        phi_x, em_x = _nur_inputs(x)
        em_x['mu_liq'] = np.full(x.size, 1e-3)
        dense = rm.nur_effective_moduli(phi_x, em_x, 0.45)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, dense['bulk'] / 1e9, label='Bulk modulus (code)')
        ax.plot(x, dense['shear'] / 1e9, label='Shear modulus (code)')
        ax.plot(v, expect_k / 1e9, 'o', mfc='none', ms=9, label='Nur et al. (1998), p. 361')
        ax.plot(x, ((1 - x) * EM['kappa_sol'] + x * EM['kappa_liq']) / 1e9, '--',
                label='Plain Voigt average')  # fmt: skip
        ax.axvline(0.45, ls=':', label='$v_c$ = 0.45')
        ax.set_xlabel('Melt volume fraction $v$')
        ax.set_ylabel('Modulus [GPa]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'rheology_prf_nur_modified_voigt')


@pytest.mark.physics_invariant
def test_nur_shear_below_critical_fraction_reaches_the_hs_bound_at_v_c():
    """Below v_c the suspension shear modulus runs linearly in x = v/v_c from the solid
    modulus to the HS lower bound at v_c, computed here in the closed form of Berryman
    (1995) with the finite melt modulus of EM (mu_l = 10 GPa).

    At v = 0.1, 0.2, 0.3 and v_c = 0.45 that is 100.0, 79.9 and 59.8 GPa. Ending the line at
    the melt modulus instead, or taking the bound at v rather than at v_c, moves the value
    at v = 0.3 by more than 8 GPa, far outside the 1e-10 tolerance.
    """
    v = np.array([0.1, 0.2, 0.3])
    phi, em = _nur_inputs(v)
    shear = rm.nur_framework_moduli(phi, em, 0.45)['shear']
    mu_s, mu_l, k_l = EM['mu_sol'], EM['mu_liq'], EM['kappa_liq']
    zeta = mu_l / 6.0 * (9.0 * k_l + 8.0 * mu_l) / (k_l + 2.0 * mu_l)

    def hs_lower(frac):
        return 1.0 / ((1 - frac) / (mu_s + zeta) + frac / (mu_l + zeta)) - zeta

    x = v / 0.45
    expect = (1 - x) * mu_s + x * hs_lower(0.45)
    np.testing.assert_allclose(shear, expect, rtol=1e-10)
    np.testing.assert_allclose(shear / 1e9, [99.95, 79.90, 59.84], atol=0.01)
    assert np.all(np.diff(shear) < 0.0) and np.all(shear > hs_lower(v))
    to_melt = (1 - x) * mu_s + x * mu_l
    at_v = (1 - x) * mu_s + x * hs_lower(v)
    assert abs(shear[2] - to_melt[2]) > 8e9 and abs(shear[2] - at_v[2]) > 8e9


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_gassmann_of_nur_frame_reproduces_saturated_modified_voigt(validation_plot):
    """Biot-Gassmann saturation of the dry Nur frame returns Nur's saturated curve exactly.

    With K_d = (1 - x) K_s, x = v/v_c, alpha = x and S = v/K_l + (alpha - v)/K_s, the
    Gassmann modulus K_d + alpha^2/S equals (1 - x) K_s + x K_c algebraically. A frame
    that is not the dry limit of the modified Voigt bound (for instance one capped below
    the HS bound at v_c = 0.3) would differ; at v_c = 0.3 the HS cap is inactive.
    """
    v = np.array([0.02, 0.1, 0.2, 0.29])
    phi, em = _nur_inputs(v)
    out = rm.nur_framework_moduli(phi, em, 0.3)
    alpha = 1.0 - out['bulkd'] / EM['kappa_sol']
    assert np.all(alpha - v >= 0.0)  # Biot storativity positive
    storage = v / EM['kappa_liq'] + (alpha - v) / EM['kappa_sol']
    k_sat = out['bulkd'] + alpha**2 / storage
    ref = rm.nur_effective_moduli(phi, em, 0.3)['bulk']
    np.testing.assert_allclose(k_sat, ref, rtol=1e-10)
    assert abs(k_sat[1] - ((1 - v[1]) * EM['kappa_sol'] + v[1] * EM['kappa_liq'])) > 1e9
    # frames between empty and grain-stiff (0 < K_d < K_s), where Gassmann stiffens the frame
    assert np.all((out['bulkd'] > 0.0) & (out['bulkd'] < EM['kappa_sol']))
    # a storativity with the porosity (1 - v) in place of alpha - v is 46 GPa softer at v = 0.1
    wrong = out['bulkd'] + alpha**2 / (v / EM['kappa_liq'] + (1 - v) / EM['kappa_sol'])
    assert k_sat[1] - wrong[1] > 1e10

    def figure():
        import matplotlib.pyplot as plt

        x = np.linspace(0.0, 0.3, 121)
        phi_x, em_x = _nur_inputs(x)
        frame = rm.nur_framework_moduli(phi_x, em_x, 0.3)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, rm.nur_effective_moduli(phi_x, em_x, 0.3)['bulk'] / 1e9,
                label='Saturated modified Voigt')  # fmt: skip
        ax.plot(x, frame['bulkd'] / 1e9, '-.', label='Dry frame $K_d$')
        ax.plot(v, k_sat / 1e9, 'o', mfc='none', ms=9, label='Gassmann of the frame')
        ax.plot(v, wrong / 1e9, 'x', label=r'Storativity with $1 - v$')
        ax.set_xlabel('Melt volume fraction $v$ ($v_c$ = 0.3)')
        ax.set_ylabel('Bulk modulus [GPa]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'rheology_prf_gassmann_nur')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('v_crit', [0.3, 0.45, 0.6], ids=['vc_0.3', 'vc_0.45', 'vc_0.6'])
def test_nur_frame_inside_hashin_shtrikman_bounds_and_monotonic(v_crit):
    """Frame moduli respect the HS bounds (the scaled linear law alone exceeds the empty-pore
    upper bound by 3 % at v_c = 0.45 and 15 % at 0.6), fall with melt, and vanish past v_c.
    """
    v = np.linspace(0.0, 1.0, 101)
    phi, em = _nur_inputs(v)
    out = rm.nur_framework_moduli(phi, em, v_crit)
    k_hi, mu_hi_void = rm.hs_void_upper(v, EM['kappa_sol'], EM['mu_sol'])
    lo, hi = rm.hs_shear_bounds(v, EM['kappa_sol'], EM['mu_sol'], EM['kappa_liq'], EM['mu_liq'])
    assert np.all(out['bulkd'] <= k_hi * (1 + 1e-12)) and np.all(out['bulkd'] >= 0.0)
    assert np.all(out['shear'] >= lo * (1 - 1e-12)) and np.all(out['shear'] <= hi * (1 + 1e-12))
    assert np.all(np.diff(out['bulkd']) <= 1e-9 * EM['kappa_sol'])
    assert np.all(np.diff(out['shear']) <= 1e-9 * EM['mu_sol'])
    np.testing.assert_array_equal(out['bulkd'][v >= v_crit], 0.0)
    assert out['bulkd'][0] == pytest.approx(EM['kappa_sol'], rel=1e-12)
    assert out['shear'][0] == pytest.approx(EM['mu_sol'], rel=1e-12)
    uncapped = (1 - v / v_crit).clip(0) * EM['kappa_sol']
    assert (v_crit < 0.4) or np.any(
        uncapped > k_hi * (1 + 1e-6)
    )  # the cap is what holds the bound


@pytest.mark.physics_invariant
def test_nur_suspension_shear_is_hs_lower_bound_of_the_melt():
    """Beyond v_c the shear modulus is the HS lower bound of the melt (not Reuss, which is
    22 % lower at v = 0.7 and 32 % at v_c), is continuous at v_c, and follows the melt modulus.
    """
    v = np.array([0.449999, 0.450001, 0.7])
    phi, em = _nur_inputs(v)
    out = rm.nur_framework_moduli(phi, em, 0.45)
    lo, _ = rm.hs_shear_bounds(v, EM['kappa_sol'], EM['mu_sol'], EM['kappa_liq'], EM['mu_liq'])
    np.testing.assert_allclose(out['shear'][1:], lo[1:], rtol=1e-12)
    assert out['shear'][0] == pytest.approx(out['shear'][1], rel=1e-4)
    reuss = 1.0 / ((1 - v[2]) / EM['mu_sol'] + v[2] / EM['mu_liq'])
    assert out['shear'][2] > 1.25 * reuss  # Reuss is 22 % below the bound at v = 0.7
    em_soft = {k: np.array(x) for k, x in em.items()}
    em_soft['mu_liq'] = np.full(3, 10.0)
    soft = rm.nur_framework_moduli(phi, em_soft, 0.45)
    assert soft['shear'][2] < 1e-6 * out['shear'][2]  # Kervazo-like 10 Pa melt: soft suspension


def test_nur_rejects_bad_critical_fraction_and_end_members():
    """v_crit outside (0, 1) and a missing or non-positive end member raise ValueError."""
    phi, em = _nur_inputs(np.array([0.1, 0.2]))
    good = rm.nur_framework_moduli(
        phi, em, 0.45
    )  # the same inputs are accepted for a valid v_c
    assert np.all(good['bulkd'] > 0.0) and np.all(good['bulkd'] < EM['kappa_sol'])
    assert np.all(good['shear'] > EM['mu_liq'])
    for bad in (0.0, 1.0, np.nan, 1.5):
        with pytest.raises(ValueError, match='v_crit'):
            rm.nur_framework_moduli(phi, em, bad)
        with pytest.raises(ValueError, match='v_crit'):
            rm.nur_effective_moduli(phi, em, bad)
    em['mu_liq'][0] = 0.0
    with pytest.raises(ValueError, match='mu_liq'):
        rm.nur_framework_moduli(phi, em, 0.45)


def test_nur_critical_volume_fraction_needs_a_configured_value():
    """The critical fraction is required: no sandstone default is assumed for the mush."""
    from proteus.config._interior import MushRheology

    def _cfg(**kw):
        rh = types.SimpleNamespace(**kw) if kw else MushRheology()
        return types.SimpleNamespace(interior_energetics=types.SimpleNamespace(rheology=rh))

    assert rm.nur_critical_volume_fraction(_cfg(nur_critical_melt_volume_fraction=0.4)) == (
        pytest.approx(0.4)
    )
    assert rm.nur_critical_volume_fraction(_cfg(nur_critical_melt_volume_fraction=0.05)) == (
        pytest.approx(0.05)
    )  # cracked igneous rock, Nur et al. Table 1
    with pytest.raises(ValueError, match='nur_critical_melt_volume_fraction'):
        rm.nur_critical_volume_fraction(_cfg())
    with pytest.raises(ValueError, match='strictly between'):
        rm.nur_critical_volume_fraction(_cfg(nur_critical_melt_volume_fraction=1.0))


def test_rheology_errors_write_status_code_by_cause(tmp_path):
    """Before raising, configuration errors write status 20 and invalid end members (layers
    outside the PALEOS data) write 21; without run directories nothing is written.

    The Kervazo fits reject an unknown channel with 20, and the error message names the
    channel as given (no stray prefix).
    """
    from proteus.config._interior import MushRheology
    from proteus.utils.helper import STATUS_MISSING, ReadStatus

    def _cfg(**kw):
        rh = types.SimpleNamespace(**kw) if kw else MushRheology()
        return types.SimpleNamespace(interior_energetics=types.SimpleNamespace(rheology=rh))

    phi, em = _nur_inputs(np.array([0.1, 0.2]))
    em_nan = {k: np.array(x, float) for k, x in em.items()}
    em_nan['kappa_liq'][1] = np.nan  # a layer where the liquid table has no data
    cases = [
        (20, 'nur_critical', lambda d: rm.nur_critical_volume_fraction(_cfg(), d)),
        (
            20,
            'strictly between',
            lambda d: rm.nur_critical_volume_fraction(
                _cfg(nur_critical_melt_volume_fraction=1.0), d
            ),
        ),
        (20, 'v_crit', lambda d: rm.nur_framework_moduli(phi, em, 0.0, d)),
        (20, 'v_crit', lambda d: rm.nur_effective_moduli(phi, em, 1.5, d)),
        (21, 'kappa_liq', lambda d: rm.nur_framework_moduli(phi, em_nan, 0.45, d)),
        (20, "'elastic'", lambda d: rm.eval_rheoparam(0.3, 'elastic', d)),
    ]
    for k, (code, msg, call) in enumerate(cases):
        out = tmp_path / f'run{k}'
        with pytest.raises(ValueError, match=msg):
            call({'output': str(out)})
        assert ReadStatus(out) == code, msg
        with pytest.raises(ValueError, match=msg):
            call(None)
    assert ReadStatus(tmp_path) == STATUS_MISSING
    # the same inputs with a valid v_c pass and write nothing
    out = rm.nur_framework_moduli(phi, em, 0.45, {'output': str(tmp_path / 'ok')})
    assert np.all(out['shear'] > 0.0)
    assert ReadStatus(tmp_path / 'ok') == STATUS_MISSING


def test_liquidus_temperature_uses_the_paleos_liquidus(monkeypatch):
    """The crystal cap asks Zalmoxis for its 'PALEOS-liquidus' curve and returns it in the
    shape of the pressure input, here with that curve replaced by its Fei et al. (2021)
    branch, 6000 K (P / 140 GPa)^0.26.

    At 140 GPa that is 6000 K exactly and at 25 GPa 3834 K: the curve comes back
    unchanged, not replaced by a constant or another branch (0.33 would give 3398 K). The
    formula itself is checked against Zalmoxis in the test below.
    """
    import sys

    asked = []

    def _curve(curve_id):
        asked.append(curve_id)
        return lambda p: np.where(
            p > 0, 6000.0 * (np.atleast_1d(p) / 140e9) ** 0.26, 0.0
        )  # the Fei et al. (2021) branch

    fake = types.SimpleNamespace(get_melting_curve_function=_curve)
    monkeypatch.setitem(sys.modules, 'zalmoxis.melting_curves', fake)
    t = rm.liquidus_temperature(np.array([25e9, 140e9]))
    assert asked == ['PALEOS-liquidus']
    assert t.shape == (2,)
    assert t[1] == pytest.approx(6000.0, rel=1e-12)
    assert t[0] == pytest.approx(6000.0 * (25.0 / 140.0) ** 0.26, rel=1e-12)
    assert abs(t[0] - 6000.0 * (25.0 / 140.0) ** 0.33) > 300.0
    scalar = rm.liquidus_temperature(140e9)
    assert np.shape(scalar) == () and float(scalar) == pytest.approx(6000.0)
    assert float(rm.liquidus_temperature(0.0)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.physics_invariant
def test_liquidus_temperature_is_the_zalmoxis_paleos_liquidus():
    """With Zalmoxis installed, the cap is its PALEOS liquidus: Belonoshko et al. (2005),
    1831 K (1 + P / 4.6 GPa)^0.33, below 2.55 GPa and Fei et al. (2021), 6000 K
    (P / 140 GPa)^0.26, above, rising with pressure across the change of branch.

    1 GPa gives 1954 K and 140 GPa 6000 K; using either branch on the wrong side of
    2.55 GPa changes the 1 GPa value by more than 100 K.
    """
    pytest.importorskip('zalmoxis')
    p = np.array([1e9, 2.5e9, 2.6e9, 25e9, 140e9])
    t = rm.liquidus_temperature(p)
    belonoshko = 1831.0 * (1.0 + 1.0 / 4.6) ** 0.33
    assert t[0] == pytest.approx(belonoshko, rel=1e-9)
    assert t[3] == pytest.approx(6000.0 * (25.0 / 140.0) ** 0.26, rel=1e-9)
    assert t[4] == pytest.approx(6000.0, rel=1e-9)
    assert abs(t[0] - 6000.0 * (1.0 / 140.0) ** 0.26) > 100.0
    assert np.all(np.diff(t) > 0.0)
    assert np.shape(rm.liquidus_temperature(140e9)) == ()


def _tides_orbit(module, solid=None, fluid=None):
    """Orbit config stand-in with the tides module and the Obliqua solid and fluid models."""
    return types.SimpleNamespace(
        module=module, obliqua=types.SimpleNamespace(module_solid=solid, module_fluid=fluid)
    )


@pytest.mark.parametrize(
    ('orbit', 'two_phase'),
    [
        (('obliqua', 'solid1d-mush-relax', 'fluid0d'), True),
        (('obliqua', 'solid1d', 'fluid1d-relax'), True),
        (('obliqua', 'solid1d-relax', 'fluid0d'), False),
        (('lovepy', None, None), False),
    ],
    ids=['mush_solver', 'column_fluid_solver', 'one_phase_solver', 'lovepy'],
)
@pytest.mark.physics_invariant
def test_update_rheology_nur_bulk_is_grain_or_saturated_by_solver(
    monkeypatch, orbit, two_phase
):
    """The two-phase Obliqua solvers take the grain modulus as ``bulk`` and add the melt
    themselves; the one-phase solvers and LovePy take the saturated modulus of the modified
    Voigt bound (Nur et al. 1998): K_s in the solid, (1 - v/v_c) K_s + (v/v_c) K_c below
    v_c and the Reuss average above, K_c the Reuss average at v_c.

    With K_s = 300 and K_l = 150 GPa the saturated modulus of a layer at v = 0.24 is
    0.84 K_s, so passing the grain modulus to a one-phase solver is 20 % too stiff.
    """
    from proteus.config._interior import MushRheology

    v_c = 0.45
    interior = types.SimpleNamespace(
        phi=np.array([0.0, 0.2, 0.9]),
        pres=np.full(3, 25e9),
        temp=np.full(3, 3000.0),
        visc=np.array([1e21, 1e15, 1e2]),
    )
    cfg = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(
            rheology=MushRheology(nur_critical_melt_volume_fraction=v_c)
        ),
        orbit=_tides_orbit(*orbit),
    )

    class _Mush:
        def endmembers(self, pres, temp, t_solid_max=None):
            return _em(len(pres))

    monkeypatch.setattr(rm.rpal, 'table_paths', lambda dirs: {'solid': 's', 'liquid': 'l'})
    monkeypatch.setattr(rm.rpal, 'load_mush', lambda s, l, dirs: _Mush())
    monkeypatch.setattr(rm, 'liquidus_temperature', lambda p: np.full(len(p), 3300.0))
    assert rm.tides_solve_two_phase(cfg) is two_phase
    rm.update_rheology_nur(interior, cfg, None)

    k_s, k_l = EM['kappa_sol'], EM['kappa_liq']
    v = rm.volume_fraction(interior.phi, EM['rho_sol'], EM['rho_liq'])
    k_c = 1.0 / ((1.0 - v_c) / k_s + v_c / k_l)
    saturated = np.where(
        v <= v_c,
        (1.0 - v / v_c) * k_s + (v / v_c) * k_c,
        1.0 / ((1.0 - v) / k_s + v / k_l),
    )
    expect = np.full(3, k_s) if two_phase else saturated
    np.testing.assert_allclose(interior.bulk, expect, rtol=1e-12)
    # the solid layer is K_s either way; the mush and melt layers tell the two apart
    assert interior.bulk[0] == pytest.approx(k_s, rel=1e-12)
    assert saturated[1] < 0.9 * k_s and k_l < saturated[2] < k_s
    # the drained frame and the melt modulus do not depend on the solver
    assert interior.bulkd[1] < saturated[1]
    np.testing.assert_allclose(interior.bulk_liq, k_l)


def test_update_rheology_nur_sets_interior_arrays(monkeypatch):
    """update_rheology_nur fills shear, grain and drained bulk, melt bulk and bulk viscosity.

    The PALEOS solid and liquid tables are loaded once and queried at the layers' own
    pressures and temperatures; their melt shear modulus is used as it is.
    """
    from proteus.config._interior import MushRheology

    interior = types.SimpleNamespace(
        phi=np.array([0.0, 0.2, 0.9]),
        pres=np.full(3, 25e9),
        temp=np.full(3, 3000.0),
        visc=np.array([1e21, 1e15, 1e2]),
    )
    cfg = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(
            rheology=MushRheology(nur_critical_melt_volume_fraction=0.45)
        ),
        orbit=_tides_orbit('obliqua', 'solid1d-mush-relax', 'fluid0d'),
    )
    loaded, queried = [], []

    class _Mush:
        def endmembers(self, pres, temp, t_solid_max=None):
            queried.append((np.asarray(pres), np.asarray(temp), t_solid_max))
            return _em(len(pres))

    paths = {'solid': 'solid.dat', 'liquid': 'liquid.dat'}
    run = {'output': '/nonexistent/run'}
    monkeypatch.setattr(rm.rpal, 'table_paths', lambda dirs: paths)
    monkeypatch.setattr(
        rm.rpal, 'load_mush', lambda s, l, dirs: loaded.append((s, l, dirs)) or _Mush()
    )
    liquidus = np.array([3100.0, 3200.0, 3300.0])
    monkeypatch.setattr(rm, 'liquidus_temperature', lambda p: liquidus[: len(p)])
    rm.update_rheology_nur(interior, cfg, run)
    assert loaded == [('solid.dat', 'liquid.dat', run)]  # run directories passed down
    assert len(queried) == 1  # one table query per call, for all layers at once
    np.testing.assert_allclose(queried[0][0], interior.pres, rtol=0)
    np.testing.assert_allclose(queried[0][1], interior.temp, rtol=0)
    np.testing.assert_allclose(queried[0][2], liquidus, rtol=0)  # crystals capped there
    # the melt shear modulus of the tables is passed through: the Nur shear modulus of the
    # melt-rich layer (v above v_c) is the Hashin-Shtrikman lower bound with that mu_liq
    v_rich = rm.volume_fraction(0.9, EM['rho_sol'], EM['rho_liq'])
    lo, _ = rm.hs_shear_bounds(
        v_rich, EM['kappa_sol'], EM['mu_sol'], EM['kappa_liq'], EM['mu_liq']
    )
    assert interior.shear[2] == pytest.approx(lo, rel=1e-12)
    v = rm.volume_fraction(interior.phi, EM['rho_sol'], EM['rho_liq'])
    # the tides take the melt volume fraction: above the mass fraction for a lighter melt
    np.testing.assert_allclose(interior.porosity, v, rtol=1e-12)
    assert interior.porosity[1] > 1.1 * interior.phi[1]
    assert interior.bulkd[0] == pytest.approx(EM['kappa_sol'], rel=1e-12)
    assert interior.bulkd[1] < interior.bulkd[0]
    np.testing.assert_array_equal(interior.bulkd[2], 0.0)
    assert interior.shear[0] == pytest.approx(EM['mu_sol'], rel=1e-12)
    np.testing.assert_allclose(interior.bulk, EM['kappa_sol'])
    np.testing.assert_allclose(interior.bulk_liq, EM['kappa_liq'])
    np.testing.assert_allclose(
        interior.bulk_visc[1:], 4 / 3 * interior.visc[1:] * (1 - v[1:]) / v[1:], rtol=1e-12
    )


# ----------------------------------------------------------------------------
# warn_tidal_rheology: warnings at the start of a run with tides
# ----------------------------------------------------------------------------


def _warn_cfg(prf, tides='obliqua', module='aragog', loc=0.4, wid=0.2, v_c=0.6, ptw=0.1):
    """Config with the tides module, interior module, viscosity transition and profile."""
    rheology = types.SimpleNamespace(nur_critical_melt_volume_fraction=v_c)
    ie = types.SimpleNamespace(
        module=module, rheology_elastic_prf=prf, rfront_loc=loc, rfront_wid=wid,
        phase_transition_width=ptw, rheology=rheology,
    )  # fmt: skip
    return types.SimpleNamespace(
        orbit=types.SimpleNamespace(module=tides), interior_energetics=ie
    )


def test_kervazo_warns_about_the_relaxed_melt_shear_modulus(caplog, monkeypatch):
    """With tides that read the moduli, the Kervazo fits warn that their melt shear modulus
    (10 Pa) is the relaxed one, while the viscoelastic laws take the unrelaxed modulus near
    1e10 Pa; "nur" is offered only once its tables are available. Without such tides
    nothing is printed."""
    import logging

    with caplog.at_level(logging.WARNING, logger=rm.log.name):
        msgs = rm.warn_tidal_rheology(_warn_cfg('kervazo', loc=0.2, wid=0.1))
    assert len(msgs) == 1 and 'relaxed modulus' in msgs[0] and '10 Pa' in msgs[0]
    assert '1e10 Pa' in msgs[0] and 'nur' not in msgs[0]
    monkeypatch.setattr('proteus.config._config.NUR_TABLES_AVAILABLE', True)
    later = rm.warn_tidal_rheology(_warn_cfg('kervazo', loc=0.2, wid=0.1))
    assert 'rheology_elastic_prf = "nur"' in later[0]
    monkeypatch.undo()
    assert caplog.records and caplog.records[0].levelno == logging.WARNING
    for tides in ('dummy', None):
        assert rm.warn_tidal_rheology(_warn_cfg('kervazo', tides=tides)) == []
    assert rm.warn_tidal_rheology(_warn_cfg('kervazo', tides='lovepy', loc=0.2, wid=0.1))


@pytest.mark.parametrize(
    ('prf', 'module', 'loc', 'v_c', 'tidal_visc', 'warned', 'source'),
    [
        ('nur', 'aragog', 0.4, 0.45, 'boundary', False, ''),  # in order
        ('nur', 'aragog', 0.49, 0.45, 'boundary', False, ''),  # 0.04 above: within 0.05
        ('nur', 'aragog', 0.51, 0.45, 'boundary', True, 'rfront_loc'),  # 0.06 above
        ('nur', 'aragog', 0.4, 0.3, 'boundary', True, 'rfront_loc'),
        ('nur', 'spider', 0.51, 0.45, 'boundary', True, 'rfront_loc'),
        ('nur', 'boundary', 0.51, 0.45, 'boundary', True, 'rfront_loc'),
        ('nur', 'boundary', 0.51, 0.45, 'kervazo', False, ''),  # viscosity fixed by the fit
        ('kervazo', 'aragog', 0.4, 0.6, 'boundary', False, ''),  # defaults: 0.044 above 0.356
        ('kervazo', 'aragog', 0.41, 0.6, 'boundary', True, 'rfront_loc'),  # 0.054 above
        ('kervazo', 'aragog', 0.5, 0.6, 'boundary', True, 'rfront_loc'),  # 0.144 above
        ('kervazo', 'dummy', 0.5, 0.6, 'boundary', False, ''),  # Kervazo viscosity fit
        ('none', 'aragog', 0.5, 0.3, 'boundary', False, ''),  # no moduli, nothing to order
    ],
    ids=[
        'nur_in_order', 'nur_within_tolerance', 'nur_above_tolerance', 'nur_low_v_c',
        'nur_spider', 'nur_boundary', 'boundary_kervazo_viscosity', 'kervazo_defaults',
        'kervazo_above_tolerance',
        'kervazo_centre_0p5', 'kervazo_dummy_fits', 'no_moduli',
    ],
)  # fmt: skip
def test_ordering_of_the_critical_melt_fractions_is_checked(
    prf, module, loc, v_c, tidal_visc, warned, source
):
    """The viscosity blend centre rfront_loc must not lie more than ORDER_TOL above the melt
    fraction at which the moduli lose the crystal framework (the Nur critical fraction, or
    log-midpoint 0.356 of the Kervazo shear fit); otherwise the run warns, naming both
    sources and the tolerance. A viscosity from the Kervazo fit has no setting to order and
    is not checked. The blend width does not enter."""
    assert rm.ORDER_TOL == pytest.approx(0.05, abs=1e-12)
    # log-midpoint of the shear fit, well below its phist = 0.403 (the onset of the law)
    assert rm.kervazo_log_midpoint('shear') == pytest.approx(0.3562, abs=2e-4)
    assert abs(rm.kervazo_log_midpoint('shear') - rm.par_shear.phist) > 0.04
    rigidity_source = {
        'nur': 'nur_critical_melt_volume_fraction',
        'kervazo': 'Kervazo et al. (2021) shear fit',
    }.get(prf)
    cfg = _warn_cfg(prf, module=module, loc=loc, wid=0.2, v_c=v_c)
    cfg.interior_energetics.boundary = types.SimpleNamespace(tidal_viscosity=tidal_visc)
    msgs = rm.warn_tidal_rheology(cfg)
    ordering = [m for m in msgs if 'crystal framework' in m]
    assert bool(ordering) is warned
    if warned:
        assert f'({source})' in ordering[0] and f'{loc:.3g}' in ordering[0]
        assert rigidity_source in ordering[0] and 'more than 0.05' in ordering[0]
        assert 'lost its rigidity while its viscosity is still solid-like' in ordering[0]
        # the mass-versus-volume caveat belongs to the Nur critical fraction only
        assert ('volume fraction' in ordering[0]) is (prf == 'nur')
    cfg.interior_energetics.rfront_wid = 0.9
    assert bool([m for m in rm.warn_tidal_rheology(cfg) if 'crystal framework' in m]) is warned


def _cap_case(porosity, tides='obliqua', thresh=3e-2):
    """Interior with eta = 1e18 Pa s, Kervazo bulk viscosity eta/phi, and a tides config."""
    interior = types.SimpleNamespace(
        porosity=np.asarray(porosity, float), visc=np.full(len(porosity), 1e18)
    )
    interior.bulk_visc = interior.visc / np.maximum(interior.porosity, rm.V_FLOOR)
    solid = types.SimpleNamespace(porosity_thresh=thresh)
    orbit = types.SimpleNamespace(module=tides, obliqua=types.SimpleNamespace(solid=solid))
    return interior, types.SimpleNamespace(orbit=orbit)


@pytest.mark.physics_invariant
def test_isolated_melt_has_no_compaction():
    """Below the percolation threshold the melt cannot leave its pores, so the bulk
    viscosity is (4/3) eta / V_FLOOR and the Andrade bulk modulus is elastic to about 1e-6;
    at and above the threshold the profile's own value stays. Without Obliqua, or without a
    bulk viscosity, nothing changes."""
    from math import gamma

    phi = np.array([0.0, 1e-3, 0.0299, 0.03, 0.2])
    interior, cfg = _cap_case(phi)
    before = interior.bulk_visc.copy()
    rm.limit_bulk_viscosity(interior, cfg)
    cap = 4.0 / 3.0 * 1e18 / rm.V_FLOOR
    np.testing.assert_allclose(interior.bulk_visc[:3], cap, rtol=1e-12)
    np.testing.assert_allclose(interior.bulk_visc[3:], before[3:], rtol=0)
    # eta / phi at phi = 1e-3 is 1e21: 13 orders of magnitude below the cap
    assert interior.bulk_visc[1] / before[1] > 1e12
    # Andrade loss of the capped layer at a semidiurnal frequency, kappa = 2e11 Pa
    x = 1j * 1.4e-4 * cap / 2e11
    k = 2e11 * x / (1 + x + gamma(1.3) * x**0.7)
    assert abs(k.imag) / 2e11 < 2e-6 and k.real / 2e11 == pytest.approx(1.0, abs=1e-5)
    for tides in ('lovepy', 'dummy'):
        other, ocfg = _cap_case(phi, tides=tides)
        rm.limit_bulk_viscosity(other, ocfg)
        np.testing.assert_allclose(other.bulk_visc, before, rtol=0)
    empty, ecfg = _cap_case(phi)
    empty.bulk_visc = None
    rm.limit_bulk_viscosity(empty, ecfg)
    assert empty.bulk_visc is None
