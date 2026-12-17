"""Aragog's mantle mass on the dummy structure profile against the exact shell mass.

Source: ``proteus.interior_struct.dummy.solve_dummy_structure`` writes the uniform-density
mantle profile on ``num_levels`` radii from R_c to R_p; ``aragog.mesh.pressure_eos.UserDefinedEOS``
integrates ``4 pi r^2 rho`` over it with the trapezoid rule, which is the mantle mass of an
Aragog run on the dummy structure.

Contract clauses checked:
  - the profile density times the shell volume 4/3 pi (R_p^3 - R_c^3) is the structure mantle
    M_int_struct - M_core
  - the relative error of the Aragog mass against that mantle is the trapezoid error of r^2
    on a uniform grid, eps(N) = (b - a) h^2 / (2 (b^3 - a^3)), h = (b - a)/(N - 1), for
    N = 40, 80, 160 levels, with a core of 32.5 % and of 1 % of the mass
  - the error lies below the run-time bound 1 / (N - 1)^2, and with the 1 % core above a
    quarter of it
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.utils.constants import M_earth

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

LEVELS = (40, 80, 160)


def _config(num_levels, core_frac=0.325):
    return SimpleNamespace(
        planet=SimpleNamespace(
            mass_tot=1.0,
            temperature_mode='adiabatic',
            tsurf_init=4000.0,
            tcenter_init=6000.0,
            f_accretion=0.04,
            f_differentiation=0.50,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=core_frac,
            core_frac_mode='mass',
            core_heatcap='self',
            eos_dir='PALEOS_MgSiO3',
        ),
        interior_energetics=SimpleNamespace(num_levels=num_levels, module='aragog'),
    )


def _bound(num_levels):
    """The run-time bound of ``apply_structure_mass``."""
    return 1.0 / (num_levels - 1) ** 2


def _mesh_mass_error(tmp_path, num_levels, core_frac=0.325):
    """Return (Aragog mesh mass / structure mantle - 1, eps(N)) on a solved dummy structure."""
    from aragog.mesh.pressure_eos import UserDefinedEOS

    from proteus.interior_energetics.aragog import _MeshParameters
    from proteus.interior_struct.dummy import solve_dummy_structure

    outdir = tmp_path / f'n{num_levels}_c{core_frac}'
    hf_row = {}
    solve_dummy_structure(
        _config(num_levels, core_frac), hf_row, str(outdir), mass=0.95 * M_earth
    )
    r, P, rho, g, _ = np.loadtxt(outdir / 'data' / 'zalmoxis_output.dat', unpack=True)
    assert len(r) == num_levels
    assert np.ptp(rho) == 0.0, 'the dummy mantle has one density'

    a, b = hf_row['R_core'], hf_row['R_int']
    settings = _MeshParameters(
        outer_radius=b,
        inner_radius=a,
        number_of_nodes=num_levels,
        mixing_length_profile='constant',
        core_density=hf_row['core_density'],
        eos_method=2,
    )
    settings.eos_radius, settings.eos_pressure, settings.eos_density = r, P, rho
    eos = UserDefinedEOS(settings, np.linspace(a, b, num_levels).reshape(-1, 1))
    mesh_mass = float(np.diff(eos.get_mass_within_radii(np.array([a, b])), axis=0)[0])

    mantle = hf_row['M_int_struct'] - hf_row['M_core']
    assert rho[0] * 4.0 / 3.0 * np.pi * (b**3 - a**3) == pytest.approx(mantle, rel=1e-12)
    h = (b - a) / (num_levels - 1)
    return mesh_mass / mantle - 1.0, (b - a) * h**2 / (2.0 * (b**3 - a**3))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_aragog_mass_of_the_dummy_profile_follows_the_trapezoid_law(
    tmp_path, validation_plot
):
    """The mesh-mass error equals eps(N) to 1e-6 of eps at 40, 80 and 160 levels."""
    errors, laws = zip(*(_mesh_mass_error(tmp_path, n) for n in LEVELS))
    for n, err, law in zip(LEVELS, errors, laws):
        assert err == pytest.approx(law, rel=1e-6), n
    assert all(0.0 < e < _bound(n) for n, e in zip(LEVELS, errors))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        grid = np.geomspace(30, 200, 12)
        b_a = laws[1] * 2.0 * (LEVELS[1] - 1) ** 2  # (b - a)^3 / (b^3 - a^3), from N = 80
        ax.plot(grid, b_a / (2.0 * (grid - 1) ** 2), '-', label='trapezoid error of $r^2$')
        ax.plot(LEVELS, errors, 'o', label='Aragog mesh mass')
        ax.plot(grid, 1.0 / (grid - 1) ** 2, '--', label='run-time bound')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(LEVELS, [str(n) for n in LEVELS])
        ax.minorticks_off()
        ax.set_xlabel('Mantle levels $N$')
        ax.set_ylabel('Relative mass error')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        fig.canvas.draw()
        box = ax.get_legend().get_window_extent()
        for line in ax.get_lines():
            x, y = ax.transData.transform(line.get_xydata()).T
            assert not ((box.x0 <= x) & (x <= box.x1) & (box.y0 <= y) & (y <= box.y1)).any()
        return fig

    validation_plot(figure, 'interior_struct_dummy_aragog_mesh_mass')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('num_levels', [40, 160])
def test_a_small_core_brings_the_mesh_mass_error_above_a_quarter_of_the_bound(
    tmp_path, num_levels
):
    """With a core of 1 % of the mass (R_c / R_p = 0.156) the error is eps(N), 0.30 of the bound."""
    err, law = _mesh_mass_error(tmp_path, num_levels, core_frac=0.01)
    assert err == pytest.approx(law, rel=1e-6)
    # A bound 4 times tighter would stop this planet with a false error.
    assert 0.25 < err / _bound(num_levels) < 0.5
