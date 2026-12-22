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
    quarter of it; ``apply_structure_mass`` takes the measured Aragog mass and sets the
    structure mass
  - ``rewrite_structure_profile`` refuses a row without a finite positive ``M_int_struct``,
    ``M_int``, ``M_core``, ``R_core``, ``R_int`` or ``core_density``, a row whose ``M_int`` is
    not ``M_int_struct`` (a mantle on another profile), another ``num_levels`` than the stored
    profile or snapshot, and a saved core 2e-9 off the structure at ``M_int_struct``, each
    with every file left as it was; the bitwise rewrite is in
    ``test_dummy_resume_profile_property.py``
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
    from proteus.interior_energetics.wrapper import apply_structure_mass
    from proteus.interior_struct.dummy import solve_dummy_structure

    outdir = tmp_path / f'n{num_levels}_c{core_frac}'
    hf_row = {}
    config = _config(num_levels, core_frac)
    solve_dummy_structure(config, hf_row, str(outdir), mass=0.95 * M_earth)
    r, P, rho, _, _ = np.loadtxt(outdir / 'data' / 'zalmoxis_output.dat', unpack=True)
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
    row = dict(hf_row, M_int=0.0, M_mantle=mesh_mass)
    row.update(M_mantle_liquid=0.25 * mesh_mass, M_mantle_solid=0.75 * mesh_mass)
    apply_structure_mass(config, row)
    assert row['M_int'] == pytest.approx(hf_row['M_int_struct'], rel=0)
    assert row['M_mantle'] == pytest.approx(mantle, rel=0)
    assert row['M_mantle_liquid'] == pytest.approx(0.25 * mantle, rel=1e-14)
    assert row['M_mantle_solid'] == pytest.approx(0.75 * mantle, rel=1e-14)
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


def _profile(tmp_path):
    return tmp_path / 'data' / 'zalmoxis_output.dat'


def _files(out):
    """The bytes of every file that a dummy structure solve writes to ``out/data``."""
    return {f.name: f.read_bytes() for f in sorted((out / 'data').iterdir())}


def _solved_row(out, config=None):
    """The row at 1500 yr of a structure solved at 0.95 Earth masses."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    row = {'Time': 1500.0}
    solve_dummy_structure(config or _config(80), row, str(out), mass=0.95 * M_earth)
    return row


@pytest.mark.parametrize(
    'change',
    [('core_frac', 0.3), ('core_frac', 0.325 * (1.0 + 1e-6)), ('core_frac_mode', 'radius')],
    ids=['core_frac', 'core_frac_1e-6', 'mode'],
)
def test_a_resume_with_another_core_is_refused(tmp_path, change):
    """A configuration whose core differs from the run gives another structure: refused,
    with the row and every profile file of the run left as they were."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    files = _files(tmp_path)
    config = _config(80)
    setattr(config.interior_struct, *change)
    before = dict(row)
    with pytest.raises(RuntimeError, match='core_frac or core_frac_mode differs'):
        rewrite_structure_profile(config, row, str(tmp_path))
    assert row == before
    assert _files(tmp_path) == files


@pytest.mark.parametrize('key', ['M_core', 'R_core', 'R_int', 'core_density'])
@pytest.mark.parametrize(
    ('factor', 'refused'),
    [(1.0 + 2e-9, True), (1.0 - 2e-9, True), (1.0 + 5e-10, False), (1.0 - 5e-10, False)],
)
def test_each_saved_core_value_must_match_the_structure_of_the_row(
    tmp_path, key, factor, refused
):
    """A saved M_core, R_core, R_int or core_density 2e-9 off the structure solved at
    M_int_struct refuses the resume and names the value; 5e-10 off passes. The row keeps its
    saved values in both cases."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    files = _files(tmp_path)
    row[key] *= factor
    before = dict(row)
    if refused:
        with pytest.raises(RuntimeError, match=f'gives {key} = .*M_int_struct is not the mass'):
            rewrite_structure_profile(_config(80), row, str(tmp_path))
    else:
        rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files
    assert row == before


@pytest.mark.parametrize(
    'key', ['M_int_struct', 'M_int', 'M_core', 'R_core', 'R_int', 'core_density']
)
@pytest.mark.parametrize('value', [np.nan, 0.0, -1.0, np.inf, -np.inf, None, 'missing'])
def test_a_saved_value_that_is_not_finite_and_positive_is_refused(tmp_path, key, value):
    """A last row whose M_int_struct, M_int, M_core, R_core, R_int or core_density is not
    finite and positive refuses the resume, names the value and changes no file."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    files = _files(tmp_path)
    if value == 'missing':
        del row[key]
    else:
        row[key] = value
    with pytest.raises(RuntimeError, match=f'{key} = .* of the last row is not finite'):
        rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('factor', 'refused'),
    [(1.034, True), (1.0 + 2e-9, True), (1.0 - 2e-9, True), (1.0 + 5e-10, False)],
    ids=['adams_williamson', 'above', 'below', 'within'],
)
def test_a_run_on_another_mantle_profile_is_refused(tmp_path, factor, refused):
    """A last row whose M_int is not M_int_struct holds the state of a mantle on another
    profile, as of a run in which Aragog made its own Adams-Williamson mantle (3.4 % heavier
    interior here): the resume is refused, says to start again and changes no file."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    files = _files(tmp_path)
    row['M_int'] *= factor
    if refused:
        with pytest.raises(RuntimeError, match='M_int = .* Start the run again from t = 0'):
            rewrite_structure_profile(_config(80), row, str(tmp_path))
    else:
        rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files


def _write_snapshot(out, num_levels, variable, name='1500_int.nc'):
    """Write basic radii [km] or cell entropies [J kg-1 K-1] for a snapshot."""
    import netCDF4

    with netCDF4.Dataset(out / 'data' / name, 'w') as ds:
        ds.createDimension('basic', num_levels)
        ds.createDimension('staggered', num_levels - 1)
        if variable == 'radius_b':
            ds.createVariable('radius_b', 'f8', ('basic',))[:] = np.linspace(
                3.4e3, 6.2e3, num_levels
            )
        elif variable == 'entropy_s':
            ds.createVariable('entropy_s', 'f8', ('staggered',))[:] = 3000.0


def _cut_profile(out, rows, in_row=False):
    """Cut the profile after ``rows`` rows, or inside the row after them, as an interrupted
    write does."""
    profile = _profile(out)
    lines = profile.read_text().splitlines(keepends=True)
    tail = lines[rows][: len(lines[rows]) // 2] if in_row else ''
    profile.write_text(''.join(lines[:rows]) + tail)


@pytest.mark.parametrize('stored', ['profile', 'radius_b', 'entropy_s'])
@pytest.mark.parametrize('num_levels', [79, 81])
def test_a_resume_with_another_level_count_is_refused(tmp_path, stored, num_levels):
    """A num_levels that is not the level count of the snapshot of the row, read from its radii
    or else its cell entropies, or of the stored profile without a snapshot, is refused with
    the file named and every file left as it was."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path, _config(80 if stored == 'profile' else num_levels))
    name = 'zalmoxis_output.dat'
    if stored != 'profile':
        row['Time'], name = 1500.25, '1500p250_int.nc'  # a time between whole years
        _write_snapshot(tmp_path, 80, stored, name)
    files = _files(tmp_path)
    with pytest.raises(RuntimeError, match=f'num_levels = {num_levels}, but .*{name} holds 80'):
        rewrite_structure_profile(_config(num_levels), row, str(tmp_path))
    assert _files(tmp_path) == files


@pytest.mark.parametrize('stored', ['radius_b', 'entropy_s'])
def test_a_snapshot_level_count_is_refused_without_a_profile(tmp_path, stored):
    """Without a profile file the snapshot alone refuses another num_levels: a snapshot
    entropy on 79 cells does not fit a mesh of 79 levels."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path, _config(79))
    _write_snapshot(tmp_path, 80, stored)
    _profile(tmp_path).unlink()
    with pytest.raises(RuntimeError, match='num_levels = 79, but .*1500_int.nc holds 80'):
        rewrite_structure_profile(_config(79), row, str(tmp_path))
    assert not _profile(tmp_path).exists()


@pytest.mark.parametrize('stored', ['radius_b', 'entropy_s'])
@pytest.mark.parametrize('in_row', [False, True], ids=['between_rows', 'in_a_row'])
def test_a_cut_profile_is_written_again_when_the_snapshot_has_the_levels(
    tmp_path, stored, in_row
):
    """A profile cut after 39 of its 80 rows, or inside a row, as by an interrupted write, does
    not stop the resume from a snapshot that gives the level count: the profile gets its
    bytes back."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    _write_snapshot(tmp_path, 80, stored)
    files = _files(tmp_path)
    _cut_profile(tmp_path, 39, in_row)
    assert _files(tmp_path) != files
    rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files


def test_a_profile_cut_in_a_row_is_refused_without_a_snapshot(tmp_path):
    """Without a snapshot count, a profile that cannot be read refuses the resume, names the
    file and says to start again, and every file stays as it was."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    _cut_profile(tmp_path, 39, in_row=True)
    files = _files(tmp_path)
    with pytest.raises(RuntimeError, match='output.dat cannot be read .*again from t = 0'):
        rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files


@pytest.mark.parametrize('header', [True, False], ids=['header_only', 'empty'])
def test_a_profile_without_a_level_is_refused_without_a_snapshot(tmp_path, header):
    """A profile that an interrupted write left without any level refuses the resume as one that
    cannot be read. The message does not ask for num_levels = 0, and every file stays."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path)
    _profile(tmp_path).write_text('# Radius [m], Pressure [Pa]\n' if header else '')
    files = _files(tmp_path)
    with pytest.raises(RuntimeError, match='output.dat cannot be read .*again from t = 0'):
        rewrite_structure_profile(_config(80), row, str(tmp_path))
    assert _files(tmp_path) == files


def test_the_snapshot_radii_count_before_its_entropies(tmp_path):
    """A snapshot whose radii and cell entropies disagree gives the count of the radii."""
    import netCDF4

    from proteus.interior_energetics.aragog_resume import read_snapshot_levels

    (tmp_path / 'data').mkdir()
    _write_snapshot(tmp_path, 80, 'radius_b')
    snapshot = tmp_path / 'data' / '1500_int.nc'
    with netCDF4.Dataset(snapshot, 'a') as ds:
        ds.createDimension('cells', 60)
        ds.createVariable('entropy_s', 'f8', ('cells',))[:] = 3000.0
    assert read_snapshot_levels(str(tmp_path), 1500.0) == (str(snapshot), 80)
    # The same entropies without the radii give their own count, so the radii set the 80.
    with netCDF4.Dataset(snapshot, 'a') as ds:
        ds.renameVariable('radius_b', 'other')
    assert read_snapshot_levels(str(tmp_path), 1500.0) == (str(snapshot), 61)


def test_a_resume_without_a_profile_folder_writes_the_profile_of_the_row(tmp_path):
    """Without data/ and without a snapshot there is no level count to compare, and the
    profile files of the row are written with the bytes of its structure solve."""
    from proteus.interior_struct.dummy import rewrite_structure_profile

    row = _solved_row(tmp_path / 'run')
    (tmp_path / 'fresh').mkdir()
    rewrite_structure_profile(_config(80), row, str(tmp_path / 'fresh'))
    written = _files(tmp_path / 'fresh')
    assert written == _files(tmp_path / 'run')
    assert 'zalmoxis_output.dat' in written
