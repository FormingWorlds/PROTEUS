"""Unit tests for the stellar spectrum and the planet of each snapshot in ``tools/postprocess.jl``.

The script needs AGNI and a full run, so each test runs 1 function of it alone, in a Julia
process without packages.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).parents[2] / 'tools' / 'postprocess.jl'


def _run(function, code):
    """Text that the Julia `code` prints, with `function` of the script defined before it."""
    if shutil.which('julia') is None:
        pytest.skip('needs julia')
    found = re.search(rf'^function {function}\(.*?^end$', SCRIPT.read_text(), flags=re.M | re.S)
    assert found, f'tools/postprocess.jl has no function {function}'
    code = code.replace('FUNCTION', found[0])
    done = subprocess.run(
        ['julia', '--startup-file=no', '-e', code], capture_output=True, text=True, check=True
    )
    return done.stdout


def _star_paths(years, spfile=''):
    """Spectrum file of each snapshot time in `years` [yr], with spectra of 0, 10, 100 and 1000 yr."""
    call = f'star_paths("data", [0, 10, 100, 1000], {years}, "{spfile}")'
    return _run('star_paths', f'FUNCTION\nprint(join({call}, " "))').split(' ')


def test_each_snapshot_gets_the_newest_spectrum_written_before_it():
    """A snapshot takes the newest spectrum at or before its time, also when several spectra lie
    between two snapshots or when it is the only sample; a snapshot from before the first
    spectrum takes the first."""
    paths = _star_paths([-1.0, 0.0, 9.9, 10.0, 500.0, 5e3])
    assert paths == [f'data/{year}.sflux' for year in (0, 0, 0, 10, 100, 1000)]
    assert _star_paths([500.0]) == ['data/100.sflux']


def test_a_spectral_file_of_the_user_keeps_its_own_star():
    """A spectral file given on the command line holds a stellar spectrum, so no snapshot gets
    another one (an empty path), whatever the number of samples."""
    assert _star_paths([0.0, 500.0, 5e3], spfile='runtime.sf') == ['', '', '']
    assert _star_paths([500.0], spfile='runtime.sf') == ['']


# Stand-ins for the AGNI struct and for a snapshot file with 1 gas and 2 levels
SNAPSHOT = """
module AGNI; module phys; const G_grav = 6.6743e-11; end; end
module atmosphere
    mutable struct Atmos_t
        instellation; tmp_surf; tmp_magma; tmpl; tmp; pl; p; p_boa; gas_vmr; rp; grav_surf
        interior_mass
    end
    calc_layer_props!(atmos) = (atmos.p_boa *= atmos.grav_surf)
end
Base.close(::Dict) = nothing
Dataset(path, mode) = Dict(
    "gases" => ['H'; '2';;], "x_gas" => [0.3 0.4], "instellation" => [1000.0],
    "tmp_surf" => [1500.0], "tmagma" => [1600.0], "tmp" => [700.0, 800.0], "p" => [2.0, 5.0],
    "tmpl" => [650.0, 750.0, 850.0], "pl" => [1.0, 3.0, 7.0],
    "planet_radius" => [1.2e7], "surf_gravity" => [5.0],
)
FUNCTION
atmos = atmosphere.Atmos_t(
    1.0, 1.0, 1.0, zeros(3), zeros(2), zeros(3), zeros(2), 0.0, Dict("H2" => zeros(2)), 6e6, 10.0,
    5.4e24
)
update_atmos_from_nc!(atmos, "2.nc")
print(join(
    [atmos.rp, atmos.grav_surf, atmos.interior_mass, atmos.p_boa, atmos.gas_vmr["H2"]...], " "
))
"""


@pytest.mark.physics_invariant
def test_each_snapshot_has_its_own_planet():
    """The atmosphere of a later snapshot has the planet radius, surface gravity and mass
    M = g R^2 / G of its file, not those of the first, before its layers are computed. The surface
    pressure and the gas are those of the file as well."""
    radius, gravity, mass, p_times_g, *gas = map(
        float, _run('update_atmos_from_nc!', SNAPSHOT).split(' ')
    )
    assert (radius, gravity) == (pytest.approx(1.2e7), pytest.approx(5.0))
    assert mass == pytest.approx(5.0 * 1.2e7**2 / 6.6743e-11)
    assert p_times_g == pytest.approx(7.0 * 5.0)
    assert gas == pytest.approx([0.3, 0.4])
