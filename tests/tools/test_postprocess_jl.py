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
    """Text that the Julia `code` prints, with `function` of the script in place of FUNCTION."""
    if shutil.which('julia') is None:
        pytest.skip('needs julia')
    found = re.search(rf'^function {function}\(.*?^end$', SCRIPT.read_text(), flags=re.M | re.S)
    assert found, f'tools/postprocess.jl has no function {function}'
    command = ['julia', '--startup-file=no', '-e', code.replace('FUNCTION', found[0])]
    return subprocess.check_output(command, stderr=subprocess.PIPE, text=True)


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


# Stand-ins for the AGNI struct, which keeps the planet that `calc_layer_props!` finds, and for a
# snapshot file with 2 gases and 2 levels
SNAPSHOT = """
module AGNI; module phys; const G_grav = 6.6743e-11; end; end
module atmosphere
    mutable struct Atmos_t
        instellation; tmp_surf; tmp_magma; tmpl; tmp; pl; p; p_boa; gas_vmr; rp; grav_surf
        interior_mass; planet
    end
    calc_layer_props!(atmos) =
        (atmos.planet = [atmos.rp, atmos.grav_surf, atmos.interior_mass, atmos.p_boa])
end
Base.close(::Dict) = nothing
Dataset(path, mode) = Dict(
    "gases" => ['H' 'N'; '2' '2'], "x_gas" => [0.3 0.4; 0.7 0.6], "instellation" => [1000.0],
    "tmp_surf" => [1500.0], "tmagma" => [1600.0], "tmp" => [700.0, 800.0], "p" => [2.0, 5.0],
    "tmpl" => [650.0, 750.0, 850.0], "pl" => [1.0, 3.0, 7.0],
    "planet_radius" => [1.2e7], "surf_gravity" => [5.0],
)
FUNCTION
atmos = atmosphere.Atmos_t(
    1.0, 1.0, 1.0, zeros(3), zeros(2), zeros(3), zeros(2), 0.0,
    Dict("H2" => zeros(2), "N2" => zeros(2)), 6e6, 10.0, 5.4e24, []
)
update_atmos_from_nc!(atmos, "2.nc")
print(join([atmos.planet..., atmos.gas_vmr["H2"]..., atmos.gas_vmr["N2"]...], " "))
"""


@pytest.mark.physics_invariant
def test_each_snapshot_has_its_own_planet():
    """The layers of a later snapshot are computed with the planet radius, surface gravity, mass
    M = g R^2 / G and surface pressure of its file, not with those of the first, and it has the
    gases of its file."""
    values = _run('update_atmos_from_nc!', SNAPSHOT).split(' ')
    radius, gravity, mass, p_surf, *gas = map(float, values)
    assert (radius, gravity) == (pytest.approx(1.2e7), pytest.approx(5.0))
    assert mass == pytest.approx(5.0 * 1.2e7**2 / 6.6743e-11)
    assert p_surf == pytest.approx(7.0)
    assert gas == pytest.approx([0.3, 0.4, 0.7, 0.6])


# Stand-ins for AGNI and for the files, which print each setup, update and calculation
LOOP = """
using Dates, Logging, Printf
global_logger(NullLogger())
name(path) = splitext(basename(path))[1]
glob(pattern, folder) = filter(endswith(pattern[2:end]), readdir(folder, join=true))
star_paths(folder, stars, years, spfile) = [t < 15 ? "star0" : "star10" for t in years]
const OrderedDict = Dict
MinLevelLogger(args...) = NullLogger()
Dataset(path, mode) = (attrib = Dict(),)
Base.close(::NamedTuple) = nothing
defDim(args...) = nothing
defVar(args...; attrib=nothing) = Dict()
module atmosphere; deallocate!(atmos) = nothing; end
module energy
    reset_fluxes!(atmos) = nothing
    radtrans!(atmos, lw; calc_cf=false) = lw || print("run ")
end
bands = [Symbol(:band_, d, :_, w) for d in (:u, :d, :n) for w in (:lw, :sw)]
function setup_atmos_from_nc!(folder, file, spectral, star)
    print("setup $(name(file)) $(name(star)) ")
    fields = (; (key => ones(1, 1) for key in (bands..., :contfunc_band))...)
    meta = (AGNI_VERSION="", SOCRATES_VERSION="", spectral_file="", star_file="")
    return (; nlev_c=1, nbands=1, bands_min=[0.0], bands_max=[1.0], fields..., meta...), ""
end
update_atmos_from_nc!(atmos, file) = print("update $(name(file)) ")
FUNCTION
postproc("OUTPUT", SAMPLES, "own.sf")
"""


def test_each_snapshot_is_computed_with_its_star_and_its_planet(tmp_path):
    """The run loop sets AGNI up with the star of the first snapshot and again at each snapshot
    whose star differs from the one before. Each snapshot is read before its light is computed."""
    (tmp_path / 'data').mkdir()
    for year in (0, 10, 20, 30):
        (tmp_path / 'data' / f'{year}_atm.nc').touch()
    code = LOOP.replace('OUTPUT', str(tmp_path))
    assert _run('postproc', code.replace('SAMPLES', '-1')).split('run ') == [
        'setup 0_atm star0 update 0_atm ',
        'update 10_atm ',
        'setup 20_atm star10 update 20_atm ',
        'update 30_atm ',
        '',
    ]
    first_and_last = [
        'setup 0_atm star0 update 0_atm ',
        'setup 30_atm star10 update 30_atm ',
        '',
    ]
    assert _run('postproc', code.replace('SAMPLES', '2')).split('run ') == first_and_last
