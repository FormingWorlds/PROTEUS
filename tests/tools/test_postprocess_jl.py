"""Unit tests for the stellar spectrum and the planet of each snapshot in ``tools/postprocess.jl``.

The script needs AGNI and a full run, so each test runs 1 or 2 functions of it alone, in a Julia
process without packages.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).parents[2] / 'tools' / 'postprocess.jl'


def _run(code):
    """Text that the Julia `code` prints, with the function f of the script for each FUNCTION f.

    The environment has no USER, as in some batch jobs."""
    if shutil.which('julia') is None:
        pytest.skip('needs julia')

    def source(match):
        found = re.search(rf'^function {match[1]}\(.*?^end$', SCRIPT.read_text(), re.M | re.S)
        assert found, f'tools/postprocess.jl has no function {match[1]}'
        return found[0]

    command = ['julia', '--startup-file=no', '-e', re.sub(r'FUNCTION (\S+)', source, code)]
    env = {key: value for key, value in os.environ.items() if key != 'USER'}
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _star_paths(years, spfile=''):
    """Spectrum file of each snapshot time in `years` [yr], with spectra of 0, 10, 10.5 and 1000 yr."""
    files = '["data/$t.sflux" for t in ("0", "10", "10p500", "1000p000")]'
    call = f'star_paths({files}, {years}, "{spfile}")'
    return _run(f'FUNCTION file_time\nFUNCTION star_paths\nprint(join({call}, " "))').split(' ')


def test_each_snapshot_gets_the_newest_spectrum_written_before_it():
    """A snapshot takes the newest spectrum at or before its time, also when several spectra lie
    between two snapshots or when it is the only sample; a snapshot from before the first
    spectrum takes the first. A name holds a whole year (older runs) or 3 decimals."""
    paths = _star_paths([-1.0, 0.0, 9.9, 10.4, 10.5, 500.0, 1e3])
    times = (0, 0, 0, 10, '10p500', '10p500', '1000p000')
    assert paths == [f'data/{time}.sflux' for time in times]
    assert _star_paths([500.0]) == ['data/10p500.sflux']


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
FUNCTION update_atmos_from_nc!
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
    values = _run(SNAPSHOT).split(' ')
    radius, gravity, mass, p_surf, *gas = map(float, values)
    assert (radius, gravity) == (pytest.approx(1.2e7), pytest.approx(5.0))
    assert mass == pytest.approx(5.0 * 1.2e7**2 / 6.6743e-11)
    assert p_surf == pytest.approx(7.0)
    assert gas == pytest.approx([0.3, 0.4, 0.7, 0.6])


# Stand-ins for AGNI, the snapshots and the search of files, which print each setup, update and
# calculation
LOOP = """
using Dates, Logging, Printf
global_logger(NullLogger())
name(path) = splitext(basename(path))[1]
ENV["FWL_DATA"] = "fwl"
glob(pattern, folder) = startswith(folder, "fwl") ? ["r1/Proudspire.sf"] :
    filter(endswith(pattern[2:end]), readdir(folder, join=true))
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
    print("setup $(name(file)) star $(name(star)) $(name(spectral)) ")
    fields = (; (key => ones(1, 1) for key in (bands..., :contfunc_band))...)
    meta = (AGNI_VERSION="", SOCRATES_VERSION="", spectral_file="", star_file="")
    return (; nlev_c=1, nbands=1, bands_min=[0.0], bands_max=[1.0], fields..., meta...), ""
end
update_atmos_from_nc!(atmos, file) = print("update $(name(file)) ")
FUNCTION file_time
FUNCTION star_paths
FUNCTION postproc
for (samples, spectral) in ((-1, ""), (2, ""), (-1, "own.sf"))
    postproc("OUTPUT", samples, spectral)
    println()
end
"""


def test_each_snapshot_is_computed_with_its_star_and_its_planet(tmp_path):
    """The run loop sets AGNI up with the star of the first snapshot and again at each snapshot
    that has a newer spectrum, 19.5 yr here, also when it takes the first and the last snapshot
    only. The spectrum of today (-1.sflux) is not one of the run. A spectral file of the user
    gets 1 setup and no star. Each snapshot is read before its light is computed."""
    (tmp_path / 'data').mkdir()
    spectra = ('-1.sflux', '0.sflux', '19p500.sflux')
    for name in ('0_atm.nc', '10_atm.nc', '20p000_atm.nc', '30.000_atm.nc', *spectra):
        (tmp_path / 'data' / name).touch()
    every, first_and_last, own = _run(LOOP.replace('OUTPUT', str(tmp_path))).splitlines()
    first = 'setup 0_atm star 0 Proudspire update 0_atm run '
    assert every == (
        f'{first}update 10_atm run setup 20p000_atm star 19p500 Proudspire '
        'update 20p000_atm run update 30.000_atm run '
    )
    assert (
        first_and_last
        == f'{first}setup 30.000_atm star 19p500 Proudspire update 30.000_atm run '
    )
    updates = ''.join(f'update {year}_atm run ' for year in (0, 10, '20p000', '30.000'))
    assert own == f'setup 0_atm star  own {updates}'
