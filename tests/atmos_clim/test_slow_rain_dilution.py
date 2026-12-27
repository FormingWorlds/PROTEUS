"""Slow tests: PROTEUS runs the pinned AGNI, in which evaporating rain dilutes the other gases.

Rain that evaporates in a dry layer adds gas to it. With `dx` evaporated moles per mole of gas
in the layer, the mole fraction of each gas that does not rain falls by the factor 1 + dx. The
version number of AGNI does not tell whether it does this, so one test compares the commit of the
installed AGNI with the pin, and the other one lets rain evaporate in a column.
"""

from __future__ import annotations

import os
import subprocess
import tomllib

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus.config import read_config_object
from proteus.utils.coupler import set_directories

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(600),
    pytest.mark.skipif(
        os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
        reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)',
    ),
]

P_TOP, P_SURF = 1e-4, 1.0  # [bar]
P_CLOUD = 1e4  # [Pa] base of the cloud
T_CLOUD, T_DRY = 150.0, 400.0  # [K] cloud layers, and the dry layers below them
FAR_RADIUS = 1e11  # [m] so large that gravity does not change with height


@pytest.fixture(scope='module')
def dirs(tmp_path_factory):
    """Folders of a run, with AGNI active."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.params.out.path = str(tmp_path_factory.mktemp('rain'))
    out = set_directories(cfg)
    agni_mod.activate_julia(out, 0)
    return out


def test_the_installed_agni_is_the_pinned_commit(dirs):
    """The commit of the AGNI folder that PROTEUS loads is the one in pyproject.toml."""
    pins = tomllib.loads((PROTEUS_ROOT / 'pyproject.toml').read_text())
    head = subprocess.run(
        ['git', '-C', dirs['agni'], 'rev-parse', 'HEAD'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert head.stdout.strip() == pins['tool']['proteus']['modules']['agni']['ref']
    loaded = os.path.realpath(str(agni_mod.jl.pathof(agni_mod.jl.AGNI)))
    assert loaded == os.path.realpath(os.path.join(dirs['agni'], 'src', 'AGNI.jl'))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dx', [0.1, 1.0])
def test_evaporating_rain_dilutes_the_gases_that_do_not_rain(dirs, dx):
    """In the first dry layer below a water cloud, CO2 falls from 0.2 to 0.2 / (1 + dx), so to
    0.1 for dx = 1, and N2 by the same factor. Water takes the rest, and the sum stays 1."""
    jl = agni_mod.jl
    mix = {'H2O': 0.7, 'CO2': 0.2, 'N2': 0.1}
    atmos = jl.AGNI.atmosphere.Atmos_t()
    assert jl.AGNI.atmosphere.setup_b(
        atmos, dirs['agni'], dirs['output'], 'greygas',
        1000.0, 1.0, 0.0, 60.0, 600.0, 10.0, FAR_RADIUS, 200, P_SURF, P_TOP,
        jl.convert(jl.Dict, mix), '',
        condensates=jl.convert(jl.Array[jl.String, 1], ['H2O']),
        coldtrap=False,  # each cloud layer rains, which gives enough water for dx = 1
        check_integrity=False,
    )  # fmt: skip
    assert jl.AGNI.atmosphere.allocate_b(atmos, '')
    try:
        dry = np.array(atmos.p) > P_CLOUD
        for i, is_dry in enumerate(dry):
            atmos.tmp[i] = T_DRY if is_dry else T_CLOUD
        jl.AGNI.atmosphere.calc_layer_props_b(atmos)

        # the efficiency at which dx moles evaporate in the first dry layer
        first = int(np.argmax(dry))
        p_sat = jl.AGNI.species.get_Psat(atmos.gas_dat['H2O'], T_DRY)  # [Pa]
        atmos.evap_efficiency = dx / (p_sat / atmos.p[first] - mix['H2O'])
        jl.AGNI.chemistry._sat_aloft_b(atmos)
        x = {gas: float(atmos.gas_vmr[gas][first]) for gas in mix}
    finally:
        jl.AGNI.atmosphere.deallocate_b(atmos)

    assert x['CO2'] == pytest.approx(0.2 / (1 + dx), rel=1e-6)
    assert x['N2'] == pytest.approx(0.1 / (1 + dx), rel=1e-6)
    assert x['H2O'] == pytest.approx((0.7 + dx) / (1 + dx), rel=1e-6)
    assert sum(x.values()) == pytest.approx(1.0, abs=1e-12)
