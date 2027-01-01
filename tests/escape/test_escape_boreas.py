from __future__ import annotations

import logging
from pathlib import Path

import pytest

from proteus.config import read_config_object
from proteus.escape.boreas import BOREAS_GASES, _set_boreas_params, bound_escape_level
from proteus.utils.constants import AU, M_earth, R_earth, element_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


log = logging.getLogger(__name__)


@pytest.fixture(scope='session')
def _skip_if_no_boreas():
    # Explicit rather than autouse: bound_escape_level below is pure Python
    # and its tests run without the optional package installed.
    pytest.importorskip('boreas')


def _make_minimal_hf_row() -> dict:
    """Construct `hf_row` with inventories for escape checks."""
    hf_row: dict = {}

    # Orbital/stellar derived quantities
    hf_row['semimajorax'] = 0.05 * AU  # meters

    # Atmospheric state used by escape
    hf_row['T_obs'] = 400.0  # K
    hf_row['F_xuv'] = 10.0  # W m^-2
    hf_row['R_obs'] = 1.0 * R_earth  # m
    hf_row['M_planet'] = 1.0 * M_earth  # kg

    # Supply VMRs at the XUV level for all BOREAS-supported gases
    for g in BOREAS_GASES:
        hf_row[f'{g}_vmr_xuv'] = 0.0
    hf_row['H2_vmr_xuv'] = 0.5
    hf_row['CO_vmr_xuv'] = 0.2
    hf_row['H2S_vmr_xuv'] = 0.2
    hf_row['N2_vmr_xuv'] = 0.1

    # Provide bulk/atmospheric elemental inventories used by calc_unfract_fluxes
    # Oxygen is skipped by calc_unfract_fluxes; others are used to form ratios
    # Values are arbitrary but positive and distinct
    for e in element_list:
        hf_row[f'{e}_kg_atm'] = 0.0
        hf_row[f'{e}_kg_total'] = 0.0
    masses_atm = {
        'H': 1.0e17,
        'C': 2.0e17,
        'N': 3.0e17,
        'S': 4.0e17,
    }
    for e, m in masses_atm.items():
        hf_row[f'{e}_kg_atm'] = m
    masses_bulk = {
        'H': 5.0e20,
        'C': 2.5e20,
        'N': 1.0e20,
        'S': 0.5e20,
    }
    for e, m in masses_bulk.items():
        hf_row[f'{e}_kg_total'] = m

    return hf_row


@pytest.fixture(scope='module')
def boreas_config() -> object:
    """Load the demo BOREAS TOML into a validated Config object."""
    config_path = Path('input/dummy.toml')
    cfg = read_config_object(config_path)
    # Ensure module selection
    cfg.escape.module = 'boreas'
    return cfg


@pytest.mark.usefixtures('_skip_if_no_boreas')
def test_boreas_params(boreas_config):
    """``_set_boreas_params`` populates the BOREAS parameter object from
    ``hf_row``, with FXUV converted from W/m^2 to mW/m^2 (factor 1e3) and
    albedo defaulting to 0.0 when not set in the config.
    """
    hf_row = _make_minimal_hf_row()

    # make parameters object
    params = _set_boreas_params(boreas_config, hf_row)

    # check it is setup property
    assert params.FXUV == hf_row['F_xuv'] * 1e3
    assert params.albedo == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# RunBOREAS: unit conversions, error handling, fractionation
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('_skip_if_no_boreas')
def test_run_boreas_unit_conversions_and_fractionation(boreas_config, monkeypatch):
    """RunBOREAS converts BOREAS CGS outputs to SI and stores them in
    hf_row. The conversion factors are the physics contract:

    - Mdot: g/s -> kg/s (factor 1e-3)
    - cs: cm/s -> m/s (factor 1e-2)
    - RXUV: cm -> m (factor 1e-2)
    - per-element flux: atoms/cm^2/s -> kg/m^2/s via atomic mass
      then global rate via 4 pi R_xuv^2.

    The test mocks the BOREAS library to return known CGS values and
    verifies the SI outputs land at the right order of magnitude.
    """
    from unittest.mock import MagicMock

    import boreas as boreas_lib

    from proteus.escape.boreas import run_boreas

    hf_row = _make_minimal_hf_row()

    # Mock MassLoss + Fractionation
    mock_ml = MagicMock()
    mock_ml.compute_mass_loss_parameters.return_value = [
        {'regime': 'EL', 'RXUV': 7e8, 'Mdot': 1e10, 'cs': 1e6}  # CGS
    ]
    mock_frac = MagicMock()
    mock_frac.execute.return_value = [
        {
            'regime': 'EL',
            'Mdot': 1e10,  # g/s
            'cs': 1e6,  # cm/s
            'RXUV': 7e8,  # cm
            'phi_H_num': 1e12,  # atoms/cm^2/s
            'phi_O_num': 5e10,
            'phi_C_num': 0.0,
            'phi_N_num': 0.0,
            'phi_S_num': 0.0,
            'x_O': 0.05,
            'x_C': 0.0,
            'x_N': 0.0,
            'x_S': 0.0,
        }
    ]

    monkeypatch.setattr(boreas_lib, 'MassLoss', lambda params: mock_ml)
    monkeypatch.setattr(boreas_lib, 'Fractionation', lambda params: mock_frac)

    # Enable fractionation so the per-element branch is exercised
    boreas_config.escape.boreas.fractionate = True

    dirs = {'output': '/tmp'}
    run_boreas(boreas_config, hf_row, dirs)

    # Bulk conversions: g/s -> kg/s, cm/s -> m/s, cm -> m
    assert hf_row['esc_rate_total'] == pytest.approx(1e10 * 1e-3, rel=1e-12)
    assert hf_row['cs_xuv'] == pytest.approx(1e6 * 1e-2, rel=1e-12)
    assert hf_row['R_xuv'] == pytest.approx(7e8 * 1e-2, rel=1e-12)
    # Discrimination guard: a regression that forgot the 1e-3 factor
    # would land at 1e10 (not 1e7); a regression that used 1e-6 would
    # land at 1e4. The three-order-of-magnitude gap is well above any
    # tolerance.
    assert hf_row['esc_rate_total'] > 1e5
    assert hf_row['esc_rate_total'] < 1e9
    # Per-element escape rates: H must be nonzero
    assert hf_row['esc_rate_H'] > 0
    # Elements with zero flux get zero rate
    assert hf_row['esc_rate_C'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('_skip_if_no_boreas')
def test_run_boreas_without_fractionation_splits_by_the_atmosphere(monkeypatch):
    """With fractionation off, BOREAS's bulk rate is split by atmospheric element mass.

    The reservoir is left unset, as in a config that does not name one, so it
    resolves to ``outgas`` for BOREAS. Each element then escapes in proportion
    to its mass in the atmosphere, and the element rates sum to the bulk rate.
    """
    from unittest.mock import MagicMock

    import boreas as boreas_lib

    from proteus.escape.boreas import run_boreas

    cfg = read_config_object(Path('input/dummy.toml'))
    cfg.escape.module = 'boreas'
    cfg.escape.boreas.fractionate = False
    assert cfg.escape.reservoir is None and cfg.escape.effective_reservoir == 'outgas'

    out = {'regime': 'EL', 'Mdot': 1e10, 'cs': 1e6, 'RXUV': 7e8}
    mock_ml = MagicMock()
    mock_ml.compute_mass_loss_parameters.return_value = [out]
    mock_frac = MagicMock()
    mock_frac.execute.return_value = [out]
    monkeypatch.setattr(boreas_lib, 'MassLoss', lambda params: mock_ml)
    monkeypatch.setattr(boreas_lib, 'Fractionation', lambda params: mock_frac)

    hf_row = _make_minimal_hf_row()
    run_boreas(cfg, hf_row, {'output': '/tmp'})

    total = hf_row['esc_rate_total']
    assert total == pytest.approx(1e7, rel=1e-12)
    rates = {e: hf_row[f'esc_rate_{e}'] for e in ('H', 'C', 'N', 'S')}
    assert sum(rates.values()) == pytest.approx(total, rel=1e-9)
    # 1:2:3:4 by atmospheric mass; the bulk inventory (10:5:2:1) would split otherwise.
    assert rates['C'] / rates['H'] == pytest.approx(2.0, rel=1e-9)
    assert rates['S'] / rates['N'] == pytest.approx(4.0 / 3.0, rel=1e-9)


@pytest.mark.unit
@pytest.mark.usefixtures('_skip_if_no_boreas')
def test_run_boreas_raises_on_solver_failure(boreas_config, monkeypatch):
    """When the BOREAS mass-loss solver raises internally, RunBOREAS
    must catch the exception, update the statusfile to code 28, and
    reraise as RuntimeError. This pins the error-propagation contract
    at L131-134.
    """
    from unittest.mock import MagicMock

    import boreas as boreas_lib

    from proteus.escape.boreas import run_boreas

    hf_row = _make_minimal_hf_row()

    mock_ml = MagicMock()
    mock_ml.compute_mass_loss_parameters.side_effect = ValueError('solver diverged')
    monkeypatch.setattr(boreas_lib, 'MassLoss', lambda params: mock_ml)

    dirs = {'output': '/tmp'}
    with pytest.raises(RuntimeError, match='Encountered problem when running BOREAS'):
        run_boreas(boreas_config, hf_row, dirs)

    # Side-effect guard: the solver failure must not leave stale
    # escape-rate keys on hf_row. A regression that caught the
    # exception, wrote partial results, and then reraised would
    # leave esc_rate_total populated.
    assert 'esc_rate_total' not in hf_row


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('_skip_if_no_boreas')
def test_run_boreas_zero_xuv_flux(boreas_config, monkeypatch):
    """F_xuv = 0.0 represents the pre-XUV era (young star before
    chromospheric activity ramps up, or a planet far enough from
    the star that the XUV flux is negligible).

    With zero XUV input, the mass loss rate must be zero or
    negligibly small. This is the limit-input edge case for the
    energy-limited escape formula.
    """
    from unittest.mock import MagicMock

    import boreas as boreas_lib

    from proteus.escape.boreas import run_boreas

    hf_row = _make_minimal_hf_row()
    hf_row['F_xuv'] = 0.0  # pre-XUV era: zero flux

    mock_ml = MagicMock()
    # With zero XUV, the solver returns zero escape rate
    mock_ml.compute_mass_loss_parameters.return_value = [
        {'regime': 'EL', 'RXUV': 7e8, 'Mdot': 0.0, 'cs': 0.0}
    ]
    mock_frac = MagicMock()
    mock_frac.execute.return_value = [
        {
            'regime': 'EL',
            'Mdot': 0.0,
            'cs': 0.0,
            'RXUV': 7e8,
            'phi_H_num': 0.0,
            'phi_O_num': 0.0,
            'phi_C_num': 0.0,
            'phi_N_num': 0.0,
            'phi_S_num': 0.0,
            'x_O': 0.0,
            'x_C': 0.0,
            'x_N': 0.0,
            'x_S': 0.0,
        }
    ]

    monkeypatch.setattr(boreas_lib, 'MassLoss', lambda params: mock_ml)
    monkeypatch.setattr(boreas_lib, 'Fractionation', lambda params: mock_frac)
    boreas_config.escape.boreas.fractionate = True

    dirs = {'output': '/tmp'}
    run_boreas(boreas_config, hf_row, dirs)

    # Positivity/boundedness: escape rate must be non-negative
    assert hf_row['esc_rate_total'] >= 0.0
    # With zero XUV, no escape should occur
    assert hf_row['esc_rate_total'] == pytest.approx(0.0, abs=1e-12)
    # Per-element rates must also be zero
    assert hf_row['esc_rate_H'] == pytest.approx(0.0, abs=1e-30)
    # The FXUV parameter passed to BOREAS is in mW/m^2 (factor 1e3);
    # verify the conversion did not produce a non-zero artifact
    assert hf_row['F_xuv'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.physics_invariant
def test_bound_escape_level_scales_the_rate_with_the_clipped_area():
    """A solved XUV radius beyond the Hill radius is clipped, and the bulk rate
    already stored in the row scales with the area ratio, so the rate and the
    recorded radius describe the same cross-section.

    The solved radius is 5 Hill radii, so the area ratio is 1/25: a bound that
    clipped the radius but left the rate would be off by that factor, far
    outside tolerance, and the reverse error (cubing instead of squaring)
    lands at 1/125 and also fails.
    """
    from types import SimpleNamespace

    config = SimpleNamespace(
        escape=SimpleNamespace(effective_hill_clamp=True, hill_clamp_frac=1.0)
    )
    hf_row = {'hill_radius': 1.0e8, 'R_int': 6.4e6, 'esc_rate_total': 2.5e10}

    r = bound_escape_level(config, hf_row, 5.0e8)

    assert r == pytest.approx(1.0e8, rel=1e-12)
    assert hf_row['esc_rate_total'] == pytest.approx(2.5e10 / 25.0, rel=1e-12)
    assert hf_row['esc_rate_total'] != pytest.approx(2.5e10 / 125.0, rel=1e-2)

    # Inside the Hill radius nothing changes, neither radius nor rate.
    hf_row['esc_rate_total'] = 2.5e10
    r_in = bound_escape_level(config, hf_row, 7.0e7)
    assert r_in == pytest.approx(7.0e7, rel=1e-12)
    assert hf_row['esc_rate_total'] == pytest.approx(2.5e10, rel=1e-12)

    # Disabled, the solved radius passes through even beyond the Hill radius.
    config.escape.effective_hill_clamp = False
    r_off = bound_escape_level(config, hf_row, 5.0e8)
    assert r_off == pytest.approx(5.0e8, rel=1e-12)
    assert hf_row['esc_rate_total'] == pytest.approx(2.5e10, rel=1e-12)


def test_the_split_of_the_boreas_rate_takes_the_mass_threshold_of_a_thin_atmosphere(
    monkeypatch,
):
    """7e15 kg of H, C and N (1:3:1), below mass_thresh, with a stop at 0.001 bar: each element
    reports its share of the bulk rate. The solver is a stand-in, so BOREAS is not needed."""
    from unittest.mock import MagicMock

    from proteus.escape import boreas as wrapper

    cfg = read_config_object(Path('input/dummy.toml'))
    cfg.escape.module, cfg.escape.boreas.fractionate = 'boreas', False
    cfg.params.stop.escape.enabled, cfg.params.stop.escape.p_stop = True, 1.0e-3
    out = {'regime': 'EL', 'Mdot': 1e8, 'cs': 1e6, 'RXUV': 7e8}
    solver = MagicMock()
    solver.MassLoss.return_value.compute_mass_loss_parameters.return_value = [out]
    solver.Fractionation.return_value.execute.return_value = [out]
    monkeypatch.setattr(wrapper, 'boreas', solver)
    monkeypatch.setattr(wrapper, 'bound_escape_level', lambda config, hf_row, r: r)

    row = _make_minimal_hf_row() | {f'{e}_kg_atm': 0.0 for e in element_list}
    row.update(H_kg_atm=1.4e15, C_kg_atm=4.2e15, N_kg_atm=1.4e15)
    row.update({f'esc_rate_{e}': 7.0 for e in element_list})  # rates of the step before
    row.update(M_atm=7.0e15, R_int=6.284777e6, gravity=10.091238)
    wrapper.run_boreas(cfg, row, {'output': '/tmp'})
    assert row['esc_rate_total'] == pytest.approx(1.0e5, rel=1e-12)
    rates = {e: row[f'esc_rate_{e}'] for e in ('H', 'C', 'N', 'S')}
    assert rates == pytest.approx({'H': 2.0e4, 'C': 6.0e4, 'N': 2.0e4, 'S': 0.0}, rel=1e-12)
