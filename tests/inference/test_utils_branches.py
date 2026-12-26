"""Branch coverage for ``proteus.inference.utils``.

Targets the previously untested code paths in ``load_dataset_csv``,
``get_obs`` (including the P_surf-collapsed escaped-atmosphere branch),
and ``print_results``. ``print_results`` orchestrates several file
reads and is exercised here against a small synthetic workspace
written to ``tmp_path``.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

# The Bayesian-optimisation stack ships as the optional `inference` extra,
# which installs all three together. Guarding the whole stack keeps a
# partial environment skipping rather than failing collection.
torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# ---------------------------------------------------------------------------
# load_dataset_csv: happy path
# ---------------------------------------------------------------------------


def test_load_dataset_csv_round_trips_x_and_y_tensors(tmp_path):
    """Saving X/Y via ``save_dataset_csv`` and reading back via
    ``load_dataset_csv`` must produce tensors numerically identical to
    the originals. Discrimination: order of x_* columns is determined
    by the integer suffix; pinning two different values across x_0/x_1
    guards against a column-order regression.
    """
    from proteus.inference.utils import load_dataset_csv, save_dataset_csv

    X = torch.tensor([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]])
    Y = torch.tensor([[10.0], [20.0], [30.0]])
    csv_path = tmp_path / 'dataset.csv'

    save_dataset_csv(X, Y, str(csv_path))
    data = load_dataset_csv(str(csv_path))

    np.testing.assert_allclose(data['X'].numpy(), X.numpy())
    np.testing.assert_allclose(data['Y'].numpy(), Y.numpy())
    # Discrimination: shape preserved exactly (3, 2) and (3, 1).
    assert data['X'].shape == X.shape
    assert data['Y'].shape == Y.shape


# ---------------------------------------------------------------------------
# get_obs: normal vs escaped-atmosphere branch
# ---------------------------------------------------------------------------


def _write_runtime_csv(path, *, p_surf, atm_kg_per_mol=0.02897, h2o_vmr=0.5, co2_vmr=0.5):
    """Build a one-row whitespace-delimited helpfile CSV that
    ``get_obs`` can parse. Only the columns referenced by the function
    need to be present.
    """
    # The reader uses ``delimiter=r'\\s+'`` (whitespace), so write
    # space-separated values with a single header row.
    cols = [
        'Time',
        'P_surf',
        'atm_kg_per_mol',
        'H2O_vmr',
        'CO2_vmr',
        'H2_vmr',
        'CO_vmr',
        'CH4_vmr',
        'N2_vmr',
        'NH3_vmr',
        'S2_vmr',
        'SO2_vmr',
        'H2S_vmr',
        'O2_vmr',
        'OCS_vmr',
        'HCN_vmr',
        'C2H2_vmr',
        'C2H6_vmr',
        'HCl_vmr',
        'HF_vmr',
        'Cl2_vmr',
        'NO_vmr',
        'NO2_vmr',
        'N2O_vmr',
        'CN_vmr',
        'NCO_vmr',
        'CHO_vmr',
        'CH2O_vmr',
        'C2N2_vmr',
        'CH3OH_vmr',
    ]
    vals = [1.0e8, p_surf, atm_kg_per_mol, h2o_vmr, co2_vmr] + [0.0] * (len(cols) - 5)
    with open(path, 'w') as fh:
        fh.write(' '.join(cols) + '\n')
        fh.write(' '.join(f'{v:.6e}' for v in vals) + '\n')


def test_get_obs_returns_observable_subset_under_normal_atmosphere(tmp_path):
    """For a normal-atmosphere row (P_surf well above the 1e-30 floor)
    ``get_obs`` returns the requested observables straight from the
    CSV. Discrimination: P_surf must equal what we wrote, not the
    zero-fallback used in the escaped branch.
    """
    from proteus.inference.utils import get_obs

    csv = tmp_path / 'runtime_helpfile.csv'
    _write_runtime_csv(csv, p_surf=1.5e7, atm_kg_per_mol=0.030, h2o_vmr=0.42, co2_vmr=0.58)

    result = get_obs(str(csv), observables=['P_surf', 'atm_kg_per_mol', 'H2O_vmr'])

    assert result['P_surf'] == pytest.approx(1.5e7)
    assert result['atm_kg_per_mol'] == pytest.approx(0.030)
    assert result['H2O_vmr'] == pytest.approx(0.42)


def test_get_obs_reads_a_tab_file_with_an_empty_field_in_place(tmp_path):
    """A tab-separated helpfile whose NaN is an empty field keeps every value in its
    column; a whitespace split would move H2O_vmr into the empty column."""
    from proteus.inference.utils import get_obs

    csv = tmp_path / 'runtime_helpfile.csv'
    csv.write_text('P_surf\tR_xuv\tH2O_vmr\n1.5e7\t\t0.42\n', encoding='utf-8')

    result = get_obs(str(csv), observables=['P_surf', 'H2O_vmr'])

    assert result['H2O_vmr'] == pytest.approx(0.42)
    assert result['P_surf'] == pytest.approx(1.5e7)


def test_get_obs_and_print_results_refuse_a_header_only_helpfile(tmp_path):
    """Both readers pass min_rows=1, so a helpfile with a header and no rows raises
    HelpfileFormatError rather than an IndexError from the last-row lookup."""
    from proteus.inference.utils import get_obs, print_results
    from proteus.utils.coupler import HelpfileFormatError

    wdir = tmp_path / 'workers' / 'w_0' / 'i_0'
    wdir.mkdir(parents=True)
    (wdir / 'runtime_helpfile.csv').write_text('P_surf\tH2O_vmr\n', encoding='utf-8')
    (wdir / 'init_coupler.toml').write_text('[planet]\nmass_tot = 1.0\n')
    D = {'X': torch.tensor([[0.5]]), 'Y': torch.tensor([[1.0]])}
    config = {'observables': {'H2O_vmr': 0.9}, 'parameters': {'planet.mass_tot': [0.5, 1.5]}}

    with pytest.raises(HelpfileFormatError, match='0 data rows'):
        get_obs(str(wdir / 'runtime_helpfile.csv'), observables=['H2O_vmr'])
    with pytest.raises(HelpfileFormatError, match='0 data rows'):
        print_results(D, [{'worker': 0, 'task_id': 0}], config, str(tmp_path), n_init=0)


def test_get_obs_zeroes_vmr_and_mmw_when_atmosphere_has_escaped(tmp_path):
    """When P_surf is below 1e-30 the atmosphere has effectively
    escaped; ``get_obs`` overwrites every ``*_vmr`` and the mean
    molecular weight to zero so downstream consumers do not divide by
    a vanishing pressure. Discrimination: the H2O_vmr written to disk
    (0.5) must be overwritten by 0.0 in the returned series.
    """
    from proteus.inference.utils import get_obs

    csv = tmp_path / 'runtime_helpfile.csv'
    _write_runtime_csv(csv, p_surf=1.0e-40, h2o_vmr=0.5, co2_vmr=0.5)

    result = get_obs(str(csv), observables=['atm_kg_per_mol', 'H2O_vmr', 'CO2_vmr'])

    assert result['atm_kg_per_mol'] == 0.0
    assert result['H2O_vmr'] == 0.0
    assert result['CO2_vmr'] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('p_surf', 'lost'), [(0.0, True), (9.9e-31, True), (1.0e-30, False)])
def test_get_obs_zeroes_the_atmosphere_below_the_pressure_floor_only(tmp_path, p_surf, lost):
    """Below 1e-30 bar the composition and the element masses of the atmosphere are zero;
    at the floor the row is kept. The interior is kept in both cases."""
    from proteus.inference.utils import get_obs

    row = {'atm_kg_per_mol': 0.018, 'H2O_vmr': 0.7, 'CO2_vmr': 0.3, 'C_kg_atm': 2.0e19}
    csv = tmp_path / 'runtime_helpfile.csv'
    columns = {'P_surf': p_surf, 'R_int': 7.1e6, **row}
    csv.write_text('\t'.join(columns) + '\n' + '\t'.join(map(str, columns.values())) + '\n')

    result = get_obs(csv, ['R_int', *row])

    assert result['R_int'] == pytest.approx(7.1e6)
    expected = dict.fromkeys(row, 0.0) if lost else row
    assert {k: result[k] for k in row} == expected


def test_print_results_reports_no_composition_for_a_lost_atmosphere(tmp_path, caplog):
    """The table of the best fit gives a mixing ratio of zero for a run that lost its
    atmosphere, not the old value in the last row, so it agrees with the objective."""
    from proteus.inference.utils import print_results

    case = tmp_path / 'workers' / 'w_0' / 'i_0'
    case.mkdir(parents=True)
    (case / 'runtime_helpfile.csv').write_text('P_surf\tH2O_vmr\n0.0\t0.75\n')
    (case / 'init_coupler.toml').write_text('[planet]\nmass_tot = 1.0\n')
    D = {'X': torch.tensor([[0.5]]), 'Y': torch.tensor([[1.0]])}
    config = {'observables': {'H2O_vmr': 0.5}, 'parameters': {'planet.mass_tot': [0.5, 1.5]}}

    with caplog.at_level('INFO'):
        best = print_results(D, [{'worker': 0, 'task_id': 0}], config, str(tmp_path), n_init=0)

    assert str(best) == str(case / 'init_coupler.toml')
    line = next(m for m in caplog.messages if m.startswith('H2O_vmr'))
    assert line.split()[1:] == ['5.0000e-01', '0.0000e+00', '-100.000']


# ---------------------------------------------------------------------------
# print_results
# ---------------------------------------------------------------------------


def _make_worker_dir(root, worker, iteration, *, obs_value, param_value):
    """Build the worker dir layout expected by ``print_results``:
    ``<output>/workers/w_<worker>/i_<iteration>/`` containing
    ``runtime_helpfile.csv`` and ``init_coupler.toml``.
    """
    wdir = root / 'workers' / f'w_{worker}' / f'i_{iteration}'
    wdir.mkdir(parents=True)
    csv = wdir / 'runtime_helpfile.csv'
    _write_runtime_csv(csv, p_surf=1.0e7, h2o_vmr=obs_value, co2_vmr=0.5)
    toml_path = wdir / 'init_coupler.toml'
    toml_path.write_text(f'[planet]\nmass_tot = {param_value}\n')
    return wdir


def test_print_results_returns_best_input_toml_path_and_logs_summary(tmp_path, caplog):
    """``print_results`` selects the entry with the maximum objective
    (excluding the first ``n_init`` entries) and returns the path to
    that case's input TOML. Discrimination: with the second non-init
    entry holding the largest Y, the returned path must reference
    iteration 1 (not the init or the larger-index entry).
    """
    from proteus.inference.utils import print_results

    # Three runs; the first is the initial guess (n_init=1), so only entries
    # 1 and 2 are eligible. Entry 1 has the largest Y and must be picked.
    _make_worker_dir(tmp_path, worker=0, iteration=0, obs_value=0.1, param_value=0.5)
    best_dir = _make_worker_dir(tmp_path, worker=0, iteration=1, obs_value=0.9, param_value=1.0)
    _make_worker_dir(tmp_path, worker=0, iteration=2, obs_value=0.5, param_value=1.5)

    D = {
        'X': torch.tensor([[0.0], [1.0], [0.5]]),
        'Y': torch.tensor([[-1.0], [5.0], [2.0]]),
    }
    logs = [
        {'worker': 0, 'task_id': 0},
        {'worker': 0, 'task_id': 1},
        {'worker': 0, 'task_id': 2},
    ]
    config = {
        'observables': {'H2O_vmr': 0.9},
        'parameters': {'planet.mass_tot': [0.5, 1.5]},
    }

    with caplog.at_level(logging.INFO, logger='fwl.proteus.inference.utils'):
        result = print_results(D, logs, config, str(tmp_path), n_init=1)

    # Discrimination: result must point at iteration 1's input TOML.
    assert str(result).endswith('i_1/init_coupler.toml')
    assert str(best_dir / 'init_coupler.toml') == str(result)
    # The summary log must announce the best-case step number relative
    # to the initial-guess offset (i_opt - n_init + 1 = 1).
    assert any('Best case was step 1' in rec.message for rec in caplog.records)


def test_print_results_reports_true_parameters_beside_best_fit(tmp_path, caplog):
    """With a ``[truth]`` table the parameter summary lists the true value
    beside the best-fit value; without one the true column is absent.
    """
    from proteus.inference.utils import print_results

    _make_worker_dir(tmp_path, worker=0, iteration=0, obs_value=0.1, param_value=0.5)
    _make_worker_dir(tmp_path, worker=0, iteration=1, obs_value=0.9, param_value=1.25)
    D = {'X': torch.tensor([[0.0], [0.75]]), 'Y': torch.tensor([[-1.0], [5.0]])}
    logs = [{'worker': 0, 'task_id': 0}, {'worker': 0, 'task_id': 1}]
    config = {
        'observables': {'H2O_vmr': 0.9},
        'parameters': {'planet.mass_tot': [0.5, 1.5]},
        'truth': {'planet.mass_tot': 1.1},
    }

    with caplog.at_level(logging.INFO, logger='fwl.proteus.inference.utils'):
        print_results(D, logs, config, str(tmp_path), n_init=1)
    rows = [r.message for r in caplog.records if r.message.startswith('planet.mass_tot')]
    assert len(rows) == 2  # the summary row and the ensemble-statistics row
    assert '1.1000e+00' in rows[0] and '1.2500e+00' in rows[0]
    # The true value precedes the best fit, as the header states.
    assert rows[0].index('1.1000e+00') < rows[0].index('1.2500e+00')

    caplog.clear()
    del config['truth']
    with caplog.at_level(logging.INFO, logger='fwl.proteus.inference.utils'):
        print_results(D, logs, config, str(tmp_path), n_init=1)
    assert not any('True' in r.message and 'Parameter' in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# get_kernel: Matern branches and error contract
# ---------------------------------------------------------------------------


def test_get_kernel_mat12_returns_matern_with_nu_half():
    """get_kernel('MAT1/2', d) builds a once-differentiable Matern kernel (nu=0.5)."""
    from gpytorch.kernels import MaternKernel

    from proteus.inference.utils import get_kernel

    result = get_kernel('MAT1/2', d=2)

    assert isinstance(result, MaternKernel)
    assert result.nu == pytest.approx(0.5)
    assert result.nu != pytest.approx(1.5)
    assert result.nu != pytest.approx(2.5)

    # ARD: lengthscale shape must be (1, d) for d=2 dimensions.
    assert result.lengthscale.shape[-1] == 2


def test_get_kernel_mat32_returns_matern_with_nu_three_halves():
    """get_kernel('MAT3/2', d) builds a once-mean-square-differentiable Matern (nu=1.5).

    nu=1.5 is the default used in the vanilla-BO kernel prior (Hvarfner 2024).
    A regression that wired this branch to nu=0.5 or nu=2.5 would change
    the inductive bias of the surrogate across the whole BO campaign.
    """
    from gpytorch.kernels import MaternKernel

    from proteus.inference.utils import get_kernel

    result = get_kernel('MAT3/2', d=3)

    assert isinstance(result, MaternKernel)
    assert result.nu == pytest.approx(1.5)
    # Discrimination: wrong-nu branches differ by exactly 1.0 or 0.5.
    assert abs(result.nu - 0.5) > 0.5
    assert abs(result.nu - 2.5) > 0.5
    assert result.lengthscale.shape[-1] == 3


def test_get_kernel_mat52_returns_matern_with_nu_five_halves():
    """get_kernel('MAT5/2', d) builds a twice-mean-square-differentiable Matern (nu=2.5).

    nu=2.5 produces smoother sample paths than nu=1.5 or 0.5. Checking the
    stored nu guards against a copy-paste error between the MAT3/2 and MAT5/2
    branches (using nu=1.5 instead of 2.5), which would degrade optimisation
    quality on smooth physics objectives without any error.
    """
    from gpytorch.kernels import MaternKernel

    from proteus.inference.utils import get_kernel

    result = get_kernel('MAT5/2', d=1)

    assert isinstance(result, MaternKernel)
    assert result.nu == pytest.approx(2.5)
    # Discrimination: a MAT3/2 regression would land at 1.5, more than 0.5 below.
    assert result.nu > 2.0
    assert result.lengthscale.shape[-1] == 1


def test_get_kernel_raises_for_unknown_kernel_name():
    """get_kernel raises ValueError for names outside the documented set.

    The error must fire before any kernel object is built, so no partial
    state is returned. An unknown kernel name from a mis-configured
    infer.toml must surface as a clear diagnostic rather than a silent
    None return or a cryptic GPyTorch exception.

    Discrimination: each of the four valid names is also exercised (implicitly
    by the three tests above) to confirm the error fires only on invalid input.
    """
    from proteus.inference.utils import get_kernel

    with pytest.raises(ValueError, match='Unknown kernel'):
        get_kernel('POLY', d=2)

    with pytest.raises(ValueError, match='Unknown kernel'):
        get_kernel('', d=2)

    # Edge: case-sensitive, 'rbf' is not 'RBF'.
    with pytest.raises(ValueError, match='Unknown kernel'):
        get_kernel('rbf', d=2)


# ---------------------------------------------------------------------------
# Accounting for the evaluations that failed
# ---------------------------------------------------------------------------


def test_print_results_reads_the_best_run_helpfile_in_place(tmp_path, caplog):
    """The best run's helpfile is read through the exact reader: an empty field
    before H2O_vmr leaves the reported best-fit value at 0.9, not NaN."""
    from proteus.inference.utils import print_results

    wdir = tmp_path / 'workers' / 'w_0' / 'i_0'
    wdir.mkdir(parents=True)
    (wdir / 'runtime_helpfile.csv').write_text(
        'P_surf\tR_xuv\tH2O_vmr\n1.0e7\t\t0.9\n', encoding='utf-8'
    )
    (wdir / 'init_coupler.toml').write_text('[planet]\nmass_tot = 1.0\n')
    D = {'X': torch.tensor([[0.5]]), 'Y': torch.tensor([[1.0]])}
    config = {'observables': {'H2O_vmr': 0.9}, 'parameters': {'planet.mass_tot': [0.5, 1.5]}}

    with caplog.at_level(logging.INFO, logger='fwl.proteus.inference.utils'):
        print_results(D, [{'worker': 0, 'task_id': 0}], config, str(tmp_path), n_init=0)

    line = next(rec.message for rec in caplog.records if rec.message.startswith('H2O_vmr'))
    assert '9.0000e-01    9.0000e-01' in line
    assert 'nan' not in line


def test_print_results_counts_unscored_runs_and_refuses_a_study_with_no_fit(tmp_path, caplog):
    """Evaluations that failed, and those that completed on an excluded status,
    both carry the failure score rather than a fit quality, so the summary says
    how many of them there were. The objective value alone cannot tell the two
    apart, so the wording covers both. When no optimisation evaluation produced
    a fit quality there is no best fit at all, and the summary stops rather than
    reporting the least-bad run as an inference result.
    """
    from proteus.inference.objective import BAD_OBJ_VALUE
    from proteus.inference.utils import print_results

    _make_worker_dir(tmp_path, worker=0, iteration=0, obs_value=0.1, param_value=0.5)
    _make_worker_dir(tmp_path, worker=0, iteration=1, obs_value=0.9, param_value=1.0)
    best_dir = _make_worker_dir(tmp_path, worker=0, iteration=2, obs_value=0.5, param_value=1.5)

    logs = [
        {'worker': 0, 'task_id': 0},
        {'worker': 0, 'task_id': 1},
        {'worker': 0, 'task_id': 2},
    ]
    config = {
        'observables': {'H2O_vmr': 0.9},
        'parameters': {'planet.mass_tot': [0.5, 1.5]},
    }

    # One of the two optimisation evaluations failed; the other is still the
    # best fit and must be reported normally.
    D = {
        'X': torch.tensor([[0.0], [1.0], [0.5]]),
        'Y': torch.tensor([[-1.0], [BAD_OBJ_VALUE], [2.0]]),
    }
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.inference.utils'):
        result = print_results(D, logs, config, str(tmp_path), n_init=1)
    assert str(best_dir / 'init_coupler.toml') == str(result)
    assert any(
        '1 of 2 optimisation evaluations carry the failure score' in r.message
        for r in caplog.records
    )

    # Discrimination: the same study with no failure score present reports no
    # count, so the message above tracks the data and is not emitted always.
    caplog.clear()
    D_clean = {
        'X': torch.tensor([[0.0], [1.0], [0.5]]),
        'Y': torch.tensor([[-1.0], [1.0], [2.0]]),
    }
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.inference.utils'):
        print_results(D_clean, logs, config, str(tmp_path), n_init=1)
    assert not [r for r in caplog.records if 'carry the failure score' in r.message]

    # No optimisation evaluation produced a fit quality: nothing to report.
    D_dead = {
        'X': torch.tensor([[0.0], [1.0], [0.5]]),
        'Y': torch.tensor([[-1.0], [BAD_OBJ_VALUE], [BAD_OBJ_VALUE]]),
    }
    with pytest.raises(
        RuntimeError, match='None of the 2 optimisation evaluations produced a fit quality'
    ):
        print_results(D_dead, logs, config, str(tmp_path), n_init=1)
