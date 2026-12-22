"""Submit isolated PROTEUS regime runs and compare their physical landmarks."""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tomllib
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import toml

INPUT = Path(__file__).resolve().parents[1] / 'input' / 'regimes'
# Expected PROTEUS stop codes outside the cooling cases. Other jobs stop on iterations.
END = {
    1: 14,
    2: 10,
    7: 14,
    8: 14,
    9: 15,
    13: 14,
    14: 14,
    19: 10,
    26: 15,
}
EVENTS = {10, 11, 15, 18, 20, 21}
FIELDS = ('T_magma', 'Phi_global', 'R_int', 'P_surf', 'F_atm')
COOLING_CASES = {3, 4, 12, 17}
INSTALLATION = ('modules', 'tables', 'packages', 'python')
MODULES = {
    'agni',
    'aragog',
    'atmodeller',
    'calliope',
    'lovepy',
    'mors',
    'obliqua',
    'socrates',
    'zalmoxis',
    'zephyrus',
}
TRACK = ('Time', 'M_planet', 'n_impacts_applied', *FIELDS, 'runtime')
MELT = (0.95, 0.4, 0.05, 0.01)
STEP = ('F_int', 'F_cmb', 'Q_radio', 'Q_tidal', 'impact')
CPU_INFO = Path('/proc/cpuinfo')
LIMIT = 86400  # elapsed time in s
RESTART_CLOCK_EXIT = 76
INVALID_RUNTIME_EXIT = 77
INVALID_MELT_EXIT = 78
ENERGY_LIMIT = 0.01
THREADS = (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'JULIA_NUM_THREADS',
    'BLIS_NUM_THREADS',
)


def digest(path, algorithm='sha256'):
    """Return a file digest without buffering the whole file."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write(path, data):
    """Publish a complete JSON record in one rename."""
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


def run(*args, **kwargs):
    """Return command output only on success."""
    return subprocess.check_output(args, text=True, **kwargs).strip()


def advances(frame):
    """Keep the last initial state and each subsequent accepted advance."""
    times = frame.Time.to_numpy()
    if not len(times) or times[0] != 0 or not np.isfinite(times).all():
        raise ValueError('missing or non-finite initial clock')
    dt = np.diff(times)
    if (dt < 0).any() or ((dt == 0) & (times[1:] > 0)).any() or not (dt > 0).any():
        raise ValueError('stalled or reversed clock')
    return frame.iloc[np.flatnonzero(dt > 0)[0] :].reset_index(drop=True)


def check_cooling_end(frame, code, threshold):
    """Require the first solid row or the first molten row at the clock limit in s."""
    if code not in (10, 11):
        raise ValueError(f'unexpected status {code} for cooling run')
    row = frame.iloc[-1]
    prior = frame.iloc[:-1]
    if (
        (prior.Phi_global <= threshold).any()
        or (prior.runtime >= LIMIT).any()
        or (code == 10 and not row.Phi_global <= threshold)
        or (code == 11 and not (row.Phi_global > threshold and row.runtime >= LIMIT))
    ):
        raise ValueError(f'stop predicate failed for status {code}')


def check_end(frame, case, code, stop, short=False):
    """Require the physical predicate and its matching termination code."""
    if case in COOLING_CASES and not short:
        return check_cooling_end(frame, code, stop.solid.phi_crit)
    if code == 11:
        raise TimeoutError('clock limit')
    if code != (13 if short else END.get(case, 12)):
        raise ValueError(f'unexpected status {code} for case {case}')
    row = frame.iloc[-1]
    if code == 10:
        ok = row.Phi_global <= stop.solid.phi_crit
    elif code == 13:
        ok = len(frame) >= 2 and frame.Time.iloc[-2] < stop.time.maximum <= row.Time
    elif code == 14:
        pair = frame.tail(2)
        residual = pair.F_atm - pair.F_tidal - pair.F_radio
        ok = (
            len(pair) == 2
            and pair.Time.iloc[0] > 0
            and (
                (pair.atm_fluxes_carried == 0)
                & (pair.atm_converged == 1)
                & (abs(residual) <= 1 + 0.001 * abs(pair.F_atm))
            ).all()
        )
    elif code == 15:
        ok = frame.P_surf.max() > stop.escape.p_stop >= row.P_surf and row.esc_kg_cumulative > 0
    else:
        ok = len(frame) == 13
    if not ok:
        raise ValueError(f'stop predicate failed for status {code}')


def escape_budget(frame, elements, profile=None):
    """Compare step debits with the losses from each initial inventory in kg."""
    from proteus.utils.constants import secs_per_year

    rows = frame.iloc[1:]
    dt = np.diff(frame.Time) * secs_per_year
    rate = rows.esc_rate_total.to_numpy()
    step = rows.esc_step_kg.to_numpy()
    expected = np.cumsum(np.r_[frame.esc_kg_cumulative.iloc[0], step])
    # The recorded age can round away part of a short step at late times.
    upper = rate * (dt + np.spacing(rows.Time.to_numpy()) * secs_per_year)
    if (
        (rate < 0).any()
        or (step < 0).any()
        or (step > upper * (1 + 4 * np.finfo(float).eps)).any()
        or not np.array_equal(expected, frame.esc_kg_cumulative)
    ):
        raise ValueError('inconsistent escape ledger')
    seconds = np.divide(step, rate, out=np.zeros_like(dt), where=rate > 0)
    out = {}
    for e in elements:
        prefix = e + '_kg_'
        mass = frame[prefix + 'total']
        floor = frame[prefix + 'floor_deleted']
        rates = rows['esc_rate_' + e].to_numpy()
        applied = rates @ seconds
        deleted = floor.iloc[-1] - floor.iloc[0]
        out[prefix + 'requested'] = rates @ dt
        out[prefix + 'escaped'] = applied
        out[prefix + 'deleted'] = deleted
        if profile is not None:
            profile['delta_' + prefix + 'requested'] = np.cumsum(np.r_[0.0, rates * dt])
            profile['delta_' + prefix + 'escaped'] = np.cumsum(np.r_[0.0, rates * seconds])
            profile['delta_' + prefix + 'deleted'] = floor.to_numpy()
        initial = mass.iloc[0]
        error = initial - mass.iloc[-1] - applied - deleted
        if (
            (rates < 0).any()
            or (rates > rate * (1 + 1e-12)).any()
            or (np.diff(floor) < 0).any()
            or abs(error) > (0.01 * initial if initial else 1e4)
        ):
            raise ValueError(f'{e} escape imbalance of {error:g} kg')
    return out


def closure(frame, cfg, profile=None):
    """Check reservoir masses in kg and reconstruct cumulative heat in J."""
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('non-finite helpfile')
    rtol, threshold = cfg.outgas.solver_rtol, cfg.outgas.mass_thresh
    for value in (rtol, threshold):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError('invalid element mass tolerance')
    # A full chemistry threshold can exceed the deficit in a trace element.
    margin = min(threshold, 1e4)
    out = {}
    failed = []
    elements = 'HCNSO' if cfg.planet.fO2_source == 'from_O_budget' else 'HCNS'
    for element in 'HCNSO':
        prefix = element + '_kg_'
        total = frame[prefix + 'total']
        parts = sum(
            frame[prefix + k] for k in ('atm', 'liquid', 'solid', 'condensed', 'sealed')
        )
        errors = abs(parts - total)
        error = errors.max()
        out[prefix + 'error'] = error
        if profile is not None:
            profile['peak_' + prefix + 'error'] = errors.to_numpy()
        print(f'{prefix}error = {error} kg')
        if (total < 0).any() or (errors > margin + rtol * total).any():
            failed.append(element)
        if element not in elements:
            out['O_change_kg'] = total.iloc[-1] - total.iloc[0]
            if profile is not None:
                profile['delta_O_change_kg'] = total.to_numpy()
    if failed:
        raise ValueError(f'{failed} reservoir imbalance')
    counts = frame.n_impacts_applied.to_numpy()
    if counts[0] != 0 or not np.isin(np.diff(counts), (0, 1)).all():
        raise ValueError('inconsistent impact count')
    for index, (_, segment) in enumerate(frame.groupby('n_impacts_applied', sort=False)):
        if profile is not None and len(segment) != len(frame):
            raise ValueError('unexpected impact in cooling trajectory')
        budget = escape_budget(segment, elements, profile)
        suffix = f'_after_impact_{index}' if index else ''
        out.update({k + suffix: v for k, v in budget.items()})
    if (frame.E_state_cons_J.iloc[1:] == 0).any():
        raise ValueError('missing Aragog heat ledger')
    heat = frame.step_dE_state_heat_J + frame.step_dE_impact_J
    flux = sum(frame[f'step_dE_{k}_J'] for k in STEP)
    for name, increment in (
        ('E_state_heat_cons_J', heat),
        ('dE_predicted_cons_J', flux),
        ('solver_residual_J', frame.step_solver_residual_J),
    ):
        actual = frame[name].to_numpy()
        expected = np.cumsum(np.r_[actual[0], increment.iloc[1:]])
        # Round-off in sequential additions scales with the sum of absolute terms.
        scale = np.cumsum(np.r_[abs(actual[0]), abs(increment.iloc[1:])])
        if (abs(expected - actual) > 16 * np.finfo(float).eps * np.maximum(scale, 1)).any():
            raise ValueError(f'inconsistent {name}')
    if not np.allclose(
        frame.E_state_heat_cons_J - frame.dE_predicted_cons_J,
        frame.E_residual_cons_J,
        atol=1.0,
        rtol=1e-12,
    ):
        raise ValueError('inconsistent energy residual')
    for key in ('E_residual_cons_frac', 'solver_residual_J', 'E_core_residual_frac'):
        residual = frame[key].abs()
        out[key] = (residual.iloc[1:] if key == 'E_residual_cons_frac' else residual).max()
        if profile is not None:
            profile['peak_' + key] = residual.to_numpy()
    return out


def solver_cost(folder):
    """Count ledger warnings and pair each solver count with its own start line."""
    version = misses = None
    peak = start = end = phi = None
    for path in sorted(folder.glob('proteus_[0-9]*.log')):
        pending = None
        misses = misses or 0
        with path.open(errors='replace') as stream:
            for line in stream:
                if 'Interior module' in line and 'aragog version ' in line:
                    version = line.split('aragog version ', 1)[1].strip()
                if 'EntropySolver:' not in line:
                    continue
                misses += 'CMB closure ledger miss' in line or 'CMB ledger miss' in line
                if 'integrating from' in line:
                    pending = re.search(
                        r'integrating from (\S+) to (\S+) yr \(Phi_init=([^,)]+)', line
                    )
                elif pending and (
                    count := re.search(r'EntropySolver: (\d+) internal steps', line)
                ):
                    steps = int(count[1])
                    if peak is None or steps > peak:
                        peak = steps
                        start, end, phi = map(float, pending.groups())
                        if not np.isfinite([start, end, phi]).all():
                            raise ValueError('non-finite solver call')
                    pending = None
    return dict(
        aragog_version=version,
        ledger_misses=misses,
        max_internal_steps=peak,
        call_start_yr=start,
        call_end_yr=end,
        phi_init=phi,
    )


def booked_spikes(frame):
    """Locate isolated peaks in booked CMB flux (W/m²) at smooth temperature."""
    from proteus.utils.constants import secs_per_year

    dt = np.diff(frame.Time)
    radius = frame.R_core.to_numpy()[:-1]
    if (dt <= 0).any() or (radius <= 0).any():
        raise ValueError('invalid step duration or core radius')
    flux = frame.step_dE_F_cmb_J.to_numpy()[1:] / (4 * np.pi * radius**2 * dt * secs_per_year)
    slope = np.diff(frame.T_cmb) / dt
    if not np.isfinite([flux, slope]).all():
        raise ValueError('non-finite core heat flux or temperature slope')
    left, right = slope[1:-1], slope[2:]
    smooth = (np.sign(left) == np.sign(right)) & (
        np.maximum(abs(left), abs(right)) <= 2 * np.minimum(abs(left), abs(right))
    )
    peak = abs(flux[1:-1]) > np.maximum(1, 10 * np.maximum(abs(flux[:-2]), abs(flux[2:])))
    return [
        dict(time_yr=float(frame.Time.iloc[i + 2]), flux_W_m2=float(flux[i + 1]))
        for i in np.flatnonzero(peak & smooth)
    ]


def surface_history(frame):
    """Count limited surface rises and measure late cooling on the full run.

    Parameters
    ----------
    frame : pandas.DataFrame
        Accepted rows with time in yr, temperature in K and a dimensionless clip flag.

    Returns
    -------
    dict
        Clip count, first and last ages in yr and largest fall in K after row 30.
        A missing age or an empty interval has value None.
    """
    flags = frame.T_magma_clipped
    if not flags.isin([0, 1]).all():
        raise ValueError('invalid T_magma_clipped')
    times = frame.Time[flags > 0]
    falls = -np.diff(frame.T_magma.to_numpy()[29:])
    return dict(
        clipped_rows=len(times),
        first_clip_yr=float(times.iloc[0]) if len(times) else None,
        last_clip_yr=float(times.iloc[-1]) if len(times) else None,
        max_fall_K=float(falls.max(initial=0)) if len(falls) else None,
    )


def run_flags(frame, folder, offset=0):
    """Measure residuals and costs over all advances, including the restart prefix."""
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('non-finite helpfile')
    rows = frame.iloc[1:]
    residual = abs(rows.E_residual_cons_frac)
    excess = rows.Time[residual > ENERGY_LIMIT]
    elapsed = np.diff(frame.runtime)
    if offset and offset < len(elapsed):
        # The resumed process measures wall time from its own start.
        elapsed[offset] = frame.runtime.iloc[offset + 1]
    if (elapsed < 0).any():
        raise ValueError('decreasing runtime within a leg')
    cost = solver_cost(folder)
    marks = []
    if (cost['max_internal_steps'] or 0) > 20000:
        marks.append('many_internal_steps')
    if elapsed.max() > 300:
        marks.append('slow_row')
    surface = surface_history(frame)
    if surface['clipped_rows']:
        marks.append('T_magma_clipped')
    return dict(
        max_abs_residual=float(residual.max()),
        first_excess_yr=float(excess.iloc[0]) if len(excess) else None,
        booked_cmb_flux_spikes=booked_spikes(frame),
        max_row_s=float(elapsed.max()),
        marks=marks,
        **surface,
        **cost,
    )


def inspect_run(frame, cfg, folder, offset=0, profile=None):
    """Measure a run or prefix and fill the optional profile with per-row diagnostics."""
    flags = run_flags(frame, folder, offset)
    failure = None
    try:
        diagnostics = closure(frame, cfg, profile)
    except ValueError as exc:
        # Keep the timing and energy record when a separate ledger fails.
        diagnostics = {}
        failure = str(exc)
    return flags, diagnostics, failure


def check_sample(sample, seed):
    """Reject failed ledgers before a run enters a reference or a comparison."""
    peak = sample['flags']['max_abs_residual']
    if not np.isfinite(peak) or not 0 <= peak <= ENERGY_LIMIT:
        raise ValueError(f'seed {seed} energy residual {peak} outside [0, {ENERGY_LIMIT}]')
    flags = sample['flags']
    if (flags['clipped_rows'] > 0) != ('T_magma_clipped' in flags['marks']):
        raise ValueError(f'seed {seed} inconsistent surface clip mark')
    if sample.get('failure'):
        raise ValueError(f'seed {seed}: {sample["failure"]}')


def landmarks(frame, ages):
    """Interpolate at common ages and at downward crossings, without extrapolation.

    Parameters
    ----------
    frame : pandas.DataFrame
        Accepted rows, including the start of the comparison window.
    ages : sequence of float
        Model times in yr from the reference.

    Returns
    -------
    dict
        Endpoints, extrema, samples in the helpfile units and crossing times in yr.
    """
    t = frame.Time.to_numpy()
    phi = frame.Phi_global.to_numpy()
    jumps = np.diff(frame.n_impacts_applied) != 0
    out = {
        'end_yr': t[-1],
        'M_planet': frame.M_planet.iloc[0],
        'steps': len(t) - 1,
        'remelts': int(((phi[:-1] <= 0.4) & (phi[1:] > 0.4)).sum()),
    }
    for key in FIELDS:
        y = frame[key].to_numpy()
        out.update({key: y[-1], key + '_min': min(y), key + '_max': max(y)})
        for age in ages:
            i = np.searchsorted(t, age)
            if i == len(t) or age < t[0] or (age != t[i] and jumps[i - 1]):
                raise ValueError(f'no continuous bracket for {age} yr')
            out[f'{key}@{age}'] = np.interp(age, t, y)
    for f in MELT:
        indices = np.flatnonzero((phi[:-1] > f) & (phi[1:] <= f) & ~jumps)
        out[f'count_{f}'] = len(indices)
        if len(indices):
            for label, i in [('first', indices[0]), ('last', indices[-1])]:
                out[f'{label}_{f}_yr'] = t[i] + (t[i + 1] - t[i]) * (phi[i] - f) / (
                    phi[i] - phi[i + 1]
                )
    return out


def compare(values, reference, spread):
    """Return all shifts outside scatter and cost increases above a factor of 1.5."""
    if not values or values.keys() != reference.keys() or reference.keys() != spread.keys():
        raise ValueError('missing metric or changed crossings')
    changes = {}
    for key, base in reference.items():
        value, tolerance = values[key], spread[key]
        if not np.isfinite([value, base, tolerance]).all() or tolerance < 0:
            raise ValueError(f'invalid metric {key}')
        delta = value - base
        cost = key in ('steps', 'wall_s')
        if value > 1.5 * base if cost else abs(delta) > tolerance:
            percent = 100 * float(delta) / abs(float(base)) if base else None
            if not np.isfinite(delta) or (percent is not None and not np.isfinite(percent)):
                raise ValueError(f'non-finite change in {key}')
            primary = key == 'solid_yr' or key.startswith(
                ('T_magma', 'Phi_global', 'R_int', 'first_', 'last_')
            )
            changes[key] = {
                'delta': delta,
                'percent': percent,
                'review': 'owner'
                if primary and percent is not None and abs(percent) > 1
                else 'review',
            }
    return changes


def event_index(case, frame):
    """Locate a physical event on a continuous trajectory, in accepted steps."""
    if case in (10, 11):
        mask = frame.age_star >= (1e10 if case == 10 else 1e9)
    elif case == 15:
        mask = frame.H2O_bar > frame.N2_bar
        mask &= ~mask.shift(fill_value=True)
    elif case == 18:
        dr = frame.R_int.diff()
        mask = (dr <= 0) & (dr.shift(-1) > 0)
    elif case == 20:
        mask = frame.evection_zone == 1
    else:
        mask = frame.Phi_global < 0.4
    indices = np.flatnonzero(mask)
    if case == 18:
        indices = indices[-1:]
    if not len(indices) or indices[0] <= 4:
        raise ValueError(f'no usable event for case {case}')
    return int(indices[0])


def kick(seed):
    """Perturb the first nonzero CVODE state once and record the actual input."""
    from aragog.solver.entropy_solver import EntropySolver

    solve = EntropySolver._solve_cvode

    def first(self, start_time, end_time, y0, *args, **kwargs):
        """Pass the perturbed initial state to the original CVODE routine."""
        EntropySolver._solve_cvode = solve
        state = y0 * (1 + 1e-14 * np.random.default_rng(seed).standard_normal(y0.shape))
        if not np.isfinite(state).all() or np.array_equal(state, y0):
            raise ValueError('ineffective perturbation')
        np.savez_compressed('start.npz', plain=y0, perturbed=state)
        return solve(self, start_time, end_time, state, *args, **kwargs)

    EntropySolver._solve_cvode = first


def julia_manifest_digest():
    """Return the active Julia manifest checksum when Julia exposes its project."""
    jl = getattr(sys.modules.get('juliacall'), 'Main', None)
    project = jl.Base.active_project() if jl is not None else None
    if not project:
        return None
    path = jl.Base.project_file_manifest_path(project)
    if path and Path(str(path)).is_file():
        return digest(Path(str(path)))
    return None


def provenance(job, cfg):
    """Check the target checkout and record the software and input data actually used."""
    from importlib.metadata import distributions, version

    from packaging.utils import canonicalize_name

    import proteus
    from proteus.data import (
        EOS_PALEOS_IRON,
        EOS_PALEOS_MGSIO3,
        EOS_PALEOS_MGSIO3_UNIFIED,
        dataset_dir,
        missing_files,
        spectral_file_key,
    )

    root = Path(os.environ['PROTEUS_DIR']).resolve()
    if not Path(proteus.__file__).resolve().is_relative_to(root / 'src'):
        raise ValueError(f'wrong PROTEUS import: {proteus.__file__}')
    paths = ('src', 'input/all_options.toml', 'input/tutorials/tutorial_earth_moon.json')
    modules = {}
    for folder in (root, *root.iterdir(), *root.parent.glob('modules/*')):
        name = folder.name.lower()
        if folder != root and (name not in MODULES or not (folder / '.git').exists()):
            continue
        git = ('git', '-C', folder)
        sha = run(*git, 'rev-parse', 'HEAD')
        check = paths if folder == root else ('.',)
        if folder != root and name == 'socrates':
            check = ('.', ':(exclude)make/Mk_cmd')
        dirty = run(*git, 'status', '--porcelain', '--untracked-files=no', '--', *check)
        if folder == root and (dirty or sha != job['sha']):
            raise ValueError('install differs from requested commit')
        if dirty:
            raise ValueError(f'modified module checkout: {folder.name}')
        if modules.setdefault(name, sha) != sha:
            raise ValueError(f'conflicting module checkouts: {folder.name}')
    tables = {}
    atm = cfg.atmos_clim
    for key in (
        EOS_PALEOS_IRON,
        EOS_PALEOS_MGSIO3,
        EOS_PALEOS_MGSIO3_UNIFIED,
        spectral_file_key(atm.spectral_group, atm.spectral_bands),
    ):
        folder = dataset_dir(key)
        if missing_files(key) or not folder.is_dir():
            raise FileNotFoundError(folder)
        files = {
            str(f.relative_to(folder.parent)): digest(f, 'md5')
            for f in folder.rglob('*')
            if f.is_file() and not re.search(r'\.cache\.pkl(?:\.tmp\..*)?$', f.name)
        }
        if not files:
            raise ValueError(f'empty dataset {key}')
        tables[key] = files
    cpu = next(
        s.split(':', 1)[1].strip()
        for s in CPU_INFO.read_text().splitlines()
        if s.startswith('model name')
    )
    host = platform.node().split('.')[0]
    if job['host'] != 'habrok' and job['host'] != host:
        raise ValueError(f'unexpected host {host}')
    machine = [
        'habrok' if job['host'] == 'habrok' else 'norma',
        cpu,
        len(os.sched_getaffinity(0)),
    ]
    packages = {canonicalize_name(dist.name) for dist in distributions() if dist.name}
    write(
        Path('manifest.json'),
        dict(
            job=job,
            host=host,
            machine=machine,
            modules=modules,
            tables=tables,
            python=sys.version,
            command=sys.argv,
            threads={k: os.environ[k] for k in THREADS},
            packages={name: version(name) for name in sorted(packages)},
            rad_dir=os.environ.get('RAD_DIR'),
        ),
    )
    return machine


def atmosphere_flags(path):
    """Read the scalar continuum and transparency flags from an AGNI snapshot."""
    from netCDF4 import Dataset

    with Dataset(path) as ds:
        flags = [ds.variables.get(name) for name in ('flag_continuum', 'transparent')]
        if all(v is not None and v.shape == () and v.dtype == 'S1' for v in flags):
            pair = tuple(v[...].item() for v in flags)
            if pair in ((b'y', b'n'), (b'n', b'y')):
                return pair
    raise ValueError(f'invalid atmosphere flags in {path}')


def run_leg(model, agni, resume):
    """Check each AGNI file after the atomic write, including on resume."""
    from unittest.mock import patch

    save = agni.write_atmos_ncdf
    checks = 0

    def checked_save(atmos, dirs, time, suffix='_atm.nc'):
        """Require a new snapshot even when several rows share a time stamp."""
        nonlocal checks
        path = Path(dirs['output']) / 'data' / (agni.format_subyear_time(time) + suffix)
        before = path.stat().st_ino if path.exists() else None
        save(atmos, dirs, time, suffix)
        if not path.is_file() or path.stat().st_ino == before:
            raise ValueError(f'stale atmosphere file {path}')
        atmosphere_flags(path)
        checks += 1

    with patch.object(agni, 'write_atmos_ncdf', checked_save):
        model.start(offline=True, resume=resume)
    if not checks:
        raise ValueError('no atmosphere snapshots')


@contextmanager
def check_impact_melt():
    """Check the landing step after interior evolution and before the impact changes the melt."""
    from unittest.mock import patch

    from proteus.accretion import wrapper

    apply = wrapper.apply_impact

    def checked(handler, event):
        """Require a melt fraction below 0.4 before remelting."""
        if not 0 <= handler.hf_row['Phi_global'] < 0.4:
            raise ValueError('impact did not follow partial solidification')
        return apply(handler, event)

    with patch.object(wrapper, 'apply_impact', checked):
        yield


def evection_rows(frame, folder):
    """Replace the unbounded time step cap with the zone stored in each orbit snapshot."""
    from netCDF4 import Dataset

    from proteus.utils.helper import format_subyear_time

    cap = frame.evection_dt_cap_yr
    if cap.isna().any() or (cap < 0).any():
        raise ValueError('invalid evection time step cap')
    zone = []
    for age in frame.Time:
        if age == 0:
            zone.append(0)
            continue
        with Dataset(folder / (format_subyear_time(age) + '_orbit.nc')) as ds:
            if ds.Time != age or ds.zone not in (0, 1):
                raise ValueError('inconsistent orbit snapshot')
            zone.append(int(ds.zone))
    # An infinite cap means no time step limit, irrespective of the resonance state.
    return frame.drop(columns='evection_dt_cap_yr').assign(evection_zone=zone)


def leg(config, name, limit=None, resume=False, *, prefix=False):
    """Return the accepted rows and status, or no rows and the exit code for a bad prefix."""
    from proteus import Proteus
    from proteus.atmos_clim import agni
    from proteus.utils.coupler import read_helpfile_table

    config = copy.deepcopy(config)
    target = Path.cwd() / name
    if target.exists() != resume:
        raise ValueError(f'unexpected output directory state: {target}')
    config['params']['out'].update(
        path=str(target), plot_mod='none', write_mod=1, archive_mod='none'
    )
    if limit is not None:
        stop = config['params']['stop']
        stop.update(strict=False)
        stop['time']['minimum'] = 0.0
        # The first 3 rows have zero age. PROTEUS stops when total > maximum.
        stop['iters'].update(enabled=True, minimum=0, maximum=limit + 2)
    path = Path(name + ('-resume' if resume else '') + '.toml')
    path.write_text(toml.dumps(config))
    model = Proteus(config_path=str(path))
    model.init_directories()
    if Path(model.directories['output']).resolve() != target:
        raise ValueError('unexpected output path')
    with check_impact_melt() if model.config.accretion.module == 'timeline' else nullcontext():
        run_leg(model, agni, resume)
    code = int((target / 'status').read_text().splitlines()[0])
    if code == 11 and limit is not None and not prefix:
        raise TimeoutError('clock limit')
    raw = read_helpfile_table(target / 'runtime_helpfile.csv')
    if model.config.orbit.planet_satellite_model == 'ps1d_evec':
        raw = evection_rows(raw, target / 'data')
    if prefix:
        runtime = raw.runtime.to_numpy()
        if (
            not np.isfinite(runtime).all()
            or (runtime < 0).any()
            or (runtime[1:] <= runtime[:-1]).any()
        ):
            return None, INVALID_RUNTIME_EXIT
        if not np.isfinite(raw.Phi_global).all():
            return None, INVALID_MELT_EXIT
    frame = advances(raw)
    if prefix and code == 11:
        return frame, code
    if limit is not None and (code != 12 or len(frame) != limit + 1):
        raise ValueError(f'expected {limit} steps, got {len(frame) - 1} and status {code}')
    return frame, code


def prepare(config, case):
    """Locate a late event with a continuous control before preparing a restart."""
    if case == 20:
        satellite = config['orbit']['satellite']
        satellite['love_number_sat'] = str(
            Path(os.environ['PROTEUS_DIR']) / satellite['love_number_sat']
        )
    control = copy.deepcopy(config)
    stop = control['params']['stop']
    stop['iters']['enabled'] = False
    if case in (10, 11):
        stop['time']['maximum'] = 1.1e10 if case == 10 else 1.2e9
        config['params']['stop']['time']['maximum'] = stop['time']['maximum']
    if case == 21:
        control['accretion']['module'] = 'none'
        stop['solid'].update(enabled=True, phi_crit=0.4)
    track, code = leg(control, 'control')
    if code not in (10, 13, 15):
        raise ValueError(f'control failed: {code}')
    index = event_index(case, track)
    if case == 21:
        timeline = pd.read_csv('impact.csv', dtype={'time': float})
        timeline.loc[0, 'time'] = float(track.Time[index])
        timeline.to_csv('scheduled.csv', index=False)
        config['accretion']['timeline']['timeline_path'] = str(Path('scheduled.csv').resolve())
    return index - 4


def execute():
    """Run on a compute node in a fresh directory, without modifying its installation."""
    for key in THREADS:
        os.environ[key] = '1'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    job = json.loads(Path('job.json').read_text())
    if job['data']:
        os.environ['FWL_DATA'] = job['data']
    for key in ('RAD_DIR', 'FWL_DATA'):
        if not any(Path(os.environ[key]).iterdir()):
            raise ValueError(f'empty {key}')
    from proteus.config import read_config_object

    case, seed = job['case'], job['seed']
    path = Path('case.toml')
    if digest(path) != job['config']:
        raise ValueError('case file changed')
    cfg = read_config_object(path)
    machine = provenance(job, cfg)
    config = tomllib.loads(path.read_text())
    if case == 0:
        options = Path(os.environ['PROTEUS_DIR']) / 'input/all_options.toml'
        cfg = read_config_object(options)
        config = tomllib.loads(options.read_text())
        config['atmos_clim'].update(spectral_group='Proudspire', spectral_bands='64')
        config['params']['stop'] = tomllib.loads(path.read_text())['params']['stop']
    if job['method']:
        config['params']['dt'].update(method=job['method'], hysteresis_iters=job['hysteresis'])
    start = time.monotonic()
    offset = job['restart']
    if case == 6:
        if seed:
            kick(seed)
        control, _ = leg(config, 'control', offset + 12)
    if case in EVENTS:
        offset = prepare(config, case)
    if seed:
        kick(seed)
    cooling = case in COOLING_CASES and not job.get('short', False)
    if offset:
        prefix, prefix_code = leg(config, 'planet', offset, prefix=True)
        if prefix is None:
            return prefix_code
        if prefix_code == 11 and not cooling:
            raise TimeoutError('clock limit')
        prefix.to_csv('prefix.csv.gz', index=False)
        if cooling:
            elapsed = float(prefix.runtime.iloc[-1])
            if prefix_code == 11 or elapsed >= LIMIT:
                check_cooling_end(prefix, 11, cfg.params.stop.solid.phi_crit)
                return RESTART_CLOCK_EXIT
            config['params']['stop']['clock']['maximum'] = LIMIT - elapsed
    prepared = time.monotonic()
    limit = None if case in END or case in COOLING_CASES else offset + 12
    frame, code = leg(config, 'planet', limit, resume=bool(offset))
    if offset:
        pd.testing.assert_frame_equal(prefix, frame.iloc[: offset + 1], check_exact=True)
    if seed and not Path('start.npz').exists():
        raise ValueError('solver did not receive kick')
    window = frame.iloc[offset:].reset_index(drop=True)
    if cooling and offset:
        window.loc[1:, 'runtime'] += elapsed
    if case == 21:
        impacts = np.flatnonzero(window.f_remelt > 0)
        if len(impacts) != 1 or not impacts[0]:
            raise ValueError('expected one impact in the restart window')
    elif case in EVENTS and not offset < event_index(case, frame) <= offset + 12:
        raise ValueError('event outside restart window')
    check_end(window, case, code, cfg.params.stop, job.get('short', False))
    run_steps = len(window) - 1
    profile = {} if cooling else None
    flags, diagnostics, failure = inspect_run(frame, cfg, Path('planet'), offset, profile)
    threshold = None
    if cooling:
        threshold = cfg.params.stop.solid.phi_crit
        if len(window) < 2 or len(solid_prefix(frame, threshold)) != len(frame):
            raise ValueError('restart at or after solidification')
        if not failure:
            window = window.assign(**{k: v[offset:] for k, v in profile.items()})
    cols = list(TRACK[:-1])
    if case == 6:
        # Compare the first resumed step too. A change of step size is visible in Time.
        control[cols].to_csv('control.csv.gz', index=False)
        for field in cols:
            delta = abs(frame[field] - control[field])
            diagnostics['restart_' + field] = delta.iloc[offset + 1 :].max()
        if (frame.Time.iloc[: offset + 1] != control.Time.iloc[: offset + 1]).any():
            raise ValueError('control and restart have different initial times')
    if threshold is not None:
        cols.append('runtime')
        cols.extend(k for k in window if k.startswith(('peak_', 'delta_')))
    window[cols].to_csv('rows.csv.gz', index=False)
    wall_s = time.monotonic() - prepared
    manifest = Path('manifest.json')
    # AGNI activates its Julia project during the run.
    write(
        manifest,
        json.loads(manifest.read_text()) | dict(julia_manifest_sha256=julia_manifest_digest()),
    )
    write(
        Path('result.json'),
        dict(
            machine=machine,
            code=code,
            phi_crit=threshold,
            run_steps=run_steps,
            offset=offset,
            prepare_s=prepared - start,
            wall_s=wall_s,
            diagnostics={key: float(value) for key, value in diagnostics.items()},
            flags=flags,
            failure=failure,
            rows=digest(Path('rows.csv.gz')),
            manifest=digest(manifest),
        ),
    )


def submission_plan(args):
    """Check every case and destination before the first scheduler call."""
    if len(set(args.case)) != len(args.case):
        raise ValueError('duplicate case in submission')
    plan = []
    for case in args.case:
        (path,) = INPUT.glob(f'{case:02}_*.toml')
        if (case in EVENTS) != args.prepare:
            raise ValueError('submit late cases separately with --prepare')
        if args.restart and (case not in (1, 4, 9, 17) or args.restart < 1):
            raise ValueError('restart variants require a positive step in 1, 4, 9 or 17')
        key = case_key(args, case)
        name = f'{args.ledger.name}-{key}-s{args.seed}'
        if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', name):
            raise ValueError('choose a simple ledger name')
        folder = args.ledger / f'{key}-s{args.seed}'
        if folder.exists():
            raise FileExistsError(folder)
        plan.append((case, key, name, folder, path))
    return plan


def submit(args):
    """Reserve each job on disk before asking Norma or Slurm for one CPU."""
    sha = run('git', 'rev-parse', '--verify', '--end-of-options', args.ref + '^{commit}')
    if args.host != 'habrok' and not args.install:
        raise ValueError('Norma requires --install')
    if args.data and not Path(args.data).is_absolute():
        raise ValueError('--data must be an absolute path')
    for case, key, name, folder, path in submission_plan(args):
        folder.mkdir(parents=True)
        config = tomllib.loads(path.read_text())
        stop = config['params']['stop']
        cooling = case in COOLING_CASES and not args.short
        if cooling:
            stop['clock'] = dict(enabled=True, maximum=LIMIT)
        if args.short:
            stop['strict'] = False
            stop['solid']['enabled'] = False
            stop['time'].update(enabled=True, maximum=1e6)
            stop['radeqm']['enabled'] = False
            stop['escape']['enabled'] = False
        if args.positive:
            config['outgas']['fO2_shift_IW'] = 6.0
        (folder / 'case.toml').write_text(toml.dumps(config))
        for src in (Path(__file__), INPUT / 'impact.csv'):
            shutil.copyfile(src, folder / src.name)
        job = dict(
            case=case,
            key=key,
            short=args.short,
            sha=sha,
            host=args.host,
            install=args.install,
            seed=args.seed,
            restart=8 if case == 6 else args.restart,
            data=args.data,
            method=args.method,
            hysteresis=args.hysteresis,
            name=name,
            config=digest(folder / 'case.toml'),
            tool=digest(Path(__file__)),
        )
        write(folder / 'job.json', job)
        command = [
            'timeout',
            '--kill-after=60',
            str(LIMIT + 3600 if cooling else LIMIT),
            'python',
            '-u',
            'regime_set.py',
            'execute',
        ]
        if args.host == 'habrok':
            cmd = [
                'sbatch',
                '--parsable',
                '--job-name',
                name,
                '--time=25:05:00' if cooling else '--time=24:05:00',
                '--cpus-per-task=1',
                '--wrap',
                ' '.join(command) + '; rc=$?; echo "$rc" > exit_code; exit "$rc"',
            ]
            pattern = r'^(\d+)'
        else:
            cmd = [
                'norma',
                'submit',
                '--install',
                args.install,
                '--name',
                name,
                '--host',
                args.host,
                '--cpus',
                '1',
                '--mem',
                '12',
            ]
            for file in sorted(folder.iterdir()):
                cmd.extend(['--input', file.name])
            cmd.extend(['--', *command])
            pattern = r'cluster (\d+)'
        output = run(*cmd, cwd=folder)
        (folder / 'submission.txt').write_text(output + '\n')
        match = re.search(pattern, output)
        if not match:
            raise ValueError(f'job id missing in {output}')
        write(folder / 'scheduler.json', dict(id=match[1], command=cmd))
        print(name, match[1], flush=True)


def collect_run(folder, fetch):
    """Read an identified scheduler result and reject incomplete or stale output."""
    job = json.loads((folder / 'job.json').read_text())
    scheduler = json.loads((folder / 'scheduler.json').read_text())
    if not scheduler['id']:
        raise ValueError('no scheduler id')
    if fetch and job['host'] != 'habrok':
        cmd = ['norma', 'fetch', job['name'], '--dest', folder]
        for file in (
            'result.json',
            'rows.csv.gz',
            'exit_code',
            'manifest.json',
            'status.txt',
            'start.npz',
            'control.csv.gz',
        ):
            cmd.extend(['--include', '/' + file])
        run(*cmd)
    rc = int((folder / 'exit_code').read_text())
    short = job.get('short', False)
    cooling = job['case'] in COOLING_CASES and not short
    if rc == RESTART_CLOCK_EXIT and cooling and job['restart']:
        raise TimeoutError('clock limit before restart')
    if job['restart'] or job['case'] in EVENTS:
        if rc == INVALID_RUNTIME_EXIT:
            raise ValueError('invalid run time before restart')
        if rc == INVALID_MELT_EXIT:
            raise ValueError('invalid melt fraction before restart')
    if rc == 124:
        raise TimeoutError('external time limit')
    if rc:
        raise ValueError(f'job exited with {rc}')
    result = json.loads((folder / 'result.json').read_text())
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (
        job != manifest['job']
        or result['machine'] != manifest['machine']
        or digest(folder / 'rows.csv.gz') != result['rows']
        or digest(folder / 'manifest.json') != result['manifest']
    ):
        raise ValueError('run identity or checksum mismatch')
    for field in INSTALLATION:
        if not manifest[field]:
            raise ValueError(f'empty installation record: {field}')
        result[field] = manifest[field]
    if cooling:
        path = folder / 'case.toml'
        if digest(path) != job['config']:
            raise ValueError('case file changed')
        stop = tomllib.loads(path.read_text())['params']['stop']
        if result.get('phi_crit') != stop['solid']['phi_crit']:
            raise ValueError('solidification threshold differs from input')
        if (
            not stop['solid']['enabled']
            or stop['time']['enabled']
            or stop.get('strict', False)
            or stop.get('clock') != dict(enabled=True, maximum=LIMIT)
        ):
            raise ValueError('wrong clock limit or solidification settings')
    elif result['code'] != (13 if short else END.get(job['case'], 12)):
        raise ValueError('wrong termination code')
    frame = pd.read_csv(folder / 'rows.csv.gz', dtype=str).astype(float)
    if (
        len(frame) < 2
        or not (np.diff(frame.Time) > 0).all()
        or not np.isfinite(frame.to_numpy()).all()
    ):
        raise ValueError('invalid rows')
    if cooling:
        check_cooling_end(frame, result['code'], result['phi_crit'])
    return job, result, frame


def solid_prefix(frame, threshold):
    """Keep accepted rows through the first solid mantle, even if it later remelts."""
    if isinstance(threshold, bool) or not 0 < threshold < 1:
        raise ValueError('invalid solidification threshold')
    solid = np.flatnonzero(frame.Phi_global <= threshold)
    prefix = frame.iloc[: solid[0] + 1] if len(solid) else frame
    if not prefix.Phi_global.between(0, 1).all():
        raise ValueError('invalid melt fraction')
    if len(prefix) < 2:
        raise ValueError('no advance before solidification')
    return prefix


def interval(frame, start, end):
    """Interpolate boundary rows in years without extrapolation or impact jumps."""
    t = frame.Time.to_numpy()
    if not t[0] <= start < end <= t[-1]:
        raise ValueError('no common model time overlap')
    lo, hi = np.searchsorted(t, [start, end])
    first = lo if t[lo] == start else lo - 1
    part = frame.iloc[first : hi + 1].copy()
    for age, i, pos in ((start, lo, 0), (end, hi, -1)):
        if t[i] == age:
            continue
        left, right = frame.iloc[i - 1], frame.iloc[i]
        if left.n_impacts_applied != right.n_impacts_applied:
            raise ValueError(f'no continuous bracket for {age} yr')
        part.iloc[pos] = left + (right - left) * ((age - t[i - 1]) / (t[i] - t[i - 1]))
        part.iloc[pos, 0] = age
    return part


def aligned(*samples):
    """Recompute all landmarks and scatter over the intersection of the stored tracks."""
    tracks = []
    for sample in samples:
        if len(sample['tracks']) != sample['starts']:
            raise ValueError('missing trajectory')
        columns = sample.get('columns', [])
        if tuple(columns[: len(TRACK)]) != TRACK or len(set(columns)) != len(columns):
            raise ValueError('invalid trajectory columns')
        group = []
        for data in sample['tracks']:
            frame = pd.DataFrame(data, columns=columns, dtype=float)
            if (
                not np.isfinite(frame.to_numpy()).all()
                or not (np.diff(frame.Time) > 0).all()
                or (frame.runtime < 0).any()
                or (np.diff(frame.runtime) < 0).any()
                or (frame.runtime.iloc[:-1] >= LIMIT).any()
                or len(solid_prefix(frame, sample['phi_crit'])) != len(frame)
            ):
                raise ValueError('invalid trajectory')
            group.append(frame)
        tracks.append(group)
    start = max(f.Time.iloc[0] for group in tracks for f in group)
    end = min(f.Time.iloc[-1] for group in tracks for f in group)
    ages = np.linspace(start, end, 5)[1:-1].tolist()
    results = []
    for sample, group in zip(samples, tracks, strict=True):
        metrics_by_seed = []
        states = []
        for frame in group:
            peaks = [k for k in frame if k.startswith('peak_')]
            part = interval(frame.drop(columns=peaks), start, end)
            elapsed = part.runtime.iloc[-1] - part.runtime.iloc[0]
            if elapsed <= 0:
                raise ValueError('invalid elapsed time')
            metrics = landmarks(part, ages) | {'wall_s': elapsed}
            threshold = sample['phi_crit']
            for key in (f'count_{threshold}', f'first_{threshold}_yr', f'last_{threshold}_yr'):
                metrics.pop(key, None)
            solid = frame.Phi_global.iloc[-1] <= threshold
            if solid:
                metrics['solid_yr'] = frame.Time.iloc[-1]
            accepted = frame.loc[frame.Time.between(start, end)]
            for col in peaks:
                name = col.removeprefix('peak_')
                series = accepted[col]
                if name == 'E_residual_cons_frac':
                    series = series[accepted.Time > 0]
                if series.empty:
                    raise ValueError(f'no accepted row for {name} in the common interval')
                metrics[name] = series.max()
            for col in part.columns[len(TRACK) :]:
                if not col.startswith('delta_'):
                    raise ValueError('unknown diagnostic in trajectory')
                metrics[col.removeprefix('delta_')] = part[col].iloc[-1] - part[col].iloc[0]
            metrics_by_seed.append(metrics)
            state = '24 h' if frame.runtime.iloc[-1] >= LIMIT else 'molten'
            states.append('solid' if solid else state)
        values = metrics_by_seed[0]
        common = set.intersection(*(set(row) for row in metrics_by_seed))
        spread = {
            k: max(abs(row[k] - v) for row in metrics_by_seed)
            for k, v in values.items()
            if k in common
        }
        results.append(
            sample
            | dict(
                endpoints_yr=[f.Time.iloc[-1] for f in group],
                mixed_crossings=any(
                    row.keys() - common - {'solid_yr'} for row in metrics_by_seed
                ),
                ages=ages,
                states=states,
                values={k: values[k] for k in spread},
                spread=spread,
            )
        )
    return results


def metrics(record, ages):
    """Combine physical landmarks, residuals and cost."""
    _, result, frame = record
    values = landmarks(frame, ages) | result['diagnostics'] | {'wall_s': result['wall_s']}
    if not np.isfinite(list(values.values())).all() or result['wall_s'] <= 0:
        raise ValueError('invalid measurement')
    return values


def snapshot(records, ages, scatter):
    """Measure worst absolute deviations from the unperturbed result."""
    job, result, _ = records[0]
    starts = len(records) if scatter else 1
    if scatter and starts not in (2, 4):
        raise ValueError('scatter requires two or four starts')
    for seed in range(1, starts):
        other, meta, _ = records[seed]
        if result['flags']['aragog_version'] != meta['flags']['aragog_version']:
            raise ValueError('mixed Aragog versions')
        if any(result[k] != meta[k] for k in (*INSTALLATION, 'machine')) or any(
            job[k] != other[k] for k in ('sha', 'key', 'config', 'tool', 'install', 'data')
        ):
            raise ValueError('mixed scatter runs')
    meta = dict(
        sha=job['sha'],
        aragog_version=result['flags']['aragog_version'],
        starts=starts,
        machine=result['machine'],
        ages=ages,
        code=result['code'],
        config=job['config'],
    )
    if job.get('case') in COOLING_CASES and not job.get('short', False):
        threshold = result['phi_crit']
        diagnostics = sorted(k for k in records[0][2] if k.startswith(('peak_', 'delta_')))
        names = {k.split('_', 1)[1] for k in diagnostics}
        if len(names) != len(diagnostics):
            raise ValueError('ambiguous trajectory diagnostics')
        columns = list(TRACK) + diagnostics
        meta['columns'] = columns
        tracks = []
        for seed in range(meta['starts']):
            _, sample, frame = records[seed]
            if sample['phi_crit'] != threshold:
                raise ValueError('mixed solidification thresholds')
            measured = [sample['wall_s'], *sample['diagnostics'].values()]
            if not np.isfinite(measured).all() or sample['wall_s'] <= 0:
                raise ValueError('invalid measurement')
            prefix = solid_prefix(frame, threshold)
            fields = sorted(k for k in frame if k.startswith(('peak_', 'delta_')))
            if fields != diagnostics or names != sample['diagnostics'].keys():
                raise ValueError('missing or inconsistent trajectory diagnostics')
            tracks.append(prefix[columns].to_numpy(dtype=float).tolist())
        return aligned(meta | dict(tracks=tracks, phi_crit=threshold, key=job['key']))[0]
    values = metrics(records[0], ages)
    spread = dict.fromkeys(values, 0.0)
    for seed in range(1, meta['starts']):
        trial = metrics(records[seed], ages)
        if trial.keys() != values.keys():
            raise ValueError('crossing changed across starts')
        for k in spread:
            spread[k] = max(spread[k], abs(trial[k] - values[k]))
    return meta | dict(values=values, spread=spread)


def save_csv(path, snap):
    """Write compact landmarks and checksum the compressed trajectory of each start."""
    meta = {k: v for k, v in snap.items() if k not in ('values', 'spread', 'tracks')}
    if path.exists():
        raise FileExistsError(path)
    meta['metric_count'] = len(snap['values'])
    with ExitStack() as cleanup:
        if 'tracks' in snap:
            sidecar = path.with_suffix('.npz')
            with sidecar.open('xb') as data:
                cleanup.callback(sidecar.unlink, missing_ok=True)
                np.savez_compressed(data, *snap['tracks'])
            meta['trajectory_sha256'] = digest(sidecar)
        with path.open('x', newline='') as stream:
            cleanup.callback(path.unlink, missing_ok=True)
            writer = csv.writer(stream)
            writer.writerow(['meta', json.dumps(meta, separators=(',', ':'))])
            for k, v in snap['values'].items():
                writer.writerow([k, v, snap['spread'][k]])
        # Release the rollback callbacks only after both files close.
        cleanup.pop_all()


def complete_lines(stream):
    """Reject a cut inside the last number even when the remaining digits parse."""
    for line in stream:
        if not line.endswith('\n'):
            raise ValueError('incomplete CSV row')
        yield line


def load_csv(path):
    """Read a reference and reject truncated or duplicate metric records."""
    with path.open(newline='') as stream:
        reader = csv.reader(complete_lines(stream), strict=True)
        label, meta = next(reader, (None, None))
        if label != 'meta':
            raise ValueError('missing metadata')
        values, spread = {}, {}
        for key, v, s in reader:
            if key in values:
                raise ValueError(f'duplicate metric {key}')
            values[key], spread[key] = float(v), float(s)
    sample = json.loads(meta) | dict(values=values, spread=spread)
    expected = sample.pop('metric_count', None)
    if not values or len(values) != expected:
        raise ValueError('incomplete measurements')
    if type(sample['starts']) is not int or sample['starts'] not in (1, 2, 4):
        raise ValueError('invalid number of starts')
    if not np.isfinite([*values.values(), *spread.values()]).all() or min(spread.values()) < 0:
        raise ValueError('invalid measurement or spread')
    if 'trajectory_sha256' in sample:
        sidecar = path.with_suffix('.npz')
        if digest(sidecar) != sample.pop('trajectory_sha256'):
            raise ValueError('trajectory checksum mismatch')
        with np.load(sidecar, allow_pickle=False) as data:
            names = [f'arr_{i}' for i in range(sample['starts'])]
            if data.files != names:
                raise ValueError('missing or duplicate trajectory')
            sample['tracks'] = [data[name].tolist() for name in names]
    return sample


def evaluate(records, baseline, previous=None):
    """Compare the supplied batches at common ages against the reference scatter."""
    if baseline['starts'] not in (2, 4):
        raise ValueError('reference requires one or three perturbed starts')
    current = snapshot(records, baseline['ages'], False)
    batches = {'reference': baseline}
    if previous is not None:
        batches['previous'] = previous
    if 'tracks' in current:
        for other in batches.values():
            if 'tracks' not in other or any(
                other.get(k) != current[k] for k in ('key', 'phi_crit', 'columns')
            ):
                raise ValueError('missing or incompatible trajectory')
        current, *samples = aligned(current, *batches.values())
        batches = dict(zip(batches, samples, strict=True))
        baseline = batches['reference']
    changes = {}
    for label, other in batches.items():
        same_stop = current['code'] == other['code']
        if 'tracks' in current:
            same_stop = all(
                sample['code'] == (10 if sample['states'][0] == 'solid' else 11)
                and 'molten' not in sample['states']
                for sample in (current, other)
            )
        if not same_stop or any(other[k] != current[k] for k in ('machine', 'ages', 'config')):
            raise ValueError(f'incompatible {label} machine, samples, stop or inputs')
        if 'tracks' not in current:
            changes[label] = compare(current['values'], other['values'], baseline['spread'])
            continue
        metrics = (current['values'], other['values'], baseline['spread'])
        keys = sorted(set(metrics[0]).intersection(*metrics[1:]))
        changes[label] = compare(*({k: d[k] for k in keys} for d in metrics))
        if set(current['states']) != set(other['states']):
            changes[label]['end_state'] = dict(current=current['states'], other=other['states'])
        mixed = baseline['mixed_crossings'] or other['mixed_crossings']
        if mixed or (metrics[0].keys() ^ metrics[1].keys()) - {'solid_yr'}:
            changes[label]['crossings'] = 'different melt crossings'
    return current, changes


def reference_path(folder, key):
    """Prefer the complete reference when the ledger also holds the initial pair."""
    full = folder / f'{key}.csv'
    pair = folder / f'{key}-pair.csv'
    for path in (full, pair):
        if path.exists():
            return path
    raise FileNotFoundError(f'missing {full} and {pair}')


def above_half_percent(snap):
    """List sampled fields whose absolute spread exceeds 0.5% of the plain value."""
    return [
        key
        for key, value in snap['values'].items()
        if '@' in key and snap['spread'][key] > 0.005 * abs(value)
    ]


RECORD_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    StopIteration,
    OverflowError,
    EOFError,
    RecursionError,
    csv.Error,
    BadZipFile,
)


def read_batch(folder, key):
    """Name the source of a missing or malformed comparison batch."""
    path = reference_path(folder.resolve(), key)
    try:
        return path, load_csv(path)
    except RECORD_ERRORS as exc:
        raise ValueError(f'{path}: {str(exc) or type(exc).__name__}') from exc


def compare_previous(folder, key, records, baseline, result):
    """Add the previous comparison in place and flag an unusable batch for review."""
    path = None
    try:
        path, previous = read_batch(folder, key)
        snap, changes = evaluate(records, baseline, previous)
    except RECORD_ERRORS as exc:
        reason = str(exc) or type(exc).__name__
        result.update(state='REVIEW', reason=f'{path}: {reason}' if path else reason)
        return
    result.update(previous_file=str(path), previous_starts=previous['starts'])
    if 'tracks' in snap:
        result.update(
            previous_end_yr=snap['values']['end_yr'], previous_wall_s=snap['values']['wall_s']
        )
    result['changes']['previous'] = changes['previous']
    if changes['previous']:
        result['state'] = 'REVIEW'


def publish(path, entry, result):
    """Merge a case into the latest report under a lock shared by collectors."""
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = json.loads(path.read_text()) if path.exists() else {}
        write(path, report | {entry: result})


def collect(args):
    """Report each requested case, including absent jobs, without submitting work."""
    failures = 0
    report_path = args.ledger / 'report.json'
    for case in args.case:
        key = case_key(args, case)
        entry = f'{key}-pair' if args.scatter == 2 else key
        details = {}
        try:
            pair = args.ledger / f'{key}-pair.csv'
            if args.reference and pair.exists():
                raise ValueError('found a reference pair in the weekly ledger')
            records = {
                s: collect_run(args.ledger / f'{key}-s{s}', not args.local)
                for s in range(args.scatter or 1)
            }
            job, result, frame = records[0]
            if any(
                j['key'] != key or j['case'] != case or j['seed'] != s
                for s, (j, _, _) in records.items()
            ):
                raise ValueError('case identity mismatch')
            details['flags'] = result['flags']
            if args.scatter:
                details['seed_flags'] = {s: r['flags'] for s, (_, r, _) in records.items() if s}
            for seed, (_, sample, _) in records.items():
                check_sample(sample, seed)
            changes = {}
            if args.reference:
                path, baseline = read_batch(args.reference, key)
                details.update(reference_file=str(path), reference_starts=baseline['starts'])
                snap, changes = evaluate(records, baseline)
            else:
                ages = frame.Time.iloc[[len(frame) * i // 4 for i in (1, 2, 3)]].tolist()
                if args.scatter == 4 and pair.exists():
                    initial = snapshot({i: records[i] for i in (0, 1)}, ages, True)
                    if initial != load_csv(pair):
                        raise ValueError('ledger already holds a different pair')
                snap = snapshot(records, ages, bool(args.scatter))
            if 'tracks' in snap:
                details.update(
                    diagnostics=result['diagnostics'],
                    endpoints_yr=snap['endpoints_yr'],
                    comparison_wall_s=snap['values']['wall_s'],
                    end_states=snap['states'],
                    comparison_end_yr=snap['values']['end_yr'],
                )
                if len(set(snap['states'])) > 1:
                    changes['starts'] = {'end_state': snap['states']}
                if snap['mixed_crossings']:
                    changes.setdefault('starts', {})['crossings'] = 'different melt crossings'
            state = 'REVIEW' if any(changes.values()) else 'PASS' if changes else 'MEASURED'
            dest = args.ledger / (
                f'{key}-plain.csv' if args.measure and not args.scatter else f'{entry}.csv'
            )
            if args.reference and 'tracks' in snap:
                snap = snapshot(records, [], False)
            if not dest.exists():
                save_csv(dest, snap)
            elif load_csv(dest) != snap:
                raise ValueError('ledger already holds different measurements')
            if args.scatter == 2:
                details['above_half_percent'] = above_half_percent(snap)
            row = dict(
                state=state,
                starts=snap['starts'],
                changes=changes,
                sha=job['sha'],
                code=result['code'],
                wall_s=result['wall_s'],
                prepare_s=result['prepare_s'],
                steps=result.get('run_steps', len(frame) - 1),
            )
        except TimeoutError as exc:
            row = dict(state='TIMEOUT', reason=str(exc))
        except (*RECORD_ERRORS, subprocess.CalledProcessError) as exc:
            row = dict(state='FAIL', reason=str(exc) or type(exc).__name__)
        if case in COOLING_CASES and not args.short and row['state'] in ('FAIL', 'TIMEOUT'):
            details.setdefault('end_states', ['failure'])
        row.update(details)
        if args.reference and row['state'] in ('PASS', 'REVIEW'):
            pending = row | dict(state='REVIEW', reason='previous comparison pending')
            publish(report_path, entry, pending)
            compare_previous(args.previous, key, records, baseline, row)
        publish(report_path, entry, row)
        print(entry, json.dumps(row))
        failures += row['state'] not in ('PASS', 'MEASURED')
    return bool(failures)


def case_key(args, case):
    """Keep control and restart variants in separate job and reference files."""
    if args.short:
        if case not in (3, 9, 13) or args.restart or args.positive or args.method:
            raise ValueError('--short requires an unmodified case 3, 9 or 13')
        return f'{case:02}-short'
    variant = f'-{args.method}{args.hysteresis}' if args.method else ''
    if args.restart:
        variant += f'-r{args.restart}'
    if args.positive:
        if case != 22:
            raise ValueError('--positive requires case 22')
        variant += '-plus'
    return f'{case:02}{variant}'


def main(argv=None):
    """Parse a single submission, calculation or collection request."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('execute', help='compute node only')
    send = commands.add_parser('submit')
    get = commands.add_parser('collect')
    for cmd in (send, get):
        cmd.add_argument('--ledger', type=Path, required=True)
        cmd.add_argument('--case', nargs='+', type=int, choices=range(27), required=True)
        cmd.add_argument('--restart', type=int, default=0)
        cmd.add_argument('--method', choices=('adaptive', 'maximum'))
        cmd.add_argument('--hysteresis', choices=(0, 3), type=int, default=0)
        cmd.add_argument('--short', action='store_true', help='stop 3, 9 or 13 at 1 Myr')
        cmd.add_argument('--positive', action='store_true', help='use IW+6 for 22')
    send.add_argument('--ref', required=True)
    send.add_argument('--install')
    send.add_argument(
        '--host', choices=('norma1', 'norma2', 'norma3', 'norma4', 'habrok'), required=True
    )
    send.add_argument('--data', help='absolute path to the data on the compute node')
    send.add_argument('--prepare', action='store_true')
    send.add_argument('--seed', type=int, choices=range(4), default=0)
    get.add_argument('--local', action='store_true', help='read already fetched outputs')
    get.add_argument(
        '--scatter',
        type=int,
        nargs='?',
        const=4,
        choices=(2, 4),
        help='measure seeds 0 and 1 (2), or all four seeds (default with --scatter)',
    )
    get.add_argument('--reference', type=Path)
    get.add_argument('--previous', type=Path)
    get.add_argument(
        '--measure', action='store_true', help='measure only, without a pass verdict'
    )
    args = parser.parse_args(argv)
    if args.action == 'execute':
        return execute()
    if args.short:
        for case in args.case:
            case_key(args, case)
    if args.hysteresis and not args.method:
        parser.error('specify --method for hysteresis')
    if args.action == 'submit':
        return submit(args)
    if not args.ledger.is_dir():
        parser.error('missing ledger')
    if args.measure:
        if args.reference or args.previous:
            parser.error('use either measurement or comparison')
    elif args.scatter or not (args.reference and args.previous):
        parser.error(
            'comparison requires --reference and --previous, scatter requires --measure'
        )
    elif args.ledger.resolve() in (args.reference.resolve(), args.previous.resolve()):
        parser.error('use a separate ledger for the weekly comparison')
    return collect(args)


if __name__ == '__main__':
    sys.exit(main())
