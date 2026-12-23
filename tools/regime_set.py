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
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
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
# End of the control run in years, shortly after the event of the case.
CONTROL_END = {10: 2.1e6, 11: 2.1e6, 18: 1.5e4}
FIELDS = ('T_magma', 'Phi_global', 'R_int', 'P_surf', 'F_atm')
COOLING_CASES = {3, 4, 12, 17}
# Complete answers, with exit code 1, after which the scheduler holds no job {name}.
REFUSED = {
    'norma': (
        r'norma: limit: \S+ holds \d+ CPUs; \d+ more passes the bot limit of \d+',
        r'norma: limit: the fleet holds \d+ CPUs; \d+ more passes the fleet limit of \d+',
        r'norma: limit: the bots without a set share \d+ CPUs and hold \d+; '
        r'(\d+ more go to earlier jobs in the line; )?\d+ more is too much'
        r'(\nnorma: position \d+ in the line( after [^;\n]+)?; repeat this command every '
        r'\d+ minutes, \d+ minutes without a request end the place)?',
        r'norma: limit: \d+ CPUs would stay free for other groups; '
        r'a set leaves at least \d+\. Submit later or use Habrok',
        r'norma: install \S+ of \S+ is not ready \(\S+ missing\)',
        r'norma: install \S+ of \S+ has a queued build; wait until it ends',
        r'norma: (remote command failed \(exit \d+\)|no connection to \S+'
        r'|condor_submit gave no cluster id): (?s:.*); no job of {name} is queued\. '
        r'Retry with --force \(the folder \S+ can exist already\)',
    ),
    'sbatch': (
        r'(sbatch: error: \w+\n)?sbatch: error: Batch job submission failed: '
        r'Job violates accounting/QOS policy '
        r"\(job submit limit, user's size and/or time limits\)",
    ),
}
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
TOTALS = tuple(e + '_kg_total' for e in 'HCNSO')
TRACK = ('Time', 'M_planet', 'n_impacts_applied', *FIELDS, *TOTALS, 'runtime')
MELT = (0.95, 0.4, 0.05, 0.01)
STEP = ('F_int', 'F_cmb', 'Q_radio', 'Q_tidal', 'impact')
OPTIONS = 'input/all_options.toml'
CPU_INFO = Path('/proc/cpuinfo')
LIMIT = 86400  # elapsed time in s
RESTART_CLOCK_EXIT = 76
ENERGY_LIMIT = 0.01
COSTS = ('steps', 'wall_s', 'steps_per_yr', 'wall_s_per_yr')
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


def check_delivery(frame, cfg):
    """Check the single dry impact against the input masses in kg."""
    from proteus.accretion.common import read_timeline

    if cfg.accretion.impactor_volatiles != 'dry' or cfg.accretion.atmloss_module is not None:
        raise ValueError('expected a dry impact without stripping')
    (event,) = read_timeline(cfg.accretion.timeline.timeline_path)
    indices = np.flatnonzero(np.diff(frame.n_impacts_applied))
    if len(indices) != 1:
        raise ValueError('expected one impact')
    i = indices[0]
    before, after = frame.iloc[i], frame.iloc[i + 1]
    expected = event.mass_delta
    if not np.isclose(expected, event.M_impactor, rtol=1e-12) or not np.allclose(
        frame.M_accreted_rock, frame.n_impacts_applied * expected, rtol=1e-12, atol=0
    ):
        raise ValueError('wrong impact rock mass')
    seconds = after.esc_step_kg / after.esc_rate_total if after.esc_rate_total else 0
    deleted = 0.0
    for key in TOTALS:
        column = key[0] + '_kg_floor_deleted'
        debit = after[column] - before[column]
        deleted += debit
        actual = after[key] + after['esc_rate_' + key[0]] * seconds + debit
        if not np.isclose(actual, before[key], rtol=1e-12, atol=0):
            raise ValueError(f'wrong impact delivery for {key}')
    gain = after.M_planet - before.M_planet + after.esc_step_kg + deleted
    # The structure solver controls the whole mass on each side of the impact.
    margin = cfg.interior_struct.zalmoxis.newton_tol * (before.M_planet + after.M_planet)
    if abs(gain - expected) > margin:
        raise ValueError('wrong planet mass after impact')


def energy_fraction(frame):
    """Return the magnitude of the cumulative residual per joule of heat, with a 1 J floor."""
    return frame.E_residual_cons_J.abs() / frame.E_state_heat_cons_J.abs().clip(lower=1.0)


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
    if cfg.accretion.module == 'timeline':
        check_delivery(frame, cfg)
    elif counts[-1]:
        raise ValueError('unexpected impact')
    out.update(escape_budget(frame, elements, profile))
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
        residual = energy_fraction(frame) if key == 'E_residual_cons_frac' else frame[key].abs()
        out[key] = (residual.iloc[1:] if key == 'E_residual_cons_frac' else residual).max()
        if profile is not None:
            profile['peak_' + key] = residual.to_numpy()
    return out


def aragog_version(folder):
    """Read the version reported by the running solver."""
    version = None
    for path in sorted(folder.glob('proteus_[0-9]*.log')):
        with path.open(errors='replace') as stream:
            for line in stream:
                if 'Interior module' in line and 'aragog version ' in line:
                    version = line.split('aragog version ', 1)[1].strip()
    return version


def run_flags(frame, folder, offset=0):
    """Measure residuals and costs over all advances, including the restart prefix."""
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('non-finite helpfile')
    rows = frame.iloc[1:]
    residual = energy_fraction(rows)
    excess = rows.Time[residual > ENERGY_LIMIT]
    elapsed = np.diff(frame.runtime)
    if offset and offset < len(elapsed):
        # The resumed process measures wall time from its own start.
        elapsed[offset] = frame.runtime.iloc[offset + 1]
    if (elapsed < 0).any():
        raise ValueError('decreasing runtime within a leg')
    negative = rows.atm_converged.to_numpy() < 0
    marks = []
    if (rows.E_core_residual_frac.abs() > ENERGY_LIMIT).any():
        marks.append('core_residual')
    solver = rows.solver_residual_J.abs() / rows.E_state_heat_cons_J.abs().clip(lower=1.0)
    if (solver > ENERGY_LIMIT).any():
        marks.append('solver_residual')
    if negative.any():
        marks.append('atm_unconverged')
    if (negative[:-1] & negative[1:]).any():
        marks.append('atm_repeated')
    if elapsed.max() > 300:
        marks.append('slow_row')
    return dict(
        max_abs_residual=float(residual.max()),
        first_excess_yr=float(excess.iloc[0]) if len(excess) else None,
        unconverged_rows=int(negative.sum()),
        aragog_version=aragog_version(folder),
        max_row_s=float(elapsed.max()),
        marks=marks,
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
    if sample.get('failure'):
        raise ValueError(f'seed {seed}: {sample["failure"]}')


def snap_age(t, age):
    """Use a stored age within one floating-point step of the requested age in yr."""
    index = np.searchsorted(t, age)
    if index < len(t) and t[index] <= np.nextafter(age, np.inf):
        return t[index]
    if index and t[index - 1] >= np.nextafter(age, -np.inf):
        return t[index - 1]
    return age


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
        'M_planet_initial': frame.M_planet.iloc[0],
        **{key: frame[key].iloc[-1] for key in ('M_planet', *TOTALS)},
        'steps': len(t) - 1,
        'remelts': int(((phi[:-1] <= 0.4) & (phi[1:] > 0.4)).sum()),
    }
    for key in FIELDS:
        y = frame[key].to_numpy()
        out.update({key: y[-1], key + '_min': min(y), key + '_max': max(y)})
        for age in ages:
            sample = snap_age(t, age)
            i = np.searchsorted(t, sample)
            if i == len(t) or sample < t[0] or (sample != t[i] and jumps[i - 1]):
                raise ValueError(f'no continuous bracket for {age} yr')
            out[f'{key}@{age}'] = np.interp(sample, t, y)
    for f in MELT:
        indices = np.flatnonzero((phi[:-1] > f) & (phi[1:] <= f) & ~jumps)
        out[f'count_{f}'] = len(indices)
        if len(indices):
            for label, i in [('first', indices[0]), ('last', indices[-1])]:
                out[f'{label}_{f}_yr'] = t[i] + (t[i + 1] - t[i]) * (phi[i] - f) / (
                    phi[i] - phi[i + 1]
                )
    return out


def checked_elsewhere(key):
    """Keep ledger errors in the report without imposing a second tolerance."""
    return (
        key.endswith('_kg_error')
        or key.startswith('restart_')
        or key in ('E_residual_cons_frac', 'solver_residual_J', 'E_core_residual_frac')
    )


def min_tolerance(key, value):
    """Return the minimum tolerance in the units of the metric."""
    if key.startswith('T_magma'):
        return 0.1
    if key.startswith('Phi_global'):
        return 1e-4
    if key.startswith('count_') or key == 'remelts':
        return 0
    return 1e-4 * abs(value)


def scatter_limit(key, value):
    """Use absolute melt fraction and relative deviations for other quantities."""
    return 0.005 if key.startswith('Phi_global') else 0.005 * abs(value)


def compare(values, reference, spread):
    """Return all shifts outside scatter and cost increases above a factor of 1.5."""
    if not values or values.keys() != reference.keys() or reference.keys() != spread.keys():
        raise ValueError('missing metric or changed crossings')
    changes = {}
    for key, base in reference.items():
        value, tolerance = values[key], spread[key]
        if not np.isfinite([value, base, tolerance]).all() or tolerance < 0:
            raise ValueError(f'invalid metric {key}')
        if checked_elsewhere(key):
            continue
        scale = reference['O_kg_total'] if key == 'O_change_kg' else base
        tolerance = max(tolerance, min_tolerance(key, scale))
        delta = value - base
        cost = key in COSTS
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
    if case == 10:
        mask = frame.age_star >= 1e10
    elif case == 11:
        mask = frame.star_spec_time.diff() > 0
        mask &= (frame.Phi_global > 0.01) & (frame.Phi_global < 0.99)
    elif case == 15:
        mask = frame.H2O_bar > frame.N2_bar
        mask &= ~mask.shift(fill_value=True)
    elif case == 18:
        # R_int changes only at structure updates, here at melt fractions of 1, 0.992 and 0.966.
        mask = (frame.R_int.diff() < 0) & (frame.Phi_global < 0.98)
    elif case == 20:
        mask = frame.evection_zone == 1
    else:
        mask = frame.Phi_global < 0.4
    indices = np.flatnonzero(mask)
    if not len(indices) or indices[0] <= 4:
        raise ValueError(f'no usable event for case {case}')
    return int(indices[0])


def kick(seed):
    """Perturb the first CVODE state that is integrated in time, and record this input.

    The calls of the initial loop cover zero years, and its next pass builds the entropy again.
    """
    from aragog.solver.entropy_solver import EntropySolver

    solve = EntropySolver._solve_cvode

    def first(self, start_time, end_time, y0, *args, **kwargs):
        """Pass the perturbed initial state to the original CVODE routine."""
        if end_time <= start_time:
            return solve(self, start_time, end_time, y0, *args, **kwargs)
        EntropySolver._solve_cvode = solve
        state = y0 * (1 + 1e-14 * np.random.default_rng(seed).standard_normal(y0.shape))
        if not np.isfinite(state).all() or np.array_equal(state, y0):
            raise ValueError('ineffective perturbation')
        np.savez_compressed('start.npz', plain=y0, perturbed=state)
        return solve(self, start_time, end_time, state, *args, **kwargs)

    EntropySolver._solve_cvode = first


def eos_tables(cfg):
    """Return the EOS tables that PROTEUS requires at the start of a run, and its complaints.

    The start check of PROTEUS selects the tables and tests each path with ``os.path.isfile``.
    """
    from unittest.mock import patch

    from proteus.interior_struct import zalmoxis

    tables, isfile = set(), os.path.isfile

    def record(path):
        """Note each path that the check asks for."""
        tables.add(Path(path))
        return isfile(path)

    if cfg.interior_struct.module == 'zalmoxis':
        with patch('os.path.isfile', record):
            try:
                zalmoxis.require_paleos_tables(cfg, '')
            except zalmoxis.ZalmoxisMissingEOSFilesError as exc:
                return tables, [str(exc)]
    return tables, []


def data_paths(cfg):
    """Map the spectral files and stellar tracks that a case reads to their folders."""
    from mors.data import baraffe_data_dir, spada_data_dir

    from proteus.data import dataset_dir, spectral_file_key

    atm, tracks = cfg.atmos_clim, cfg.star.mors.tracks
    key = spectral_file_key(atm.spectral_group, atm.spectral_bands)
    grid = spada_data_dir() if tracks == 'spada' else baraffe_data_dir()
    return {key: dataset_dir(key), f'star.tracks.{tracks}': grid}


def missing_data(cfg):
    """List what PROTEUS reads for a case but the data directory lacks, as paths or messages."""
    from proteus.data import (
        STELLAR_SPECTRA_MUSCLES,
        STELLAR_SPECTRA_PHOENIX,
        STELLAR_SPECTRA_SOLAR,
        dataset_dir,
        missing_files,
    )
    from proteus.utils.phoenix_helper import phoenix_param

    if not Path(os.environ['FWL_DATA']).is_dir():
        return [os.environ['FWL_DATA']]
    star = cfg.star.mors
    if star.spectrum_source == 'phoenix':
        feh = phoenix_param(star.phoenix_FeH, kind='FeH')
        alpha = phoenix_param(star.phoenix_alpha, kind='alpha')
        spectrum = dataset_dir(STELLAR_SPECTRA_PHOENIX) / f'FeH{feh}_alpha{alpha}'
    else:
        solar = star.spectrum_source == 'solar'
        folder = dataset_dir(STELLAR_SPECTRA_SOLAR if solar else STELLAR_SPECTRA_MUSCLES)
        spectrum = folder / f'{star.star_name}.txt'
    missing = set(eos_tables(cfg)[1])
    for key, path in (data_paths(cfg) | {'spectrum': spectrum}).items():
        if key.startswith('atmos_clim.'):
            missing |= {str(path / n) for n in missing_files(key)}
        else:
            files = [path] if path.suffix == '.txt' else path.rglob('[!.]*')
            if not any(f.is_file() for f in files):
                missing.add(str(path))
    return sorted(missing)


def effective_config(path, control):
    """Return the input of a case as a dictionary and as a checked configuration.

    The control, case 0, takes the options of the target checkout. Only its stops and its
    64-band Proudspire opacities come from the tool.
    """
    from proteus.config import read_config_object

    config = tomllib.loads(path.read_text())
    if control:
        stop = config['params']['stop']
        config = tomllib.loads((Path(os.environ['PROTEUS_DIR']) / OPTIONS).read_text())
        config['atmos_clim'].update(spectral_group='Proudspire', spectral_bands='64')
        config['params']['stop'] = stop
    with TemporaryDirectory() as tmp:
        copy_path = Path(tmp) / path.name
        copy_path.write_text(toml.dumps(config))
        return config, read_config_object(copy_path)


def check():
    """Print the missing data of each case file in the working directory as JSON."""
    report = {}
    for path in sorted(Path.cwd().glob('*.toml')):
        _, cfg = effective_config(path, path.stem.startswith('00'))
        report[path.stem] = missing_data(cfg)
    print(json.dumps(report))


def provenance(job, cfg):
    """Check the target checkout and record the software and input data actually used."""
    from importlib.metadata import distributions, version

    from packaging.utils import canonicalize_name

    import proteus
    from proteus.utils.data import GetFWLData

    root = Path(os.environ['PROTEUS_DIR']).resolve()
    if not Path(proteus.__file__).resolve().is_relative_to(root / 'src'):
        raise ValueError(f'wrong PROTEUS import: {proteus.__file__}')
    paths = ('src', OPTIONS, 'input/tutorials/tutorial_earth_moon.json')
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
    if missing := missing_data(cfg):
        raise FileNotFoundError('\n'.join(['missing data:', *missing]))
    eos = sorted(eos_tables(cfg)[0])
    tables = {'interior.eos': {os.path.relpath(f, GetFWLData()): digest(f, 'md5') for f in eos}}
    for key, path in data_paths(cfg).items():
        tables[key] = {
            str(f.relative_to(path.parent)): digest(f, 'md5')
            for f in path.rglob('*')
            if f.is_file()
        }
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
    """Return accepted rows and status after checks on the restart prefix."""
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
            raise ValueError('invalid run time before restart')
        if not np.isfinite(raw.Phi_global).all():
            raise ValueError('invalid melt fraction before restart')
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
    if case in CONTROL_END:
        stop['time']['maximum'] = CONTROL_END[case]
    if case == 21:
        control['accretion'] = {'module': 'none'}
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


def scheduler_id(host):
    """Read the Slurm job number or HTCondor cluster number on the worker."""
    if host == 'habrok':
        job_id = os.environ.get('SLURM_JOB_ID', '')
        if not job_id.isdecimal():
            raise ValueError('missing scheduler id')
        return job_id
    ad = Path(os.environ['_CONDOR_JOB_AD']).read_text()
    match = re.search(r'(?im)^ClusterId[ \t]*=[ \t]*(\d+)\s*$', ad)
    if not match:
        raise ValueError('missing scheduler id')
    return match[1]


def execute():
    """Run on a compute node in a fresh directory, without modifying its installation."""
    for key in THREADS:
        os.environ[key] = '1'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    job = json.loads(Path('job.json').read_text())
    number = scheduler_id(job['host'])
    if job['data']:
        os.environ['FWL_DATA'] = job['data']
    for key in ('RAD_DIR', 'FWL_DATA'):
        if not any(Path(os.environ[key]).iterdir()):
            raise ValueError(f'empty {key}')
    case, seed = job['case'], job['seed']
    path = Path('case.toml')
    if digest(path) != job['config']:
        raise ValueError('case file changed')
    config, cfg = effective_config(path, case == 0)
    if case == 21:
        if digest(Path('impact.csv')) != job['impact']:
            raise ValueError('impact file changed')
        cfg.accretion.timeline.timeline_path = str(Path('impact.csv').resolve())
    machine = provenance(job, cfg)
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
    if offset:
        window.loc[1:, 'runtime'] += float(prefix.runtime.iloc[-1])
    if case == 21:
        impacts = np.flatnonzero(window.f_remelt > 0)
        if len(impacts) != 1 or not impacts[0]:
            raise ValueError('expected one impact in the restart window')
    elif case in EVENTS and not offset < event_index(case, frame) <= offset + 12:
        raise ValueError('event outside restart window')
    check_end(window, case, code, cfg.params.stop, job.get('short', False))
    run_steps = len(window) - 1
    profile = {} if cooling or code == 12 else None
    flags, diagnostics, failure = inspect_run(frame, cfg, Path('planet'), offset, profile)
    threshold = None
    if cooling:
        threshold = cfg.params.stop.solid.phi_crit
        if len(window) < 2 or len(solid_prefix(frame, threshold)) != len(frame):
            raise ValueError('restart at or after solidification')
    if profile is not None and not failure:
        window = window.assign(**{k: v[offset:] for k, v in profile.items()})
    cols = list(TRACK[:-1])
    if case == 6:
        # Compare the first resumed step too. A change of step size is visible in Time.
        for field in cols:
            plain = control[field].iloc[offset + 1 :]
            delta = abs(frame[field].iloc[offset + 1 :] - plain)
            diagnostics['restart_' + field] = delta.max()
            if (delta > scatter_limit(field, plain)).any():
                flags['marks'].append('restart_' + field)
        if (frame.Time.iloc[: offset + 1] != control.Time.iloc[: offset + 1]).any():
            raise ValueError('control and restart have different initial times')
    if profile is not None:
        cols.append('runtime')
        cols.extend(k for k in window if k.startswith(('peak_', 'delta_')))
    window[cols].to_csv('rows.csv.gz', index=False)
    wall_s = time.monotonic() - prepared
    write(
        Path('result.json'),
        dict(
            machine=machine,
            code=code,
            scheduler_id=number,
            phi_crit=threshold,
            spectrum=digest(Path('planet/data/-1.sflux'), 'md5'),
            run_steps=run_steps,
            offset=offset,
            prepare_s=prepared - start,
            wall_s=wall_s,
            diagnostics={key: float(value) for key, value in diagnostics.items()},
            flags=flags,
            failure=failure,
            rows=digest(Path('rows.csv.gz')),
            manifest=digest(Path('manifest.json')),
        ),
    )


def tool_commit():
    """Return the commit of this tool, with a suffix if its checkout has tracked edits."""
    describe = ('describe', '--always', '--abbrev=40', '--exclude=*', '--dirty=-modified')
    return run('git', '-C', INPUT.parents[1], *describe)


def is_cooling(args, case):
    """Report whether a case runs until its mantle is solid or the clock stops it."""
    return case in COOLING_CASES and not args.short


def case_text(args, case, path):
    """Return the input file of a case with the stops and variant of this submission."""
    config = tomllib.loads(path.read_text())
    stop = config['params']['stop']
    if is_cooling(args, case):
        stop['clock'] = dict(enabled=True, maximum=LIMIT)
    if args.short:
        stop['strict'] = False
        stop['solid']['enabled'] = False
        stop['time'].update(enabled=True, maximum=1e6)
        stop['radeqm']['enabled'] = False
        stop['escape']['enabled'] = False
    if args.positive:
        config['outgas']['fO2_shift_IW'] = 6.0
    return toml.dumps(config)


def submitted(folder, job):
    """Report whether a folder holds a queued job for the same request."""
    if not folder.exists():
        return False
    if (folder / 'scheduler.json').exists():
        old = json.loads((folder / 'job.json').read_text())
        if old == job | {k: old.get(k) for k in ('name', 'tool_commit')}:
            return True
    raise FileExistsError(folder)


def name_file(folder):
    """Return the file that keeps the name of a refused job, which owns its place in the line."""
    return folder.with_name(folder.name + '.name')


def submission_plan(args):
    """Check every case and folder, and return the cases that have no job yet."""
    sha = run('git', 'rev-parse', '--verify', '--end-of-options', args.ref + '^{commit}')
    if args.host != 'habrok' and not args.install:
        raise ValueError('Norma requires --install')
    if args.data and not Path(args.data).is_absolute():
        raise ValueError('--data must be an absolute path')
    if len(set(args.case)) != len(args.case):
        raise ValueError('duplicate case in submission')
    commit = tool_commit()
    plan = []
    for case in args.case:
        (path,) = INPUT.glob(f'{case:02}_*.toml')
        if (case in EVENTS) != args.prepare:
            raise ValueError('submit late cases separately with --prepare')
        if args.restart and (case not in (1, 4, 9, 17) or args.restart < 1):
            raise ValueError('restart variants require a positive step in 1, 4, 9 or 17')
        key = case_key(args, case)
        folder = args.ledger / f'{key}-s{args.seed}'
        name = f'{args.ledger.name}-{folder.name}-{uuid.uuid4().hex[:12]}'
        if (saved := name_file(folder)).exists():
            name = saved.read_text()
        if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*', name):
            raise ValueError('choose a simple ledger name')
        text = case_text(args, case, path)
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
            config=hashlib.sha256(text.encode()).hexdigest(),
            tool=digest(Path(__file__)),
            tool_commit=commit,
            impact=digest(INPUT / 'impact.csv') if case == 21 else None,
        )
        if submitted(folder, job):
            print(folder.name, 'already submitted')
        else:
            plan.append((folder, job, text))
    return plan


def lacking_data(args, plan):
    """Check the data of all cases in one call inside the installation at the site."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(__file__, folder / 'regime_set.py')
        for _, job, text in plan:
            (folder / f'{job["key"]}.toml').write_text(text)
        command = ('python', 'regime_set.py', 'check')
        if args.host == 'habrok':
            env = os.environ | ({'FWL_DATA': args.data} if args.data else {})
            output = run(*command, cwd=folder, env=env)
        else:
            job_file = run(
                *('norma', 'submit', '--dry-run', '--install', args.install),
                *('--name', 'data-check', '--', 'true'),
            )
            (env_file,) = set(re.findall(r'source (\S+/env\.sh)', job_file))
            data = f'export FWL_DATA={shlex.quote(args.data)} && ' if args.data else ''
            script = (
                'd=$(mktemp -d) && trap \'rm -rf "$d"\' EXIT && cd "$d" && tar -xf - && '
                f'source {env_file} && {data}{" ".join(command)}'
            )
            files = sorted(folder.iterdir())
            with (folder / 'cases.tar').open('w+b') as stream:
                with tarfile.open(fileobj=stream, mode='w') as archive:
                    for path in files:
                        archive.add(path, path.name)
                stream.seek(0)
                gateway = os.environ.get('NORMA_GATEWAY', 'kapteyngateway')
                output = run('ssh', gateway, script, stdin=stream)
    report = json.loads(output.splitlines()[-1])
    return {key: files for key, files in report.items() if files}


def scheduler_command(args, job, files):
    """Return the submission command for one CPU and the pattern of its job number."""
    cooling = is_cooling(args, job['case'])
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
            job['name'],
            '--time=25:05:00' if cooling else '--time=24:05:00',
            '--cpus-per-task=1',
            '--wrap',
            ' '.join(command) + '; rc=$?; echo "$rc" > exit_code; exit "$rc"',
        ]
        return cmd, r'(?m)^(\d+)'
    cmd = [
        'norma',
        'submit',
        '--install',
        args.install,
        '--name',
        job['name'],
        '--host',
        args.host,
        '--cpus',
        '1',
        '--mem',
        '12',
    ]
    for file in files:
        cmd.extend(['--input', file])
    return [*cmd, '--', *command], r'cluster (\d+)'


def send(args, folder, job, text):
    """Write the job folder and submit it. Remove the folder if the scheduler refuses."""
    folder.mkdir(parents=True)
    (folder / 'case.toml').write_text(text)
    for src in (Path(__file__), INPUT / 'impact.csv'):
        shutil.copyfile(src, folder / src.name)
    write(folder / 'job.json', job)
    cmd, pattern = scheduler_command(args, job, sorted(f.name for f in folder.iterdir()))
    name_file(folder).unlink(missing_ok=True)
    try:
        output = run(*cmd, cwd=folder, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        forms = (form.format(name=job['name']) for form in REFUSED[cmd[0]])
        answer = exc.output.strip()
        if exc.returncode == 1 and any(re.fullmatch(form, answer) for form in forms):
            shutil.rmtree(folder)
            # norma refuses a second run under a name whose remote folder exists.
            if 'can exist already' not in answer:
                name_file(folder).write_text(job['name'])
        else:
            (folder / 'submission.txt').write_text(exc.output)
        raise
    (folder / 'submission.txt').write_text(output + '\n')
    match = re.search(pattern, output)
    if not match:
        raise ValueError(f'job id missing in {output}')
    write(folder / 'scheduler.json', dict(id=match[1], command=cmd))
    print(output, job['name'], match[1], sep='\n', flush=True)


def submit(args):
    """Submit the cases that have no job yet, or name the data or the cases that are left."""
    plan = submission_plan(args)
    if plan and (lacking := lacking_data(args, plan)):
        for key, files in lacking.items():
            print(f'{key}: missing data', *files, sep='\n  ')
        return True
    for i, (folder, job, text) in enumerate(plan):
        try:
            send(args, folder, job, text)
        except subprocess.CalledProcessError as exc:
            print(exc.output.strip())
            if folder.exists():
                print(f'{folder}: unknown answer; look by hand for {job["name"]} in the queue')
                i += 1
            print('not submitted:', *(f.name for f, _, _ in plan[i:]))
            print('Repeat the same command to submit them.')
            return True
    return False


def collect_run(folder, fetch):
    """Read an identified scheduler result and reject incomplete or stale output."""
    job = json.loads((folder / 'job.json').read_text())
    scheduler = json.loads((folder / 'scheduler.json').read_text())
    if not scheduler['id']:
        raise ValueError('no scheduler id')
    if fetch and job['host'] != 'habrok':
        cmd = ['norma', 'fetch', job['name'], '--dest', folder]
        for file in ('result.json', 'rows.csv.gz', 'exit_code', 'manifest.json'):
            cmd.extend(['--include', '/' + file])
        run(*cmd)
    rc = int((folder / 'exit_code').read_text())
    short = job.get('short', False)
    cooling = job['case'] in COOLING_CASES and not short
    if rc == RESTART_CLOCK_EXIT and cooling and job['restart']:
        raise TimeoutError('clock limit before restart')
    if rc == 124:
        raise TimeoutError('external time limit')
    if rc:
        raise ValueError(f'job exited with {rc}')
    result = json.loads((folder / 'result.json').read_text())
    manifest = json.loads((folder / 'manifest.json').read_text())
    if result['scheduler_id'] != scheduler['id']:
        raise ValueError('scheduler id mismatch')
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
    if job['case'] == 21 and digest(folder / 'impact.csv') != job['impact']:
        raise ValueError('impact file changed')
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
    start, end = snap_age(t, start), snap_age(t, end)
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


def common_ages(tracks):
    """Choose shared ages in yr outside all intervals that straddle the impact."""
    frames = [frame for group in tracks for frame in group]
    start = max(f.Time.iloc[0] for f in frames)
    end = min(f.Time.iloc[-1] for f in frames)
    ages = np.linspace(start, end, 5)[1:-1]
    jumps = []
    for frame in frames:
        for i in np.flatnonzero(np.diff(frame.n_impacts_applied)):
            jumps.append((frame.Time.iloc[i], frame.Time.iloc[i + 1]))
    if jumps:
        before = min(pair[0] for pair in jumps)
        after = max(pair[1] for pair in jumps)
        if len(jumps) != len(frames) or before < start or after > end:
            raise ValueError('no common bracket around impact')
        inside = (ages > np.nextafter(before, np.inf)) & (ages < np.nextafter(after, -np.inf))
        ages[inside] = after
    return start, end, sorted(set(ages.tolist()))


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
            ):
                raise ValueError('invalid trajectory')
            if sample['code'] == 12:
                if len(frame) != 13:
                    raise ValueError('invalid trajectory length')
            elif (frame.runtime.iloc[:-1] >= LIMIT).any() or len(
                solid_prefix(frame, sample['phi_crit'])
            ) != len(frame):
                raise ValueError('invalid trajectory')
            group.append(frame)
        tracks.append(group)
    start, end, ages = common_ages(tracks)
    results = []
    for sample, group in zip(samples, tracks, strict=True):
        metrics_by_seed = []
        states = []
        for seed, frame in enumerate(group):
            peaks = [k for k in frame if k.startswith('peak_')]
            part = interval(frame.drop(columns=peaks), start, end)
            elapsed = part.runtime.iloc[-1] - part.runtime.iloc[0]
            if elapsed <= 0:
                raise ValueError('invalid elapsed time')
            metrics = landmarks(part, ages) | {'wall_s': elapsed}
            threshold = sample['phi_crit']
            if sample['code'] == 12:
                metrics.update(sample['fixed'][seed])
                duration = frame.Time.iloc[-1] - frame.Time.iloc[0]
                metrics['steps_per_yr'] = metrics['steps'] / duration
                metrics['wall_s_per_yr'] = metrics['wall_s'] / duration
                for field in ('M_planet', *TOTALS):
                    metrics[field + '_final'] = frame[field].iloc[-1]
                states.append('12 steps')
            else:
                for key in (
                    f'count_{threshold}',
                    f'first_{threshold}_yr',
                    f'last_{threshold}_yr',
                ):
                    metrics.pop(key, None)
                solid = frame.Phi_global.iloc[-1] <= threshold
                if solid:
                    metrics['solid_yr'] = frame.Time.iloc[-1]
                state = '24 h' if frame.runtime.iloc[-1] >= LIMIT else 'molten'
                states.append('solid' if solid else state)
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


def review_marks(records, starts):
    """Retain repeated atmosphere failures and restart mismatches from any seed."""
    marks = set()
    for seed in range(starts):
        _, result, frame = records[seed]
        for mark in result['flags'].get('marks', []):
            if mark in ('atm_repeated', 'core_residual', 'solver_residual') or mark.startswith(
                'restart_'
            ):
                marks.add(mark)
        for key, delta in result['diagnostics'].items():
            if key.startswith('restart_'):
                field = key.removeprefix('restart_')
                # The control magnitude cannot exceed the resumed magnitude plus the difference.
                if abs(delta) > scatter_limit(field, frame[field].abs().max() + abs(delta)):
                    marks.add(key)
    return sorted(marks)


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
        if job.get('case') == 21 and job['impact'] != other['impact']:
            raise ValueError('mixed impact files')
        if any(result[k] != meta[k] for k in (*INSTALLATION, 'machine', 'spectrum')) or any(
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
        review=review_marks(records, starts),
        impact=job['impact'] if job.get('case') == 21 else None,
    )
    fixed = result['code'] == 12
    if fixed or (job.get('case') in COOLING_CASES and not job.get('short', False)):
        threshold = None if fixed else result['phi_crit']
        if fixed:
            meta['fixed'] = []
        diagnostics = sorted(k for k in records[0][2] if k.startswith(('peak_', 'delta_')))
        names = {k.split('_', 1)[1] for k in diagnostics}
        if len(names) != len(diagnostics):
            raise ValueError('ambiguous trajectory diagnostics')
        columns = list(TRACK) + diagnostics
        meta['columns'] = columns
        tracks = []
        for seed in range(meta['starts']):
            _, sample, frame = records[seed]
            if not fixed and sample['phi_crit'] != threshold:
                raise ValueError('mixed solidification thresholds')
            measured = [sample['wall_s'], *sample['diagnostics'].values()]
            if not np.isfinite(measured).all() or sample['wall_s'] <= 0:
                raise ValueError('invalid measurement')
            prefix = frame if fixed else solid_prefix(frame, threshold)
            restart = {
                k: v for k, v in sample['diagnostics'].items() if k.startswith('restart_')
            }
            if fixed:
                meta['fixed'].append(
                    dict(wall_s=sample['wall_s'], steps=len(frame) - 1, **restart)
                )
            fields = sorted(k for k in frame if k.startswith(('peak_', 'delta_')))
            if fields != diagnostics or names != sample['diagnostics'].keys() - restart.keys():
                raise ValueError('missing or inconsistent trajectory diagnostics')
            tracks.append(prefix[columns].to_numpy(dtype=float).tolist())
        snap = aligned(meta | dict(tracks=tracks, phi_crit=threshold, key=job['key']))[0]
        if starts == 4:
            # The shortest of four tracks can exclude a late discrepancy in a pair.
            excess = set()
            for seed in range(1, starts):
                pair = snapshot({0: records[0], 1: records[seed]}, ages, True)
                excess.update(above_half_percent(pair))
            snap['pair_excess'] = sorted(excess)
        return snap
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
    meta['metric_count'] = len(snap['values'])
    with (
        TemporaryDirectory(dir=path.parent) as tmp,
        path.with_suffix('.lock').open('a') as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            raise FileExistsError(path)
        staged = Path(tmp) / path.name
        if 'tracks' in snap:
            sidecar = staged.with_suffix('.npz')
            np.savez_compressed(sidecar, *snap['tracks'])
            meta['trajectory_sha256'] = digest(sidecar)
        with staged.open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['meta', json.dumps(meta, separators=(',', ':'))])
            for k, v in snap['values'].items():
                writer.writerow([k, v, snap['spread'][k]])
        if 'tracks' in snap:
            target = path.with_suffix('.npz')
            if target.exists() and digest(target) != meta['trajectory_sha256']:
                raise FileExistsError(target)
            sidecar.replace(target)
        staged.replace(path)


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
    check_reference(baseline)
    if baseline.get('mixed_crossings') or len(set(baseline.get('states', []))) > 1:
        raise ValueError('unstable reference end states or crossings')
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
        if 'tracks' in current and current['code'] != 12:
            same_stop = all(
                sample['code'] == (10 if sample['states'][0] == 'solid' else 11)
                and 'molten' not in sample['states']
                for sample in (current, other)
            )
        if not same_stop or any(
            other[k] != current[k] for k in ('machine', 'ages', 'config', 'impact')
        ):
            raise ValueError(f'incompatible {label} machine, samples, stop or inputs')
        if 'tracks' not in current:
            changes[label] = compare(current['values'], other['values'], baseline['spread'])
            continue
        metrics = (current['values'], other['values'], baseline['spread'])
        keys = sorted(set(metrics[0]).intersection(*metrics[1:]))
        changes[label] = compare(*({k: d[k] for k in keys} for d in metrics))
        if excess := above_half_percent(baseline):
            changes[label]['scatter'] = excess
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
    """List physical metrics above the maximum permitted reference scatter."""
    excess = set(snap.get('pair_excess', []))
    for key, value in snap['values'].items():
        if key in COSTS or checked_elsewhere(key):
            continue
        if key.startswith('count_') and snap.get('mixed_crossings'):
            continue
        scale = snap['values']['O_kg_total'] if key == 'O_change_kg' else value
        if snap['spread'][key] > scatter_limit(key, scale):
            excess.add(key)
    return sorted(excess)


def check_reference(snap):
    """Reject a noisy or unconverged reference even on a shorter common interval."""
    issues = above_half_percent(snap) + snap['review']
    if issues:
        raise ValueError(f'unstable reference: {issues}')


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


def publish(path, entries):
    """Merge a case into the latest report under a lock shared by collectors."""
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = json.loads(path.read_text()) if path.exists() else {}
        write(path, report | entries)


def collect(args):
    """Report each requested case, including absent jobs, without submitting work."""
    failures = 0
    report_path = args.ledger / 'report.json'
    keys = {case: case_key(args, case) for case in args.case}
    entries = {case: f'{key}-pair' if args.scatter == 2 else key for case, key in keys.items()}
    publish(
        report_path,
        dict.fromkeys(entries.values(), dict(state='REVIEW', reason='collection pending')),
    )
    try:
        for path in args.ledger.glob('*-s*/job.json'):
            if json.loads(path.read_text())['sha'] != args.sha:
                raise ValueError(f'{path}: wrong commit, expected {args.sha}')
    except RECORD_ERRORS as exc:
        publish(
            report_path, dict.fromkeys(entries.values(), dict(state='FAIL', reason=str(exc)))
        )
        return True
    for case, key in keys.items():
        entry = entries[case]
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
            if any(j['sha'] != args.sha for j, _, _ in records.values()):
                raise ValueError(f'wrong commit, expected {args.sha}')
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
            if args.scatter:
                details['above_half_percent'] = above_half_percent(snap)
                if details['above_half_percent']:
                    changes.setdefault('starts', {})['scatter'] = details['above_half_percent']
            if snap['review']:
                changes['run'] = snap['review']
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
            publish(report_path, {entry: pending})
            compare_previous(args.previous, key, records, baseline, row)
        publish(report_path, {entry: row})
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
    commands.add_parser('check', help='list the missing data of the case files in this folder')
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
    get.add_argument('--sha', required=True, help='expected full commit of the submitted jobs')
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
    if args.action == 'check':
        return check()
    if args.short:
        for case in args.case:
            case_key(args, case)
    if args.hysteresis and not args.method:
        parser.error('specify --method for hysteresis')
    if args.action == 'submit':
        return submit(args)
    if not re.fullmatch('[a-f0-9]{40}', args.sha):
        parser.error('specify the full commit with --sha')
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
