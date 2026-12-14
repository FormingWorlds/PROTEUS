"""Print the trace-oxygen numbers of ``docs/Explanations/outgas.md`` from atmodeller solves.

The solves use the stored rows of ``tests/data/escape/o_trace_case32`` (1 Earth mass) and
``o_trace_case106`` (10 Earth masses) with only ``O_kg_total`` (and, for the case without
graphite, ``C_kg_total``) changed. Rates are central differences over ``O x 1.01^+-1``.
The data ranges of the solubility laws are those of the atmodeller docstrings and of the
papers cited on the page.

Usage, from the root of PROTEUS with atmodeller installed::

    python tools/verification/trace_oxygen/doc_numbers.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ''  # folder that run_outgassing writes to, set by main
DATA = ROOT / 'tests' / 'data' / 'escape'
N2_DATA_IW_MIN = -8.3  # N2_basalt_dasgupta22: IW-8.3 to IW+8.7
N2_DATA_T_MAX_K = 2327.0 + 273.15  # highest temperature of those data, 2327 C
S2_DATA_T_MAX_K = 1773.0  # Boulliung & Wood (2023) sulfide experiments, 1473 to 1773 K


def case(name):
    """Config and stored helpfile row of the case ``name``."""
    from proteus.config import read_config_object

    return read_config_object(DATA / name / 'config.toml'), json.loads(
        (DATA / name / 'row.json').read_text()
    )


def solve(config, row0, o_kg, below_stop=False, **totals):
    """Row after an atmodeller solve with ``O_kg_total = o_kg``, or None if it fails.

    With ``below_stop``, ``O_TRACE_MIN_KG`` is 0 for the solve, so O at or below the status 19
    stop value is still solved and the solver alone decides whether the state converges.
    """
    import proteus.outgas.atmodeller as A
    from proteus.outgas.wrapper import run_outgassing

    row = copy.deepcopy(row0)
    row.update(O_kg_total=o_kg, **{f'{e}_kg_total': v for e, v in totals.items()})
    stop, A.O_TRACE_MIN_KG = A.O_TRACE_MIN_KG, 0.0 if below_stop else A.O_TRACE_MIN_KG
    try:
        run_outgassing({'output': OUT}, config, row, initial=False)
    except Exception as exc:  # a failed solve is a result here
        print(f'    solve at {o_kg:.3e} kg O failed: {type(exc).__name__}: {exc}'[:200])
        return None
    finally:
        A.O_TRACE_MIN_KG = stop
    return row


def rate(config, row0, o_kg, **totals):
    """Print the IW units per factor of 10 in O at ``o_kg``, with the gas share of O, the
    carbon activity and the graphite formula there; print nothing more if a solve fails."""
    lo, mid, hi = (solve(config, row0, o_kg * f, **totals) for f in (1 / 1.01, 1.0, 1.01))
    if None in (lo, mid, hi):
        return
    s = (hi['fO2_shift_IW_derived'] - lo['fO2_shift_IW_derived']) / math.log10(1.01**2)
    f_gas = mid['O_kg_atm'] / mid['O_kg_total']
    print(
        f'  rate at {o_kg:.4e} kg O: {s:.3f} IW units per factor of 10, gas share {f_gas:.4f}, '
        f'carbon activity {mid["C_cd_activity"]:.3f}, '
        f'graphite formula {1 / (0.5 * f_gas + 0.25 * (1 - f_gas)):.3f}'
    )


def main():
    """Print the numbers in the order of the page, with the solve files in a temporary folder."""
    global OUT
    with tempfile.TemporaryDirectory() as OUT:
        numbers()


def numbers():
    """Print the numbers in the order of the page."""
    config, row = case('o_trace_case32')
    o_row, t_k = row['O_kg_total'], row['T_magma']
    print(f'case 32 row: O {o_row:.4e} kg, T_magma {t_k:.0f} K, P_surf {row["P_surf"]:.4f} bar')
    at_row = solve(config, row, o_row)
    diw = at_row['fO2_shift_IW_derived']
    print(f'  offset at the row IW{diw:+.2f}; below the N2 data by {N2_DATA_IW_MIN - diw:.1f}')
    print(
        f'  above the N2 data by {t_k - N2_DATA_T_MAX_K:.0f} K, the S2 data by '
        f'{t_k - S2_DATA_T_MAX_K:.0f} K'
    )
    for e, gas in (('N', 'NH3'), ('S', 'H2S')):
        atm, liq = at_row[f'{e}_kg_atm'], at_row[f'{e}_kg_liquid']
        print(
            f'  {e}: atmosphere {atm:.2e} kg ({gas} {at_row[f"{gas}_kg_atm"]:.2e} kg of gas), '
            f'melt {liq:.2e} kg'
        )
    deep = solve(config, row, 1.0e7)
    print(
        f'  at 1e7 kg O: IW{deep["fO2_shift_IW_derived"]:+.2f}, N atmosphere '
        f'{deep["N_kg_atm"]:.2e} kg, S atmosphere {deep["S_kg_atm"]:.2e} kg'
    )

    for o in (1.0e16, 1.0e11):
        rate(config, row, o)
    low = solve(config, row, 1.0e6, below_stop=True)
    print(
        f'  at 1e6 kg O: IW{low["fO2_shift_IW_derived"]:+.2f}, P_surf change '
        f'{100 * (low["P_surf"] / at_row["P_surf"] - 1):+.4f} % from the row'
    )

    import attrs

    c_kg = 1.0e15  # below graphite saturation; mass_thresh below it keeps C in the solve
    cfg_c = attrs.evolve(config, outgas=attrs.evolve(config.outgas, mass_thresh=1.0e13))
    print(f'  C {c_kg:.0e} kg, mass_thresh 1e13 kg:')
    rate(cfg_c, row, o_row, C=c_kg)

    lowest = {}
    for name, masses in {'o_trace_case32': (1.5,), 'o_trace_case106': (3.0, 1.5)}.items():
        cfg, r = case(name)
        for o in masses:
            ok = solve(cfg, r, o, below_stop=True) is not None
            print(f'{name}: solve at {o} kg O {"converges" if ok else "fails"}')
            lowest[name] = o if ok else lowest.get(name, math.inf)
    worst = max(lowest.values())
    if math.isinf(worst):
        print('no ratio: a case has no tested O that solves')
        return
    print(
        f'1e6 kg over the lowest O that solves in both cases ({worst} kg): {1.0e6 / worst:.2e}'
    )


if __name__ == '__main__':
    sys.exit(main())
