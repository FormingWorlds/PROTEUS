"""The numbers of the lid seal pages, as fragments of their text.

``<name>`` stands for a printed number that equals the value ``name`` of ``check_numbers.py`` to
its last digit, ``<below:name>`` for the closest upper limit of the value at that digit. Any other
digit is a count, a definition or a choice of the text (``the 2 atmospheres``): the fragment only
holds the page to it.
"""

from __future__ import annotations

TUTORIAL = [
    'the 2 atmospheres',
    '`crust_rate` is above 0',
    'It is IW+<iw_close> when the seal closes and IW+<iw_open> at the end of the run without',
    'in steps 4 to 6 use the PALEOS v2 tables',
    'with the PALEOS v2 tables and the other',
    'commands use PALEOS v2 with',
    'The PALEOS v2 runs give',
    'Use the PALEOS v2 runs from step 6',
    'laws of CALLIOPE <calliope>.',
    *(f'## Step {i}: ' for i in range(1, 8)),
    'at 1 AU',
    'tau_leak = <tau> ',
    'at its default, <delta_close_km> km',
    '(default <delta_close_km> km)',
    '(default <phi_close>)',
    'The run stops at <end_kyr> kyr',
    'is <crust_km> km thick, so the crust jumps from 0 to <crust_km> km',
    'any `delta_close` up to <crust_km_down> km',
    '$\\Phi$ falls from <phi_c> to <phi_next>',
    'At <end_kyr> kyr the atmosphere with the seal holds <less> % less water',
    'a leak time of <tau_kyr> kyr',
    'a leak time of <tau_fast> yr',
    'ends <fast_more> % above the open run',
    '`tau_leak` to `1e2`',
    'water at <end_kyr> kyr',
    '`crust_rate` above 0',
    'show the 2 parts',
    '`delta_close` to 0.3 m',
    'is 0 or a whole cell',
    # Rows built by hand
    'build 4 helpfile rows',
    'are both above 0',
    '4 terms of the atmosphere call',
    'the last 2 rows',
    'moved by <dt_surf> K, less than the <dt_surf_min> K a secant needs, so the secant gives 0:',
    'of 2 consecutive earlier rows: <secant> W',
    'from the rows at <row_b> and <row_c> yr, <rows_back> row back (code 3)',
    'secant <secant> W m-2 K-1 (<rows_back> row back)`',
    '$4 \\sigma T_\\mathrm{surf}^3$ (code 4)',
    'gives the 4 terms',
    'of the same 2 rows (cut code 2)',
    'the grey tangent, <grey> W m$^{-2}$ K$^{-1}$; <secant> lies below it',
    '/ (1 - w)$',
    '= <f_skin> W m$^{-2}$ per open area here, not <f_open>.',
    '(here <f_resid> W m$^{-2}$)',
    'above <resid_warn> W m$^{-2}$',
    'and 1 more in that format',
    'the step from <row_d> yr is on the row at <row_e> yr',
    'the rows at <row_a> and <row_b> yr have code 0; code 0 also',
    'A code 3 slope',
    'records code 5',
    'lists all 5 codes',
]

EXPLANATION = [
    'in 3 cases',
    '(<phi_open_percent> % by default)',
    'holds <less> % less water at <end_kyr> kyr',
    'with $\\tau$ = <tau_fast> yr in place of <tau_kyr> kyr',
    'reads 2 quantities',
    '`lid_weight > 0`',
    '| no crust | 0 |',
    'The default `delta_close` is <delta_close_km> km',
    'On the <cells>-cell mesh of the stored run the top cell is <crust_km> km thick',
    'any `delta_close` up to <crust_km_down> km, 0.3 m included',
    'any `lid_weight` above 0,',
    'a weight of $<weight_floor>$ or less as 0,',
    'just above $<weight_floor>$',
    '`phi_close + <phi_band>`',
    '`<delta_ratio> delta_close`',
    '`lid_weight` is 0 it reads',
    '\\frac{1}{\\tau}',
    ',\\ 0\\right)',
    'The default is 0. It is 0 when',
    '<chi_d> by default',
    '= 1/\\tau + k_i$',
    '$(1/\\tau) : k_i$',
    'below $<s2_cutoff>$ bar',
    'S$_2$ law returns 0,',
    'their floor is 0;',
    'every floor is 0,',
    'closes at $\\Phi_c = <phi_c>$',
    '(1 - F_\\mathrm{tl})',
    'the sums of these 2 masses',
    'Both columns are 0 at closure',
    '1 kg more in the atmosphere raises the floor by about <floor_per_kg> kg',
    '\\left(1 - e^',
    '$\\tau \\to 0$',
    '$\\lambda_i = 0$',
    'more than $<sweep_tol>$ of its held mass',
    'whose leak came out as 0,',
    '`crust_rate = 0`',
    'for 3 reasons',
    '($\\lambda_i \\Delta t < 0.1$)',
    'holds $<h2_open>$ kg of H$_2$ at <end_kyr> kyr, the sealed one $<h2_seal>$ kg',
    'masses differ by less than <below:carbon_gap> %',
    'above $83.15\\,T/23$ bar, about <co2_peak> bar at 1500 K',
    'CO above about <co_peak> bar and CH$_4$ above about <ch4_peak> bar',
    'The 3 you change first',
    '(default 0: no volcanic leak)',
    '(default <delta_close_km> km)',
]

VALIDATION = [
    'over 6 starts uses older runs with PALEOS v1',
    'in log10 units',
    'at IW-2 and IW+2',
    'Stored PALEOS v1 data',
    'front trapping with PALEOS v2',
    'with the PALEOS v2 tables',
    'runs with PALEOS v1',
    'and CALLIOPE <calliope_old>',
    'the laws of CALLIOPE <calliope>;',
    'The end state of 120 and 480 steps',
    '$\\tau$ = $10^{-3}\\,\\Delta t$',
    'the 5 noble gases',
    'to the floor by <euler_miss> % after',
    'in 3 ways',
    'the 2-region',
    # Convergence
    'from <phi_c> to <phi_end> that the',
    'under its seal in <held_kyr> kyr',
    'in 120 and in 480 equal steps',
    'it is <step_min> to <step_max> yr, not longer than the steps of the 120-step path '
    '(<conv_step> yr)',
    'the largest over the 6 masses',
    'the error of 120 steps over that of 480 steps; 4 is the first-order value',
    '| 120 steps | 480 steps |',
    ', 120 steps |',
    '$\\lambda \\Delta t$ is <conv_ratio_2> and <conv_ratio_3>,',
    'those 2 rows',
    # Front trapping
    'to 4/5 crystals and 1/5 trapped melt',
    'in these 3 cases',
    'it is <front_rate> times the rate',
    'over 1 to 3 steps',
    'would keep $<mean_melt>\\,M_\\mathrm{mantle}$',
    'hand sums over 3 steps',
    'in 15 steps',
    # Stored runs
    'with $\\tau$ = <tau_fast> yr',
    'the next <rows_after> rows',
    'all 4 species',
    'The 3 stored runs',
    'at the end at <hold_bound> times it or more',
    'at least <hold_bound> times that of the run',
    'and end <less> % below it',
    'must stay within <below:fast_max> % of the open run',
    'end <fast_more> % above it',
    'With $\\tau$ = <tau_fast> yr the held water stays within $<below:fast_floor>$ of its floor',
    'With $\\tau$ = <tau_kyr> kyr the held water ends <above_floor> % above its floor',
    'from <fast_more> % above to <less> % below',
    'over <old_pairs> older pairs of runs',
    'with a 3000 m cell',
    'includes 5 starts with changes of about $<old_dt>$ K',
    'each of the <old_pairs> pairs',
    'holds <old_more> % more water at <end_kyr> kyr',
    'the closure times span <old_close_span> yr',
    'is <old_seal_span> % with the seal and <old_open_span> % without it',
    'the 3 tutorial runs',
    'The first 2 curves differ by less than <below:less_max> %',
    'The seal closes at <close_kyr> kyr',
    '($-$<less> % and <fast_more> %)',
    'every difference below <below:fast_max> %',
    'percentage points of <old_more> %',
    # Invariants
    '`crust_rate = 0`',
    'finite and above 0 K',
    'at <scan_points> leaks',
    '3 made-up floors pin this: 3 roots',
    'above 0 at every sample after a leak of 0,',
    'next to a leak of 0 also',
    'above $83.15\\,T/23$ bar',
    'temperature above 0 K',
    'not both 0 below',
    'a closing time above 0 yr;',
    'the 2 leak parts',
    'of its 2 rates',
    '/(4\\pi R^2)$',
    'the melt columns are 0 and',
]

# The convergence table, whose values take about 20 s: one row per relaxation time 10^# yr.
TABLE_POWERS = range(2, 8)
TABLE_ROW = '| $10^#$ | $<coarse#>$ | $<fine#>$ | <cut#> | $<mass#>$ |'
TABLE = [
    'The $<n2_entries>$ entries at $\\tau$ = $10^3$ and $10^4$ yr are errors of the held N$_2$. In '
    'these 2 rows the errors of the held CO$_2$ are a little smaller, $<co2_held3>$ and '
    '$<co2_held4>$ (see',
    'At the 6 values of $\\tau$ in the table, with 120 steps of <conv_step> yr, it reaches '
    '$<held_gas_max>$ of the held CO$_2$ and N$_2$',
    'It reaches $<water_slow>$ of the atmospheric water',
    'it reaches <co2_moved> % (CO$_2$',
    'over the inventory is at most $<below:coarse_max>$',
    *(TABLE_ROW.replace('#', str(power)) for power in TABLE_POWERS),
]

# The other numbers of each section of the Validation page, in order: settings and tolerances of
# the tests that the section names.
TEST_NUMBERS = {
    'What this page checks': '1 1 10 100 100 10 2 6',
    'The floor uses the dissolved fractions of the chemistry solve': '1 3 1e-12',
    'At a constant floor the held mass relaxes as the exponential, for any step length': (
        '10 100 1 1 5 0.4 1 1 10 100 1 1 100 100 0 3 3 3 1e-12 1e-12 1e-12 1 100 5'
    ),
    'The volcanic rate closes the mass balance of the held volatile': (
        '40 0 0.0017 0.2 0 0.2 0.4 1 1 0.01 1 0 0.01 0.1 1 0 0 0 4 4 1 1 1 1e-14 1e-12 1e-13 40'
    ),
    'The leak stops at the floor of the end state': '0 1 1 100 1 1e-9 1e-12',
    'The step converges to the continuous law': (
        '0.19 0.135 43 100 10 10^{-4} 0.1 4 3.5 10^{-11} 1.5\\times10^{-3} 0.1 10^4 100 1 10 '
        '10 10^{-4} 1.5\\times10^{-3} 1 0 10^{-4} 1.5\\times10^{-3} 3.5 4 0.1'
    ),
    'With front trapping the floor counts the solid formed since closure': (
        '0.0017 0.05 1 1 0.2 0.1 0.8 0.2 0.3 0.001 0.19 0.0017 0.3 0.12 0.02 0.1 0.35 1 '
        '0.0017 0 1e-10 1e-12 1e-14'
    ),
    'The crystal columns of the seal start at zero and are checked on resume': (
        '2 0 0 0 0 0 1 0 2 0 0 0 0 0 0 0 2 1e-15 1e-13'
    ),
    'A remelt under the seal returns the youngest solid first': (
        '0.3 0.2 0.1 0.1 0.4 0.15 0.12 0.03 0.25 0.05 1e-13 1e-12 1e12'
    ),
    'A short relaxation time gives the gas-melt equilibrium': '2 2 1e-9',
    'A finite relaxation time lies between the held and the open atmosphere': '2 3 0.3 0.15',
    'The closing row of the tutorial sits on its floor': '10^{-15} 10^{-15}',
    'The tutorial atmosphere lies between the held run and the open run': (
        '100 100 10^{15} 100 100 100 1e-12 2 0.005 100 0.0005 0.00005 0.05'
    ),
}

# The numbers in each python block of the tutorial, in order.
CODE_NUMBERS = [
    '',
    '0.5 0 .0 1e3 .1 .1 .3 .3 .3',
    '1 1 .6 0 0 .0 .5 0 .6',
    '-1 -1 140 .3 .3 .3 .3 .3 .3 .3 .3',
    '2 1 7.5 6 1e3 1e3 1.02 1.0 0 1e3 1 0.0 1 150',
    '10.0 20.0 30.0 40.0 1150.0 1160.0 1170.0 1170.005 14000.0 14400.0 14800.0 14801.0 2 0.4 '
    '21.9 2 1 1440.0 1500.0 0.01 2.0 1 1 -1 2 2 1 .1 2 1 -1 .1 2 1',
    '22 10.2 .1 2 .1 2',
    '0 20 30 0 40 1 3 50 50.0 1180.0 15200.0 0 0 0 0 3 3',
]

# Every formula, unit, power and symbol with a digit on the pages.
NAMES = {
    'CH$_4$', 'CO$_2$', 'H$_2$', 'H$_2$O', 'H$_2$S', 'N$_2$', 'NH$_3$', 'O$_2$', 'S$_2$',
    'SO$_2$', 'CO2', 'H2O', 'fO2', 'K$^{-1}', 'm$^{-2}', 'yr$^{-1}', 'K-1', 'm-1', 'm-2',
    'R^2', 'surf}^3', 'M_0', 'log10',
}  # fmt: skip

RULES = {
    'Tutorials/lid_seal.md': TUTORIAL,
    'Explanations/lid_seal.md': EXPLANATION,
    'Validation/outgas/lid_seal.md': VALIDATION + TABLE,
}
