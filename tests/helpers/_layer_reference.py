"""Continuous drainage of one mush node whose solver porosity falls to zero.

The layer scheme drains the pore melt of a node over each coupling step and
holds it to the solver porosity, taken linear in time within the step. A node
that freezes within a few steps then keeps what the continuous problem gives:
pore melt that drains at its own relative rate, held to a porosity that falls
linearly in time, or along a path of linear pieces, whose crystallised part keeps ``D`` times the concentration
of the melt it grew from and passes the rest of its volatiles on. This module
integrates that problem with SciPy's LSODA, with no coupling step and no
sub-step, for the validation cases of ``tests/outgas/test_node_record.py`` and
``tests/outgas/test_layer_trapping.py``.

Two regimes alternate. While the porosity falls faster than the melt drains,
the pore melt equals the porosity and crystallises at the difference of the
two rates. Once the melt drains faster, it falls below the porosity and drains
freely until the porosity catches up with it. Events on both conditions switch
between the regimes, so the integrator never steps across one.

Testing standards: docs/How-to/testing.md,
docs/Explanations/test_framework.md
"""

from __future__ import annotations

from collections.abc import Callable

from scipy.integrate import solve_ivp


def kept_share(
    rate_of: Callable[[float], float],
    porosity: float,
    duration: float,
    floor: float,
    entry: float,
    partition: float = 0.0,
    rtol: float = 1.0e-10,
) -> float:
    """Share of a node's buried volatiles it keeps until its porosity reaches ``floor``.

    The node holds the pore melt ``entry`` [1], at or above ``porosity`` [1],
    the solver porosity at the start, which falls linearly to 0 over
    ``duration`` [s]; the node is locked when the porosity reaches ``floor``
    [1]. ``rate_of(f)`` is the drainage rate of pore melt ``f`` relative to
    itself, the outflow over the melt volume [s-1]. Melt beyond the porosity
    crystallises in place, the excess over it at the start included, and its
    crystals keep ``partition`` [1] times its concentration; the rest of the
    volatiles stays in the pore melt and drains with it. Returns the volatiles
    in the pore melt and in those crystals at the floor, over the volatiles
    buried at the start [1].
    """
    path = [(0.0, porosity), (duration, 0.0)]
    return kept_share_path(rate_of, path, floor, entry, partition, rtol)


def kept_share_path(
    rate_of: Callable[[float], float],
    path: list[tuple[float, float]],
    floor: float,
    entry: float,
    partition: float = 0.0,
    rtol: float = 1.0e-10,
) -> float:
    """:func:`kept_share` for a porosity linear between the points of ``path``.

    ``path`` lists (time [s], porosity [1]) in time order, the porosity not
    rising and reaching ``floor`` within the last piece.
    """
    p0 = path[0][1]
    grown = partition * (entry - p0) / entry
    melt, pore, crystal = p0, 1.0 - grown, grown
    for (ta, pa), (tb, pb) in zip(path[:-1], path[1:]):
        slope = (pa - pb) / (tb - ta)
        stop = tb if pb > floor else ta + (pa - floor) / slope

        def bound(t, ta=ta, pa=pa, slope=slope):
            return pa - slope * (t - ta)

        t = ta
        capped = melt >= pa * (1.0 - 1.0e-12) and slope > rate_of(pa) * pa
        melt = min(melt, pa)
        for _ in range(1000):
            if t >= stop * (1.0 - 1.0e-12):
                break
            if capped:
                t, pore, crystal = _capped(
                    rate_of, bound, slope, partition, (t, stop), pore, crystal, rtol
                )
                melt, capped = bound(t), False
            else:
                t, melt, pore = _free(rate_of, bound, (t, stop), melt, pore, rtol)
                capped = True
        else:
            raise RuntimeError('the drainage reference switched regimes 1000 times')
        if pb <= floor:
            return pore + crystal
    raise ValueError('the porosity path does not reach the floor')


def _capped(rate_of, bound, slope, partition, span, pore, crystal, rtol):
    """Integrate while the pore melt is the porosity; stop where the melt drains faster."""

    def rhs(t, y):
        p = bound(t)
        growth = max(slope - rate_of(p) * p, 0.0) * y[0] / p
        return [-rate_of(p) * y[0] - partition * growth, partition * growth]

    def leaves(t, y):
        p = bound(t)
        return slope - rate_of(p) * p

    leaves.terminal, leaves.direction = True, -1
    sol = solve_ivp(
        rhs, span, [pore, crystal], method='LSODA', rtol=rtol, atol=1e-14, events=leaves
    )
    return float(sol.t[-1]), float(sol.y[0, -1]), float(sol.y[1, -1])


def _free(rate_of, bound, span, melt, pore, rtol):
    """Integrate while the pore melt lies below the porosity; stop where they meet."""

    def rhs(t, y):
        r = rate_of(y[0])
        return [-r * y[0], -r * y[1]]

    def meets(t, y):
        return y[0] - bound(t)

    meets.terminal, meets.direction = True, 1
    sol = solve_ivp(
        rhs, span, [melt, pore], method='LSODA', rtol=rtol, atol=1e-14, events=meets
    )
    return float(sol.t[-1]), float(sol.y[0, -1]), float(sol.y[1, -1])
