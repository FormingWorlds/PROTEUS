"""Thermodynamics of S2 to S8, written apart from AGNI and CALLIOPE, for the sulfur vapour tests.

The state of a gas is ``temp`` [K], ``p`` [Pa] and ``x``, the share of S2 in the model gas that
counts all atoms of S2 to S8 as S2. ``cp_other`` is the constant heat capacity of the other gases
[J K-1 mol-1]. A ``table`` function returns the heat capacities [J K-1 mol-1], the enthalpies
[J mol-1] and the entropies [J K-1 mol-1] of S2 to S8 at 1 atm or 1 bar (``table.p_ref`` [Pa]).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

R_GAS = 8.314462618  # [J K-1 mol-1]
ATM = 101325.0  # [Pa]
DATA = Path(__file__).parents[1] / 'validation' / 'data' / 'sulfur_vapour'
K = np.arange(2, 9)  # atoms per molecule

# Rau et al. (1973), Tables 1 and 2, for S2 to S8: Cp = a + 1e-3 b T + 1e5 c / T^2 [cal K-1 mol-1],
# enthalpy [kcal mol-1] and entropy [cal K-1 mol-1] at 298.15 K and 1 atm
RAU = np.array(
    [
        [8.540, 0.280, -0.790, 31.20, 54.40],
        [12.854, 1.040, -1.554, 33.81, 64.39],
        [19.092, 0.783, -2.820, 34.84, 74.22],
        [25.558, 0.253, -3.771, 26.14, 73.74],
        [31.580, 0.120, -4.400, 24.36, 84.60],
        [37.038, 0.613, -4.723, 27.17, 97.41],
        [42.670, 0.860, -5.110, 24.32, 102.76],
    ]
).T


def rau_table(temp):
    """Heat capacity, enthalpy and entropy from Rau et al. (1973)."""
    a, b, c, h0, s0 = RAU
    b, c, t0 = 1e-3 * b, 1e5 * c, 298.15
    cp = a + b * temp + c / temp**2
    h = 1e3 * h0 + a * (temp - t0) + b * (temp**2 - t0**2) / 2 - c * (1 / temp - 1 / t0)
    s = s0 + a * np.log(temp / t0) + b * (temp - t0) - c * (1 / temp**2 - 1 / t0**2) / 2
    return 4.184 * cp, 4.184 * h, 4.184 * s


rau_table.p_ref = ATM


def cea_table(temp):
    """The same quantities from the 9-coefficient fits in the database of NASA CEA."""
    fits = np.loadtxt(DATA / 'nasa_cea_fits.csv', delimiter=',', comments='#', skiprows=5)
    c = fits[fits[:, 1] == (300 if temp <= 1000 else 1000), 2:].T
    cp = sum(c[i] * temp ** (i - 2) for i in range(7))
    h = -c[0] / temp**2 + (c[1] * np.log(temp) + c[7]) / temp
    h = h + sum(c[i] * temp ** (i - 2) / (i - 1) for i in range(2, 7))
    s = -c[0] / temp**2 / 2 - c[1] / temp + c[2] * np.log(temp) + c[8]
    s = s + sum(c[i] * temp ** (i - 2) / (i - 2) for i in range(3, 7))
    return R_GAS * cp, R_GAS * temp * h, R_GAS * s


cea_table.p_ref = 1e5


def molecules(temp, p, x, table=rau_table):
    """Pressures of S2 to S8 [Pa] and the true moles per model mole, by bisection for ln p(S2)."""
    _, h, s = table(temp)
    g = h - temp * s
    ln_k = (K / 2 * g[0] - g) / (R_GAS * temp)

    def pressures(y):
        return table.p_ref * np.exp(ln_k + K / 2 * y)

    low, high = -300.0, np.log(p / table.p_ref)
    for _ in range(200):
        mid = (low + high) / 2
        filled = np.sum(pressures(mid) * (1 + K / 2 * (1 - x) / x)) > p
        low, high = (low, mid) if filled else (mid, high)
    p_k = pressures(low)
    return p_k, p * x / np.sum(K / 2 * p_k)


def mixture_entropy(temp, p, x, cp_other, table=rau_table):
    """Entropy of 1 model mole [J K-1], up to a constant."""
    p_k, n = molecules(temp, p, x, table)
    s = np.sum(n * p_k / p * (table(temp)[2] - R_GAS * np.log(p_k / table.p_ref)))
    if x < 1:
        s += (1 - x) * (cp_other * np.log(temp) - R_GAS * np.log((1 - x) * p / n))
    return s


def entropy_gradient(temp, p, x, cp_other, table=rau_table, step=1e-4):
    """d ln T / d ln P at constant entropy, by central differences of the entropy."""

    def slope(axis):
        up, down = [1.0, 1.0], [1.0, 1.0]
        up[axis], down[axis] = np.exp(step), np.exp(-step)
        return mixture_entropy(temp * up[0], p * up[1], x, cp_other, table) - mixture_entropy(
            temp * down[0], p * down[1], x, cp_other, table
        )

    return -slope(1) / slope(0)


def closed_split(temp, p, x, table=rau_table):
    """True moles n, 1 + d ln n / d ln T, and heat capacity [J K-1] per model mole.

    With e_k = d ln K_k / d ln T, the pressures at constant p and x change as
    s_k = d ln p_k / d ln T = e_k - (k/2) sum(w p e) / sum(w p k/2), w_k = 1 + (k/2) (1 - x) / x.
    """
    cp, h, _ = table(temp)
    p_k, n = molecules(temp, p, x, table)
    half, e = K / 2, (h - K / 2 * h[0]) / (R_GAS * temp)
    w = 1 + half * (1 - x) / x
    s = e - half * np.sum(w * p_k * e) / np.sum(w * p_k * half)
    atoms = np.sum(half * p_k)
    change = np.sum(half * p_k * s) / atoms
    heat = np.sum(p_k * (cp + h * s / temp)) - np.sum(p_k * h) * change / temp
    return n, 1 - change, x / atoms * heat


def closed_gradient(temp, p, x, cp_other, table=rau_table):
    """d ln T / d ln P = R n delta / C, with the derivatives in closed form."""
    n, delta, heat = closed_split(temp, p, x, table)
    return R_GAS * n * delta / (heat + (1 - x) * cp_other)
