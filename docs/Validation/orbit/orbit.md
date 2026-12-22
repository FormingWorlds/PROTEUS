# Validation: `src/proteus/orbit/orbit.py`

## What this page checks

This page checks the tidal evolution of the orbit in `proteus.orbit.orbit`. Tides raised on the planet by the star change the eccentricity $e$ of the orbit; the model `sp0d` evolves the orbit alone, and `sp1d` also follows the spin of the planet. The page on the [response at the present rotation](response.md) checks the final spin and the tidal torque of `sp1d`. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, the eccentricity and the spin of the planet evolve at the wrong rate. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case. The `reference_pinned` marker is registered in `pyproject.toml`.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_orbit.py::test_sp0d_de_dt_matches_driscoll_barnes_2015_eq16` | Driscoll & Barnes (2015)[^cite-driscoll2015], Astrobiology 15, 739, Eq. 16 | Pins the prefactor `21/2`, the `a^-6.5` exponent, and the linear-in-`e` dependence of `sp0d`'s tidal eccentricity rate at unit-scale parameters. Also asserts sign and order-of-magnitude, with discrimination guards against `a^5` and `a^7` neighbouring exponents. |
| `tests/orbit/test_orbit.py::test_sp1d_conserves_total_angular_momentum` | Angular-momentum conservation for an isolated two-body system with only internal tidal torques (analytical limit, not paper-specific) | For `sp1d` (which, unlike `sp0d`, tracks the planet's spin), pins that planet-spin + orbital angular momentum is conserved to `rel=1e-6` across a real, non-trivial step (`e`: 0.3 to below 0.2). |
| `tests/orbit/test_orbit.py::test_sp1d_spin_am_gain_matches_orbital_am_loss` | Same conservation law as above, more targeted | The planet's spin AM is ~1e-6 of the system total, so the raw-sum check above is nearly blind to a bug confined to `domega_dt`. This test instead pins `Delta(spin AM) == -Delta(orbital AM)` directly, at a tolerance where the two comparable-magnitude quantities discriminate a coefficient bug the raw-sum check misses. |

## Eccentricity rate of sp0d

!!! note "Why the test gives a positive rate"
    `Imk2` represents $\mathrm{Im}(k_2)$, the imaginary part of the planet's tidal Love number. The test sets `Imk2` to +1 to check the formula, so the rate is positive. A negative value makes `sp0d` damp the eccentricity. See the [sign convention note](#sign-convention-note).

**Why this check exists.** The eccentricity rate has a steep power of the semi-major axis. A wrong exponent of $a$ or a wrong prefactor changes the rate by large factors without an error message.

**What it tests.** Driscoll & Barnes (2015), Eq. 16, give $de/dt = (21/2)\, \mathrm{Im}(k_2)\, M_\star^{3/2} G^{1/2} R_p^5 / (M_p\, a^{13/2})\; e$, with $k_2$ the Love number, $M_\star$ and $M_p$ the masses of the star and the planet, $R_p$ the planet radius and $a$ the semi-major axis. The test works in SI units and sets $\mathrm{Im}(k_2) = 1$, $M_\star = M_p = 1$ kg, $R_p = 1$ m, $a = 2$ m and $e = 0.5$, with the real gravitational constant $G$, and compares the rate with the closed form. With $a^5$ in place of $a^{6.5}$ the rate would be more than 100 % off, and with $a^7$ more than 10 %; the test checks both, and that the rate is positive.

**How we know the right answer.** The closed form of Eq. 16 at these inputs.

**Why it matters.** `sp0d` gives the eccentricity evolution of a run with this tidal model.

**Known limit.** The test checks Eq. 16 at a prescribed `Imk2`. It does not call a tidal module. With both masses and the radius set to 1 in SI units, the test cannot detect a wrong exponent on these quantities.

![Eccentricity rate of sp0d against semi-major axis](../../assets/validation/orbit_sp0d_de_dt.svg#only-light){ width="80%" }
![Eccentricity rate of sp0d against semi-major axis](../../assets/validation/orbit_sp0d_de_dt_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the semi-major axis $a$ in m and the y-axis the eccentricity rate $de/dt$ in s$^{-1}$, both on log scales. The inputs are those above: $e$ = 0.5, and the masses, the planet radius and $\mathrm{Im}(k_2)$ are 1 in SI units. The line is the finite-difference rate of `sp0d`, and the squares are Eq. 16 with $a^{-13/2}$ (context). The dashed and dotted lines are the $a^{-5}$ and $a^{-7}$ forms that the test rejects. The filled circle is the asserted value at $a$ = 2, to relative 1e-3. A pass means that the circle and the squares lie on the line, between the 2 rejected forms for $a > 1$.

??? info "Test details"
    - Reference: Driscoll & Barnes (2015), Astrobiology 15, 739, Eq. 16 (closed form).
    - Tolerance: relative 1e-3; the $a^{-5}$ form must miss by more than 100 % and the $a^{-7}$ form by more than 10 %.
    - Test id: `tests/orbit/test_orbit.py::test_sp0d_de_dt_matches_driscoll_barnes_2015_eq16`
    - Command: `pytest -m reference_pinned tests/orbit/test_orbit.py --validation-plots`

## Angular momentum of sp1d

**Why this check exists.** Tides move angular momentum between the orbit and the spin of the planet. A coefficient that differs between the orbital equations and the spin equation makes the total change, which no other output shows.

**What it tests.** The test sets a star of 1 solar mass and a planet of 1 Earth mass and 1 Earth radius, with moment of inertia $0.33\,M_p R_p^2$, at $a$ = 0.02 AU, $e$ = 0.3 and a spin period of 1 day. The Love number is $k_2 = -0.01 - 0.02i$. It takes one `sp1d` step of 1e5 yr in which the eccentricity falls from 0.3 to below 0.2. The sum of the spin angular momentum of the planet and the orbital angular momentum must stay the same.

**How we know the right answer.** For an isolated 2-body system with only internal tidal torques, the total angular momentum is conserved.

**Why it matters.** `sp1d` gives the spin and the orbit of a run with this tidal model.

**Known limit.** A common factor on all 3 rate equations, for example a scaled Love number, keeps the angular momentum conserved and passes both sp1d cases. The spin angular momentum is about 1e-6 of the total, so this check cannot see an error in the spin equation alone; the next case covers it.

![Spin, orbital and total angular momentum before and after one sp1d step](../../assets/validation/orbit_sp1d_total_angular_momentum.svg#only-light){ width="80%" }
![Spin, orbital and total angular momentum before and after one sp1d step](../../assets/validation/orbit_sp1d_total_angular_momentum_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The bars are the spin, orbital and total angular momentum $L$, in kg m$^2$ s$^{-1}$ on a log scale. They show $L$ before and after 1 `sp1d` step of 1e5 yr. The 2 total bars are the asserted values: they must agree to relative 1e-6. The spin and orbit bars are context; the spin is about $10^{-6}$ of the total, so the total follows the orbit. A pass means that the 2 total bars have the same height. The changes of spin and orbit are too small to see at this scale; the next case checks them.

??? info "Test details"
    - Reference: angular-momentum conservation of an isolated 2-body system (analytical limit).
    - Tolerance: relative 1e-6 on the total.
    - Test id: `tests/orbit/test_orbit.py::test_sp1d_conserves_total_angular_momentum`
    - Command: `pytest -m reference_pinned tests/orbit/test_orbit.py --validation-plots`

## Spin gain equals orbital loss in sp1d

**Why this check exists.** An error in the spin rate `domega_dt` alone changes a quantity that is about 1e-6 of the total, so the case above cannot see it.

**What it tests.** Over the same step, the change of the spin angular momentum must equal minus the change of the orbital angular momentum. Both changes must be larger than 1e30 kg m$^2$ s$^{-1}$ in size, the spin must gain and the orbit must lose.

**How we know the right answer.** The same conservation law as above, applied to the 2 changes, which are of comparable size.

**Why it matters.** The spin rate sets the spin period `axial_period` of the planet in a run with `sp1d`.

![Spin angular momentum gained in one sp1d step](../../assets/validation/orbit_sp1d_spin_orbit_exchange.svg#only-light){ width="80%" }
![Spin angular momentum gained in one sp1d step](../../assets/validation/orbit_sp1d_spin_orbit_exchange_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The bar is the asserted spin gain of angular momentum in 1 `sp1d` step. The grey band runs from the spin gain divided by 1.05 to the spin gain divided by 0.95. This is the window that the test accepts for the orbital loss. The orbital loss is not drawn: it is only 1.7e-7 of the orbital angular momentum, a difference of 2 large numbers. The solver tolerance moves it by about 0.4 %, so its drawn value would change between machines. The test also asserts that both changes are above 1e30 and that the orbit loses what the spin gains. A pass means that the orbital loss, which is not drawn, lies in the band.

??? info "Test details"
    - Reference: angular-momentum conservation, applied to the exchange between spin and orbit (analytical limit).
    - Tolerance: relative 5e-2 between the spin gain and the orbital loss.
    - Test id: `tests/orbit/test_orbit.py::test_sp1d_spin_am_gain_matches_orbital_am_loss`
    - Command: `pytest -m reference_pinned tests/orbit/test_orbit.py --validation-plots`

## Sign convention note

For an eccentric orbit, a negative `Imk2` reduces the eccentricity in `sp0d`. This agrees with Driscoll & Barnes (2015)[^cite-driscoll2015], who write the positive dissipation efficiency as $-\mathrm{Im}(k_2)$ (Eq. 4). For $e > 0$, $de/dt$ has the sign of `Imk2` (Eq. 16). As the eccentricity falls, the orbit shrinks because $da/dt = 2ae\,de/dt$ (Eq. 15). Both rates vanish when `Imk2` or $e$ is zero.

- **Dummy** returns `orbit.dummy.Imk2` unchanged. It must be zero (the default) or negative. The validator `le(0.0)` in `config/_orbit.py` rejects positive values.
- **LovePy** returns zero if the mantle fails the viscosity check against `orbit.lovepy.visc_thresh`. Otherwise `run_lovepy` returns the signed imaginary part from `calc_lovepy_tides`, which is negative for positive tidal dissipation. For individual modes, `store_lovepy_tides` in `orbit/lovepy.py` uses `-sign(omega)` and reverses the sign for the 2 modes at frequency $-\omega$. These signs do not change the scalar that `sp0d` reads.
- **Obliqua** supplies a Love number for each mode. For a positive orbital period, `run_obliqua` returns minus the mean of the absolute values of their imaginary parts. The orbit wrapper stores this value in `Imk2` for `orbit.obliqua.n = [2]` and zero for other degrees.

A tide with the forcing frequency $\sigma$ and the time dependence $\exp(+i\sigma t)$ heats the planet at a rate proportional to $-\sigma\,\mathrm{Im}(k)$. A planet without an energy source of its own can only take energy from the tide, so $\sigma\,\mathrm{Im}(k) \leq 0$ holds for every mode and for both signs of $\sigma$. The total heating can stay positive when a single mode breaks this rule, but that mode drives the spin and the orbit in the wrong direction. To check each mode that PROTEUS stores or evaluates, run `pytest tests/orbit/test_passivity.py`. With `obliqua` and `lovepy` installed, `pytest tests/integration/test_integration_tidal_passivity.py` checks the modes that these modules return for a solid and for a partly molten planet.

To check the scalar formula with prescribed Love numbers, run `pytest tests/orbit/test_obliqua.py -k returns_a_genuine_scalar`.

To check that a negative `Imk2` reduces both eccentricity and semi-major axis in `sp0d`, run `pytest tests/orbit/test_orbit.py -k sp0d_negative_imk2`.

[^cite-driscoll2015]: P. E. Driscoll, R. Barnes, *[Tidal Heating of Earth-like Exoplanets around M Stars: Thermal, Magnetic, and Orbital Evolutions](https://doi.org/10.1089/ast.2015.1325)*, Astrobiology, 15, 739-760, 2015. Preprint [arXiv:1509.07452](https://arxiv.org/abs/1509.07452). [SciX](https://scixplorer.org/abs/2015AsBio..15..739D/abstract).
