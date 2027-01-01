"""Unit tests for the liquidus_super initial-condition mode.

Covers:

(1) ``_resolve_zalmoxis_temperature_mode``: PROTEUS -> Zalmoxis mode
    mapping (liquidus_super -> adiabatic_from_cmb, accretion/isentropic
    -> adiabatic, others pass through).

(2) ``_resolve_zalmoxis_anchor_temperatures``: liquidus_super delegates to the
    super-liquidus solve and returns the solved adiabat's CMB and surface
    temperatures; every other mode echoes ``tcmb_init`` and ``tsurf_init``.

(2b) ``solve_superliquidus_adiabat``: the solver finds the surface
    temperature (hence entropy) of the coolest adiabat that is fully molten
    everywhere with at least ``delta_T_super`` of superheat above the
    configured liquidus, and raises when that superheat is unreachable. The
    expensive PALEOS adiabat is mocked so the bracketing and error logic are
    unit-tested deterministically.

(3) ``load_zalmoxis_configuration`` end-to-end: liquidus_super propagates the
    solved cmb_temperature into the ``config_params`` dict consumed by
    ``zalmoxis.solver.main``.

The Fei+2021 / Belonoshko+2005 piecewise liquidus, still used to evaluate the
superheat, is:
    T = 1831 * (1 + P/4.6)**0.33      for P < 2.55 GPa  (Belonoshko+2005)
    T = 6000 * (P/140)**0.26          for P >= 2.55 GPa (Fei+2021)
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture(autouse=True)
def _clear_superliquidus_solver_cache():
    """Drop the per-process super-liquidus solve cache around every test, so a
    cached result from one case (real or mocked) never leaks into another."""
    from proteus.interior_struct.zalmoxis import _clear_superliquidus_cache

    _clear_superliquidus_cache()
    yield
    _clear_superliquidus_cache()


# ----------------------------------------------------------------------
# (1) PROTEUS -> Zalmoxis temperature_mode mapping
# ----------------------------------------------------------------------


class TestResolveZalmoxisTemperatureMode:
    """``_resolve_zalmoxis_temperature_mode`` mapping rules."""

    def test_liquidus_super_maps_to_adiabatic_from_cmb(self):
        """PROTEUS ``liquidus_super`` mode maps to Zalmoxis
        ``adiabatic_from_cmb``. The PROTEUS side solves the fully-molten
        anchor temperature before handing the mode to Zalmoxis as a standard
        CMB adiabat.
        """
        from proteus.interior_struct.zalmoxis import (
            _resolve_zalmoxis_temperature_mode,
        )

        assert _resolve_zalmoxis_temperature_mode('liquidus_super') == 'adiabatic_from_cmb'
        # Discrimination: the output must NOT pass the input through
        # verbatim. A regression that returned 'liquidus_super' to Zalmoxis
        # would fail in the structure solver downstream (Zalmoxis does not
        # recognise that token); pin the rename explicitly.
        assert _resolve_zalmoxis_temperature_mode('liquidus_super') != 'liquidus_super'

    @pytest.mark.parametrize('mode', ['accretion', 'isentropic'])
    def test_accretion_isentropic_collapse_to_adiabatic(self, mode):
        """PROTEUS ``accretion`` and ``isentropic`` both collapse to the
        Zalmoxis ``adiabatic`` mode (no separate CMB anchor).
        """
        from proteus.interior_struct.zalmoxis import (
            _resolve_zalmoxis_temperature_mode,
        )

        out = _resolve_zalmoxis_temperature_mode(mode)
        assert out == 'adiabatic'
        # Discrimination: must NOT collapse to ``adiabatic_from_cmb``
        # (which would silently anchor at config.planet.tcmb_init even
        # for non-CMB modes) or pass the input string through verbatim.
        assert out != 'adiabatic_from_cmb'
        assert out != mode

    @pytest.mark.parametrize(
        'mode',
        ['isothermal', 'linear', 'adiabatic', 'adiabatic_from_cmb'],
    )
    def test_pass_through_unchanged(self, mode):
        """Modes that exist verbatim on the Zalmoxis side
        (``isothermal``, ``linear``, ``adiabatic``, ``adiabatic_from_cmb``)
        are passed through unchanged by the resolver.
        """
        from proteus.interior_struct.zalmoxis import (
            _resolve_zalmoxis_temperature_mode,
        )

        out = _resolve_zalmoxis_temperature_mode(mode)
        assert out == mode
        # Discrimination: must not silently remap to the special
        # ``adiabatic_from_cmb`` token used by ``liquidus_super``. A
        # regression that defaulted everything to the CMB-anchored branch
        # would still pass an equality-only check for ``adiabatic_from_cmb``
        # but fail for the other three modes here.
        if mode != 'adiabatic_from_cmb':
            assert out != 'adiabatic_from_cmb'

    def test_unknown_mode_passes_through_unchanged(self):
        """Discriminator: validator (in _planet.py) is the source of
        truth for accept/reject; this helper must NOT add a second
        rejection point. Otherwise, adding a new mode would require
        two updates and silently mismap on miss.
        """
        from proteus.interior_struct.zalmoxis import (
            _resolve_zalmoxis_temperature_mode,
        )

        out = _resolve_zalmoxis_temperature_mode('hypothetical_future_mode')
        assert out == 'hypothetical_future_mode'
        # Discrimination: the resolver must not silently coerce an unknown
        # mode to one of the two special remapped tokens. A regression that
        # added a fallthrough branch would land on one of these.
        assert out not in ('adiabatic', 'adiabatic_from_cmb')


# ----------------------------------------------------------------------
# (2) liquidus_super CMB temperature: gate and delegation to the solve
# ----------------------------------------------------------------------


def _make_minimal_config(
    delta_T_super=500.0,
    tcmb_init=6000.0,
    temperature_mode='liquidus_super',
    tsurf_init=3900.0,
):
    """Build a stub config exposing only fields the resolver reads."""
    cfg = MagicMock()
    cfg.planet.delta_T_super = delta_T_super
    cfg.planet.tcmb_init = tcmb_init
    cfg.planet.tsurf_init = tsurf_init
    cfg.planet.temperature_mode = temperature_mode
    return cfg


class TestResolveZalmoxisAnchorTemperatures:
    """Mode gate and delegation of the CMB and surface pair to ``solve_superliquidus_adiabat``."""

    def test_non_liquidus_super_returns_tcmb_init_verbatim(self):
        """For any non-liquidus_super mode the resolver echoes
        ``config.planet.tcmb_init`` verbatim and does not run the
        super-liquidus solve or consult ``hf_row['P_cmb']``.
        """
        from proteus.interior_struct.zalmoxis import (
            _resolve_zalmoxis_anchor_temperatures,
        )

        cfg = _make_minimal_config(tcmb_init=7199.0, temperature_mode='adiabatic_from_cmb')
        # hf_row carries a P_cmb value but it must NOT be consulted here.
        T, T_surf = _resolve_zalmoxis_anchor_temperatures(
            cfg, {'P_cmb': 135e9}, 'adiabatic_from_cmb'
        )
        assert (T, T_surf) == pytest.approx((7199.0, 3900.0))
        # Discrimination: must be exactly tcmb_init, not diverted into the
        # liquidus_super solve (which ignores tcmb_init and returns a much
        # hotter, fully-molten CMB temperature). Even a nearby-but-different
        # value would signal the gate failing.
        assert abs(T - 7199.0) < 1e-6

    def test_liquidus_super_returns_solved_cmb_temperature(self, monkeypatch):
        """liquidus_super delegates to ``solve_superliquidus_adiabat`` and
        returns the solved adiabat's CMB temperature, NOT ``tcmb_init`` and
        NOT the legacy liquidus-plus-offset anchor.
        """
        import proteus.interior_struct.zalmoxis as zmod

        sentinel = {
            'surface_T': 4241.0,
            'S_target': 10591.0,
            'cmb_T': 8765.0,
            'achieved_superheat': 500.0,
            'binding_P': 1.2e11,
            'P_cmb': 6.7e11,
        }
        seen = {}

        def fake_solve(config, hf_row):
            seen['hf_row'] = hf_row
            return sentinel

        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', fake_solve)
        cfg = _make_minimal_config(delta_T_super=500.0, tcmb_init=6000.0)
        T, T_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg, {'P_cmb': 6.7e11}, 'liquidus_super'
        )
        assert (T, T_surf) == pytest.approx((8765.0, 4241.0))
        # The resolver must use the solve result, not tcmb_init.
        assert T != pytest.approx(6000.0)
        # Discrimination against the removed behaviour: the old anchor was
        # liquidus(670 GPa) + 500 ~ 9580 K, distinct from the solved 8765 K.
        legacy_anchor = 6000.0 * (670.0 / 140.0) ** 0.26 + 500.0
        assert abs(T - legacy_anchor) > 100.0
        # The helpfile row is forwarded to the solve unchanged.
        assert seen['hf_row'] == {'P_cmb': 6.7e11}


class TestExternalTemperatureSourceSkipsResolve:
    """A structure solve driven by an external temperature source reuses the
    last solved super-liquidus CMB anchor instead of re-solving it.

    On evolution re-solves the structure follows an evolved Aragog/SPIDER T(r),
    so the super-liquidus anchor is not the temperature source and its value is
    discarded. The resolver must skip the scan-and-bisection on those calls,
    while the internal-dispatch initial-condition path still solves the anchor.
    """

    @staticmethod
    def _counting_solve(calls, cmb_T=8765.0):
        """Stand-in solve that counts invocations and returns a fixed anchor."""

        def fake_solve(config, hf_row):
            calls['n'] += 1
            return {
                'surface_T': 4241.0,
                'S_target': 10591.0,
                'cmb_T': cmb_T,
                'achieved_superheat': 500.0,
                'binding_P': 1.2e11,
                'P_cmb': 6.7e11,
            }

        return fake_solve

    def test_external_source_reuses_last_anchor(self, monkeypatch):
        """An external-T re-solve returns the last solved anchor without calling
        the super-liquidus solve, even after P_cmb has drifted since that solve.
        """
        import proteus.interior_struct.zalmoxis as zmod

        calls = {'n': 0}
        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', self._counting_solve(calls))
        # Simulate the internal-dispatch IC solve having recorded the anchor.
        cfg = _make_minimal_config(tcmb_init=6000.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', 8765.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', 4241.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(cfg))

        # P_cmb has drifted from the 6.7e11 the anchor was solved at; the
        # external path must not re-solve regardless of the drift.
        T, T_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg,
            {'P_cmb': 6.73e11},
            'liquidus_super',
            external_temperature_source=True,
        )
        assert calls['n'] == 0, 'the super-liquidus solve must be skipped on the external path'
        assert (T, T_surf) == pytest.approx((8765.0, 4241.0))
        # Discrimination: the reused value is the solved anchor, not the much
        # cooler tcmb_init fallback (a >2700 K gap here).
        assert abs(T - 6000.0) > 100.0

    def test_external_source_before_any_solve_falls_back_to_tcmb_init(self, monkeypatch):
        """Edge case: with no anchor solved yet, an external-T call uses
        ``tcmb_init`` as the anchor and still skips the solve.
        """
        import proteus.interior_struct.zalmoxis as zmod

        calls = {'n': 0}
        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', self._counting_solve(calls))
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', None)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', None)
        cfg = _make_minimal_config(tcmb_init=6000.0)

        T, T_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg,
            {'P_cmb': 6.7e11},
            'liquidus_super',
            external_temperature_source=True,
        )
        assert calls['n'] == 0, 'the solve must be skipped even with no cached anchor'
        assert (T, T_surf) == pytest.approx((6000.0, 3900.0))
        # Discrimination: the fallback is tcmb_init, not the 8765 K the solve
        # would have produced had it run.
        assert abs(T - 8765.0) > 100.0

    @pytest.mark.physics_invariant
    def test_external_source_ignores_anchor_solved_for_another_superheat(self, monkeypatch):
        """An anchor solved for a different superheat or mantle EOS is not
        reused on the external path: the call falls back to ``tcmb_init``, the
        same rule the anchor-failure path applies, and still skips the solve.
        """
        import proteus.interior_struct.zalmoxis as zmod

        calls = {'n': 0}
        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', self._counting_solve(calls))
        cfg_old = _make_minimal_config(delta_T_super=200.0, tcmb_init=6000.0)
        cfg = _make_minimal_config(delta_T_super=500.0, tcmb_init=6000.0)
        cfg.interior_struct.zalmoxis.mantle_eos = cfg_old.interior_struct.zalmoxis.mantle_eos
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', 8765.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', 4241.0)
        monkeypatch.setattr(
            zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(cfg_old)
        )

        T, T_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg, {'P_cmb': 6.7e11}, 'liquidus_super', external_temperature_source=True
        )
        assert calls['n'] == 0, 'the external path must not solve the anchor'
        assert (T, T_surf) == pytest.approx((6000.0, 3900.0))
        # Discrimination: the 200 K-superheat anchor (8765 K) is far from the fallback.
        assert abs(T - 8765.0) > 100.0

        # A different mantle EOS at the same superheat is also a mismatch.
        cfg_eos = _make_minimal_config(delta_T_super=200.0, tcmb_init=6000.0)
        cfg_eos.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
        cfg_old.interior_struct.zalmoxis.mantle_eos = 'PALEOS-2phase:MgSiO3'
        monkeypatch.setattr(
            zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(cfg_old)
        )
        T_eos, T_eos_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg_eos, {'P_cmb': 6.7e11}, 'liquidus_super', external_temperature_source=True
        )
        assert (T_eos, T_eos_surf) == pytest.approx((6000.0, 3900.0))
        assert calls['n'] == 0, 'the external path must not solve the anchor'

    def test_internal_dispatch_solves_despite_cached_anchor(self, monkeypatch):
        """The skip is gated on the external-source flag, not on a cached
        anchor: an internal-dispatch call re-solves even when an anchor exists,
        so the initial condition is never silently short-circuited.
        """
        import proteus.interior_struct.zalmoxis as zmod

        calls = {'n': 0}
        monkeypatch.setattr(
            zmod, 'solve_superliquidus_adiabat', self._counting_solve(calls, cmb_T=8765.0)
        )
        # A stale anchor is present, but the internal path must ignore it.
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', 9999.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', 4999.0)
        cfg = _make_minimal_config(tcmb_init=6000.0)

        T, T_surf = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg,
            {'P_cmb': 6.7e11},
            'liquidus_super',
            external_temperature_source=False,
        )
        assert calls['n'] == 1, 'internal dispatch must re-solve the anchor'
        assert (T, T_surf) == pytest.approx((8765.0, 4241.0))
        # Discrimination: the freshly solved value, not the stale cached anchor.
        assert abs(T - 9999.0) > 100.0

    @pytest.mark.parametrize(
        'stored', [(8765.0, None), (None, 4241.0)], ids=['cmb_only', 'surface_only']
    )
    def test_half_set_stored_pair_falls_back_to_the_config_pair(self, monkeypatch, stored):
        """One stored value without the other is no pair: the external path takes tcmb_init
        and tsurf_init together, never a stored value with a config value."""
        import proteus.interior_struct.zalmoxis as zmod

        calls = {'n': 0}
        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', self._counting_solve(calls))
        cfg = _make_minimal_config(tcmb_init=6000.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', stored[0])
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', stored[1])
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(cfg))
        pair = zmod._resolve_zalmoxis_anchor_temperatures(
            cfg, {'P_cmb': 6.7e11}, 'liquidus_super', external_temperature_source=True
        )
        assert pair == pytest.approx((6000.0, 3900.0))
        assert calls['n'] == 0


class TestSuperliquidusMemoBound:
    """The super-liquidus memos keep a bounded number of entries."""

    def test_lru_dict_drops_least_recently_used(self):
        """At capacity an insert drops the least recently used entry; a read
        counts as a use, so a read entry outlives an older unread one."""
        from proteus.interior_struct.zalmoxis import _LRUDict

        d = _LRUDict(maxsize=3)
        for k in 'abc':
            d[k] = k.upper()
        assert d['a'] == 'A'  # 'a' is now the most recently used
        d['d'] = 'D'
        # Without the read, 'a' (the oldest insert) would be the one dropped.
        assert list(d) == ['c', 'a', 'd']
        assert 'b' not in d
        # Re-inserting an existing key refreshes it without growing the map.
        d['c'] = 'C2'
        assert len(d) == 3 and list(d)[-1] == 'c' and d['c'] == 'C2'
        # Edge case: a capacity below 1 is refused.
        with pytest.raises(ValueError, match='maxsize'):
            _LRUDict(maxsize=0)

    def test_module_memos_are_bounded(self):
        """Both module memos hold at most ``_SUPERLIQ_CACHE_MAXSIZE`` entries,
        so a long-lived process that solves many distinct anchors does not
        keep every one; the oldest key goes first and clearing empties both."""
        import proteus.interior_struct.zalmoxis as zmod

        n = zmod._SUPERLIQ_CACHE_MAXSIZE
        try:
            for memo in (zmod._SUPERLIQ_CACHE, zmod._SUPERLIQ_FAILED):
                for i in range(n + 5):
                    memo[(i, 500.0, 'PALEOS:MgSiO3')] = {'cmb_T': 6000.0 + i}
                assert len(memo) == n
                assert (0, 500.0, 'PALEOS:MgSiO3') not in memo
                assert (n + 4, 500.0, 'PALEOS:MgSiO3') in memo
            zmod._clear_superliquidus_cache()
            assert len(zmod._SUPERLIQ_CACHE) == 0 and len(zmod._SUPERLIQ_FAILED) == 0
        finally:
            # The synthetic entries must not reach later tests in this process.
            zmod._clear_superliquidus_cache()

    def test_lru_dict_copy_keeps_entries_and_bound(self):
        """A copy holds every entry in the same order with the same
        ``maxsize``, and reading from it leaves the original order alone."""
        from proteus.interior_struct.zalmoxis import _LRUDict

        d = _LRUDict(maxsize=3)
        for k in 'abc':
            d[k] = k.upper()
        c = d.copy()
        assert isinstance(c, _LRUDict) and c.maxsize == 3
        assert list(c.items()) == [('a', 'A'), ('b', 'B'), ('c', 'C')]
        assert c['a'] == 'A' and list(d) == ['a', 'b', 'c']
        c['d'] = 'D'
        assert list(c) == ['c', 'a', 'd'] and len(d) == 3


# ----------------------------------------------------------------------
# (2b) The super-liquidus solve itself (logic, with a mocked adiabat)
# ----------------------------------------------------------------------


_FAKE_BINDING_OFFSET = 3700.0  # synthetic: min superheat = T_surface - this


def _install_fake_solver_deps(monkeypatch, ceiling_T=4800.0):
    """Patch the solver's EOS dependencies with deterministic stubs.

    The synthetic adiabat is ``T(P) = (T_surface - 3700) + T_liq(P)``: monotone
    in pressure, with a uniform superheat above the liquidus of
    ``T_surface - 3700`` K (independent of the pressure range, so the same
    requested margin is reachable for any P_cmb). The offset places the
    delta_T_super = 500 K solution at T_surface ~ 4200 K, inside the solver's
    surface-temperature scan window. Above ``ceiling_T`` the deep half is set to
    NaN so the profile reads as EOS-table-exhausted, which is how the solver
    detects its upper limit. The real ``paleos_liquidus`` is used for the
    liquidus, so the superheat arithmetic is exercised without loading any
    PALEOS table.
    """
    import numpy as np
    import zalmoxis.eos_export as eos_export
    from zalmoxis.melting_curves import paleos_liquidus

    import proteus.interior_struct.zalmoxis as zmod

    monkeypatch.setattr(
        zmod,
        'load_zalmoxis_material_dictionaries',
        lambda: {'PALEOS:MgSiO3': {'eos_file': '/stub/eos.dat'}},
    )
    monkeypatch.setattr(zmod, 'resolve_2phase_mgsio3_paths', lambda *a, **k: (None, None))
    monkeypatch.setattr(zmod, 'load_zalmoxis_solidus_liquidus_functions', lambda *a, **k: None)

    def fake_adiabat(
        eos_file,
        T_surface,
        P_surface,
        P_cmb,
        n_points,
        solidus_func,
        liquidus_func,
        solid_eos_file,
        liquid_eos_file,
    ):
        P = np.linspace(P_surface, P_cmb, n_points)
        liq = np.asarray(liquidus_func(P), dtype=float)
        T = (T_surface - _FAKE_BINDING_OFFSET) + liq
        if T_surface > ceiling_T:
            T[n_points // 2 :] = np.nan  # EOS table exhausted at depth
        return {
            'P': P,
            'T': T,
            'S_target': float(T_surface),  # monotone proxy for entropy
            'S_profile': np.full(n_points, float(T_surface)),
        }

    monkeypatch.setattr(eos_export, 'compute_entropy_adiabat', fake_adiabat)
    return paleos_liquidus


class TestSolveSuperliquidusAdiabat:
    """Solver logic: it finds the adiabat with the requested superheat."""

    def _cfg(self, delta_T_super=500.0, mass_tot=1.0):
        cfg = MagicMock()
        cfg.planet.delta_T_super = delta_T_super
        cfg.planet.mass_tot = mass_tot
        cfg.interior_struct.core_frac = 0.325
        cfg.interior_struct.core_frac_mode = 'mass'
        cfg.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
        return cfg

    def test_solves_for_requested_superheat(self, monkeypatch):
        """The bisection lands the solve on the requested superheat margin.

        This exercises the scan/bracket/bisection CONTROL FLOW against a
        synthetic adiabat (min superheat = T_surf - 3700 by construction); it
        is not a physics invariant. The real-EOS numerical output is pinned in
        the slow-tier test_superliquidus_adiabat tests.
        """
        _install_fake_solver_deps(monkeypatch)
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        cfg = self._cfg(delta_T_super=500.0)
        res = solve_superliquidus_adiabat(cfg, {'P_cmb': 1.5e11})
        # The solver never under-melts (achieved superheat is at least the
        # requested margin) and lands close to it.
        assert res['achieved_superheat'] >= 500.0 - 1.0
        assert res['achieved_superheat'] == pytest.approx(500.0, abs=30.0)
        # In the synthetic model min superheat = T_surf - 3700, so delta pins
        # the solved surface temperature to ~4200 K.
        assert res['surface_T'] == pytest.approx(4200.0, abs=30.0)
        # Discrimination: a solver that ignored delta and returned the
        # marginally-molten adiabat would give surface_T ~3700 K (superheat ~0);
        # the solved adiabat must also be hotter at depth than at the surface.
        assert res['surface_T'] > 3900.0
        assert res['cmb_T'] > res['surface_T']

    def test_a_mantle_without_own_curves_gets_the_selected_liquidus(self, monkeypatch):
        """Both curves that reach the adiabat follow the liquidus of the Zalmoxis option at every
        pressure, the part below 2.55 GPa included, and the solidus is 0.8 times it. The law of
        Fei et al. (2021) alone gives 151 K at 1 bar."""
        import numpy as np
        import zalmoxis.eos_export as eos_export

        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        liquidus = _install_fake_solver_deps(monkeypatch)
        fake, seen = eos_export.compute_entropy_adiabat, []
        monkeypatch.setattr(
            eos_export, 'compute_entropy_adiabat', lambda **k: seen.append(k) or fake(**k)
        )
        solve_superliquidus_adiabat(self._cfg(), {'P_cmb': 1.5e11})
        P = np.array([1e5, 1e9, 2.5e9, 2.6e9, 25e9, 1.5e11])
        for call in (seen[0], seen[-1]):
            np.testing.assert_allclose(call['liquidus_func'](P), liquidus(P), rtol=1e-12)
            np.testing.assert_allclose(call['solidus_func'](P), 0.8 * liquidus(P), rtol=1e-12)
        assert 6000.0 * (P[0] * 1e-9 / 140.0) ** 0.26 < 200.0 < 1800.0 < liquidus(P)[0]

    def test_unachievable_superheat_clamps_and_warns(self, monkeypatch, caplog):
        """A superheat the synthetic table cannot support clamps to the largest
        achievable superheat, reports it, and emits a WARNING that names the
        requested and the achieved superheat.
        """
        _install_fake_solver_deps(monkeypatch, ceiling_T=4800.0)
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        cfg = self._cfg(delta_T_super=6000.0)  # beyond the synthetic ceiling
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.zalmoxis'):
            res = solve_superliquidus_adiabat(cfg, {'P_cmb': 1.5e11})
        assert res['clamped'] is True
        # The achieved superheat is a concrete value below the unreachable
        # request, and the returned adiabat is the one that achieves it.
        assert 0.0 < res['achieved_superheat'] < 6000.0
        assert res['surface_T'] > 3700.0
        warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        msg = next((m for m in warns if 'not reachable' in m), None)
        assert msg is not None, warns
        assert 'requested superheat of 6000 K' in msg
        assert f'{res["achieved_superheat"]:.0f} K' in msg
        assert 'Lower delta_T_super' in msg

    def test_unreachable_superheat_raises(self, monkeypatch):
        """When even the hottest valid adiabat sits below the liquidus, the
        solve raises instead of clamping to a negative superheat.
        """
        _install_fake_solver_deps(monkeypatch, ceiling_T=3000.0)  # below the 3700 K offset
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        cfg = self._cfg(delta_T_super=500.0)
        with pytest.raises(
            RuntimeError, match='no fully-molten initial condition is reachable'
        ) as exc:
            solve_superliquidus_adiabat(cfg, {'P_cmb': 1.5e11})
        msg = str(exc.value)
        assert 'below the liquidus' in msg
        assert 'GPa' in msg

    def test_reachable_superheat_is_not_clamped(self, monkeypatch, caplog):
        """A reachable superheat is not flagged as clamped and emits no
        unreachable-superheat warning.
        """
        _install_fake_solver_deps(monkeypatch)
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        cfg = self._cfg(delta_T_super=500.0)
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.zalmoxis'):
            res = solve_superliquidus_adiabat(cfg, {'P_cmb': 1.5e11})
        assert res['clamped'] is False
        assert not [r for r in caplog.records if 'not reachable' in r.getMessage()]

    def test_missing_p_cmb_uses_nl20_estimate(self, monkeypatch):
        """When hf_row lacks P_cmb the solve falls back to the
        Noack & Lasbleis (2020) mass-aware estimate, and carries that
        pressure into the result, instead of crashing.
        """
        _install_fake_solver_deps(monkeypatch)
        import proteus.utils.structure_estimate as se
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        seen = {}
        real_nl20 = se.estimate_P_cmb_NL20

        def spy(mass, core_frac, core_frac_mode):
            seen['p'] = real_nl20(mass, core_frac, core_frac_mode)
            return seen['p']

        monkeypatch.setattr(se, 'estimate_P_cmb_NL20', spy)
        cfg = self._cfg(delta_T_super=300.0, mass_tot=5.0)
        res = solve_superliquidus_adiabat(cfg, None)
        assert 'p' in seen  # NL20 was consulted
        assert res['P_cmb'] == pytest.approx(seen['p'])
        # A 5 M_Earth core-mantle pressure is far above the Earth-like 135 GPa.
        assert res['P_cmb'] > 4e11

    def test_nan_p_cmb_uses_nl20_estimate(self, monkeypatch):
        """A NaN ``hf_row['P_cmb']`` also falls back to the NL20 estimate,
        rather than propagating the NaN into the adiabat solve. Pins the
        ``np.isfinite`` check in ``resolve_P_cmb``: a NaN is truthy and
        passes no comparison, so only the finite check catches it.
        """
        import math

        _install_fake_solver_deps(monkeypatch)
        import proteus.utils.structure_estimate as se
        from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

        seen = {}
        real_nl20 = se.estimate_P_cmb_NL20

        def spy(mass, core_frac, core_frac_mode):
            seen['p'] = real_nl20(mass, core_frac, core_frac_mode)
            return seen['p']

        monkeypatch.setattr(se, 'estimate_P_cmb_NL20', spy)
        cfg = self._cfg(delta_T_super=300.0, mass_tot=5.0)
        res = solve_superliquidus_adiabat(cfg, {'P_cmb': math.nan})
        assert 'p' in seen  # NL20 was consulted despite a present P_cmb key
        assert res['P_cmb'] == pytest.approx(seen['p'])
        assert res['P_cmb'] > 4e11


# ----------------------------------------------------------------------
# (3) End-to-end plumbing through load_zalmoxis_configuration
# ----------------------------------------------------------------------


def _make_full_mock_config(
    temperature_mode='liquidus_super',
    delta_T_super=500.0,
    tsurf_init=4000.0,
    tcmb_init=6000.0,
):
    """Build a complete mock Config exercising the Zalmoxis-config builder."""
    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.planet.tsurf_init = tsurf_init
    config.planet.tcmb_init = tcmb_init
    config.planet.tcenter_init = 5000.0
    config.planet.temperature_mode = temperature_mode
    config.planet.delta_T_super = delta_T_super
    config.interior_struct.core_frac = 0.325
    config.interior_struct.core_frac_mode = 'mass'
    config.interior_struct.zalmoxis.core_eos = 'PALEOS:iron'
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS-2phase:MgSiO3'
    config.interior_struct.zalmoxis.mushy_zone_factor = 0.8
    config.interior_struct.zalmoxis.mantle_mass_fraction = 0.0
    config.interior_struct.zalmoxis.num_levels = 100
    config.interior_struct.zalmoxis.solver_tol_outer = 3.0e-3
    config.interior_struct.zalmoxis.solver_tol_inner = 1.0e-4
    config.interior_struct.zalmoxis.solver_max_iter_outer = 100
    config.interior_struct.zalmoxis.solver_max_iter_inner = 100
    config.interior_struct.zalmoxis.use_jax = False
    config.interior_struct.zalmoxis.use_anderson = False
    config.interior_struct.zalmoxis.dry_mantle = True
    config.interior_struct.zalmoxis.outer_solver = 'newton'
    config.interior_struct.zalmoxis.newton_max_iter = 30
    config.interior_struct.zalmoxis.newton_tol = 1.0e-4
    config.interior_struct.zalmoxis.newton_relative_tolerance = 1.0e-9
    config.interior_struct.zalmoxis.newton_absolute_tolerance = 1.0e-10
    config.interior_struct.zalmoxis.global_miscibility = False
    return config


def _make_hf_row(P_cmb=None):
    row = {
        'M_volatiles': 0.0,
        'H_kg_total': 0.0,
        'C_kg_total': 0.0,
        'N_kg_total': 0.0,
        'S_kg_total': 0.0,
        'Si_kg_total': 0.0,
        'Mg_kg_total': 0.0,
        'Fe_kg_total': 0.0,
        'Na_kg_total': 0.0,
    }
    if P_cmb is not None:
        row['P_cmb'] = P_cmb
    return row


def _stub_target_surface_pressure(monkeypatch):
    import proteus.interior_struct.zalmoxis as _mod

    monkeypatch.setattr(_mod, '_get_target_surface_pressure', lambda *a, **kw: 1.0e5)


def _stub_solver(monkeypatch, cmb_T=8765.0):
    """Replace the expensive super-liquidus solve with a fixed result so the
    plumbing tests stay fast unit tests."""
    import proteus.interior_struct.zalmoxis as _mod

    monkeypatch.setattr(
        _mod,
        'solve_superliquidus_adiabat',
        lambda config, hf_row: {
            'surface_T': 4241.0,
            'S_target': 10591.0,
            'cmb_T': cmb_T,
            'achieved_superheat': 500.0,
            'binding_P': 1.2e11,
            'P_cmb': 6.7e11,
        },
    )


class TestLoadZalmoxisConfigurationLiquidusSuper:
    """Integration: liquidus_super flows through load_zalmoxis_configuration."""

    def test_temperature_mode_remapped_for_zalmoxis(self, monkeypatch):
        """PROTEUS liquidus_super -> Zalmoxis adiabatic_from_cmb, with the
        solved CMB temperature plumbed alongside the remap."""
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        config = _make_full_mock_config(temperature_mode='liquidus_super')
        _stub_target_surface_pressure(monkeypatch)
        _stub_solver(monkeypatch, cmb_T=8765.0)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert cp['temperature_mode'] == 'adiabatic_from_cmb', (
            'liquidus_super must collapse to adiabatic_from_cmb on the '
            f'Zalmoxis structure side; got {cp["temperature_mode"]!r}'
        )
        # The cmb_temperature must be the solved anchor, not the raw token or
        # an unset placeholder. A regression that remapped the mode but left
        # cmb_temperature stale would fail this.
        assert cp['cmb_temperature'] == pytest.approx(8765.0)

    def test_cmb_temperature_overrides_tcmb_init(self, monkeypatch):
        """When mode=liquidus_super, cmb_temperature is the solved anchor,
        NOT config.planet.tcmb_init.
        """
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        config = _make_full_mock_config(
            temperature_mode='liquidus_super',
            tcmb_init=6000.0,  # deliberately != the solved anchor
        )
        _stub_target_surface_pressure(monkeypatch)
        _stub_solver(monkeypatch, cmb_T=8765.0)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert cp['cmb_temperature'] == pytest.approx(8765.0)
        # Discrimination: the default tcmb_init must not leak through.
        assert cp['cmb_temperature'] != pytest.approx(6000.0)

    def test_cmb_temperature_unchanged_for_adiabatic_from_cmb(self, monkeypatch):
        """Backward compatibility: adiabatic_from_cmb must still echo
        config.planet.tcmb_init unchanged (the solve is not invoked).
        """
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        config = _make_full_mock_config(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=7199.0,
        )
        _stub_target_surface_pressure(monkeypatch)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert cp['cmb_temperature'] == pytest.approx(7199.0)
        assert cp['temperature_mode'] == 'adiabatic_from_cmb'

    def test_isentropic_unaffected_by_delta_T_super(self, monkeypatch):
        """Setting delta_T_super on a non-liquidus_super run must not change
        anything on the Zalmoxis side. Anti-happy-path: ensures the field
        does not leak into other modes.
        """
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        config = _make_full_mock_config(
            temperature_mode='isentropic',
            delta_T_super=12345.0,  # absurd value to highlight any leak
            tcmb_init=4321.0,
        )
        _stub_target_surface_pressure(monkeypatch)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert cp['temperature_mode'] == 'adiabatic'  # isentropic -> adiabatic
        assert cp['cmb_temperature'] == pytest.approx(4321.0)

    def test_external_source_reuses_anchor_end_to_end(self, monkeypatch):
        """An external temperature source plumbs through the config builder: the
        returned cmb_temperature reuses the last solved anchor and the
        super-liquidus solve is not invoked for this structure build.
        """
        import proteus.interior_struct.zalmoxis as zmod
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        config = _make_full_mock_config(
            temperature_mode='liquidus_super',
            tcmb_init=6000.0,  # deliberately != the solved anchor
        )
        _stub_target_surface_pressure(monkeypatch)
        calls = {'n': 0}

        def counting_solve(config, hf_row):
            calls['n'] += 1
            return {
                'surface_T': 4241.0,
                'S_target': 10591.0,
                'cmb_T': 8765.0,
                'achieved_superheat': 500.0,
                'binding_P': 1.2e11,
                'P_cmb': 6.7e11,
            }

        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', counting_solve)
        # The internal-dispatch IC solve has already recorded the anchor.
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', 8765.0)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', 4241.0)
        monkeypatch.setattr(
            zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(config)
        )

        cp = load_zalmoxis_configuration(
            config,
            _make_hf_row(P_cmb=135e9),
            external_temperature_source=True,
        )
        assert calls['n'] == 0, 'external source must not trigger the super-liquidus solve'
        assert cp['temperature_mode'] == 'adiabatic_from_cmb'
        # The reused anchor, not tcmb_init.
        assert cp['cmb_temperature'] == pytest.approx(8765.0)
        assert cp['cmb_temperature'] != pytest.approx(6000.0)
        assert cp['surface_temperature'] == pytest.approx(4241.0)  # the stored pair

    @pytest.mark.physics_invariant
    def test_surface_temperature_is_the_solved_adiabat_surface(self, monkeypatch):
        """liquidus_super hands Zalmoxis the surface T of the bisected super-liquidus
        adiabat (about 4200 K for a 500 K superheat on the synthetic adiabat), below its
        CMB anchor, from one solve per build, and not tsurf_init."""
        import proteus.interior_struct.zalmoxis as zmod
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        _install_fake_solver_deps(monkeypatch)
        zmod._clear_superliquidus_cache()
        calls = {'n': 0}
        real = zmod._solve_superliquidus_adiabat

        def counting(config, hf_row):
            calls['n'] += 1
            return real(config, hf_row)

        monkeypatch.setattr(zmod, '_solve_superliquidus_adiabat', counting)
        config = _make_full_mock_config(temperature_mode='liquidus_super', tsurf_init=4000.0)
        config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
        _stub_target_surface_pressure(monkeypatch)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=1.5e11))
        assert calls['n'] == 1
        assert cp['surface_temperature'] == pytest.approx(4200.0, abs=30.0)
        # Discrimination: tsurf_init (4000 K) and the marginally molten adiabat (3700 K).
        assert abs(cp['surface_temperature'] - 4000.0) > 100.0
        assert 0.0 < cp['surface_temperature'] < cp['cmb_temperature']

    @pytest.mark.parametrize(
        'mode',
        ['isothermal', 'linear', 'adiabatic', 'accretion', 'isentropic', 'adiabatic_from_cmb'],
    )
    def test_surface_temperature_is_tsurf_init_for_other_modes(self, monkeypatch, mode):
        """Every other mode passes tsurf_init exactly and never runs the super-liquidus solve."""
        import proteus.interior_struct.zalmoxis as zmod
        from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

        def fail_solve(config, hf_row):
            raise AssertionError('super-liquidus solve must not run for ' + mode)

        config = _make_full_mock_config(temperature_mode=mode, tsurf_init=3456.7)
        _stub_target_surface_pressure(monkeypatch)
        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', fail_solve)
        cp = load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert cp['surface_temperature'] == config.planet.tsurf_init
        assert isinstance(cp['surface_temperature'], float)
        assert cp['cmb_temperature'] == config.planet.tcmb_init
        surface_anchored = {'accretion': 'adiabatic', 'isentropic': 'adiabatic'}
        assert cp['temperature_mode'] == surface_anchored.get(mode, mode)

    def _failing_solve(self, monkeypatch):
        import proteus.interior_struct.zalmoxis as zmod
        from proteus.interior_energetics.common import InitialConditionError

        def failing_solve(config, hf_row):
            raise InitialConditionError('no molten adiabat at this P_cmb')

        monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', failing_solve)
        _stub_target_surface_pressure(monkeypatch)
        return zmod

    def test_anchor_failure_without_a_later_re_solve_propagates(self, monkeypatch):
        """Where no later step re-solves the anchor, a failed solve stops the build."""
        from proteus.interior_energetics.common import InitialConditionError

        zmod = self._failing_solve(monkeypatch)
        monkeypatch.setattr(zmod, '_anchor_failure_deferred', lambda config: False)
        config = _make_full_mock_config(temperature_mode='liquidus_super', tsurf_init=3900.0)
        with pytest.raises(InitialConditionError, match='no molten adiabat'):
            zmod.load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))

    @pytest.mark.parametrize(
        ('stored', 'want'),
        [((8765.0, 4241.0), (8765.0, 4241.0)), ((None, None), (6000.0, 3900.0))],
        ids=['last_solved_pair', 'no_pair_config_values'],
    )
    def test_deferred_anchor_failure_falls_back_to_one_pair(self, monkeypatch, stored, want):
        """A deferred failure takes the CMB and surface temperatures of the same earlier
        solve, or tcmb_init and tsurf_init together, never a mix of the two."""
        zmod = self._failing_solve(monkeypatch)
        monkeypatch.setattr(zmod, '_anchor_failure_deferred', lambda config: True)
        config = _make_full_mock_config(
            temperature_mode='liquidus_super', tsurf_init=3900.0, tcmb_init=6000.0
        )
        cmb, surf = stored
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_ANCHOR', cmb)
        monkeypatch.setattr(zmod, '_SUPERLIQ_LAST_SURFACE', surf)
        monkeypatch.setattr(
            zmod, '_SUPERLIQ_LAST_ANCHOR_FOR', zmod._superliq_anchor_for(config)
        )
        cp = zmod.load_zalmoxis_configuration(config, _make_hf_row(P_cmb=135e9))
        assert (cp['cmb_temperature'], cp['surface_temperature']) == pytest.approx(want)


def test_the_stored_pair_follows_the_most_recent_solve(monkeypatch):
    """A fresh solve and a cache hit both store the CMB and surface temperatures they return,
    so a deferred failure afterwards falls back to the pair of the most recent solve."""
    import proteus.interior_struct.zalmoxis as zmod
    from proteus.interior_energetics.common import InitialConditionError

    _install_fake_solver_deps(monkeypatch)
    zmod._clear_superliquidus_cache()
    import zalmoxis.eos_export as eos_export

    adiabats, seen, adiabat = [], [], eos_export.compute_entropy_adiabat
    monkeypatch.setattr(
        eos_export, 'compute_entropy_adiabat', lambda **k: adiabats.append(1) or adiabat(**k)
    )
    configs = {}
    for dT in (500.0, 300.0):  # the synthetic adiabat puts the surface at 3700 K + dT
        configs[dT] = _make_full_mock_config(
            temperature_mode='liquidus_super', delta_T_super=dT
        )
        configs[dT].interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    pairs = {}
    first = None
    for dT in (500.0, 300.0, 500.0):  # the third call is a cache hit
        pairs[dT] = zmod._resolve_zalmoxis_anchor_temperatures(
            configs[dT], {'P_cmb': 1.5e11}, 'liquidus_super'
        )
        seen.append(len(adiabats))
        if first is None:
            first = pairs[dT]
        assert (zmod._SUPERLIQ_LAST_ANCHOR, zmod._SUPERLIQ_LAST_SURFACE) == pytest.approx(
            pairs[dT]
        )
    assert pairs[500.0][1] - pairs[300.0][1] == pytest.approx(200.0, abs=40.0)
    assert 0 < seen[0] < seen[1] == seen[2]  # the third call adds no adiabat
    assert pairs[500.0] == pytest.approx(first)  # the cache hit returns the first solve

    def failing_solve(config, hf_row):
        raise InitialConditionError('no molten adiabat at this P_cmb')

    monkeypatch.setattr(zmod, 'solve_superliquidus_adiabat', failing_solve)
    monkeypatch.setattr(zmod, '_anchor_failure_deferred', lambda config: True)
    got = zmod._resolve_zalmoxis_anchor_temperatures(
        configs[500.0], {'P_cmb': 6.0e11}, 'liquidus_super'
    )
    assert got == pytest.approx(pairs[500.0])
    zmod._clear_superliquidus_cache()
    assert (zmod._SUPERLIQ_LAST_ANCHOR, zmod._SUPERLIQ_LAST_SURFACE) == (None, None)


# ----------------------------------------------------------------------
# Sanity check: paleos_liquidus is the source-of-truth function
# ----------------------------------------------------------------------


class TestPaleosLiquidusSourceOfTruth:
    """Pin the Zalmoxis paleos_liquidus values the IC solve evaluates.

    If Zalmoxis ever changes the Fei+2021 fit, these tests fail loudly and
    the IC mode must be re-validated.
    """

    @pytest.mark.physics_invariant
    @pytest.mark.reference_pinned
    def test_paleos_liquidus_135gpa(self, validation_plot):
        """Pin the Fei+2021 value at 135 GPa: T_liq ~ 5944 K.

        Hand-derivation: 6000 * (135/140)**0.26 = 6000 * 0.99059 ~ 5943.5.
        Tolerance is intentionally tight (1 K) so any drift in the fit
        constants (6000, 0.26, 140 GPa reference) is caught immediately.
        """
        from zalmoxis.melting_curves import paleos_liquidus

        p_case, pin, tol = 135.0, 5943.53, 1.0
        T = float(paleos_liquidus(p_case * 1e9))
        assert T == pytest.approx(pin, abs=tol)
        # Sign guard (positivity, tests/AGENTS.md, Physics modules): liquidus temperature must
        # be positive Kelvin everywhere.
        assert T > 0.0

        # Exponent-error guard: a regression that swapped the 0.26
        # exponent for 0.5 would give 6000 * (135/140)**0.5 ~ 5892 K
        # (50 K below the correct 5944 K); the abs=1.0 tolerance
        # discriminates that even before this scale check fires, but
        # the explicit guard keeps the failure message readable.
        def wrong_law(p_gpa):
            return 6000.0 * (p_gpa / 140.0) ** 0.5

        wrong_exp = wrong_law(p_case)
        assert abs(T - wrong_exp) > 30.0

        def figure():
            import matplotlib.pyplot as plt
            import numpy as np

            p_gpa = np.linspace(10.0, 200.0, 39)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                p_gpa, [float(paleos_liquidus(p * 1e9)) for p in p_gpa], label='paleos_liquidus'
            )
            ax.plot(p_gpa, wrong_law(p_gpa), '--', label='Exponent 0.5')
            ax.plot([p_case], [pin], 's', mfc='none', ms=9, label='5943.53 K')
            ax.plot([p_case], [T], 'o', zorder=3, label='Code at 135 GPa')
            ax.set_xlabel('Pressure [GPa]')
            ax.set_ylabel('Liquidus temperature [K]')
            ax.legend()
            fig.tight_layout()
            return fig

        validation_plot(figure, 'interior_struct_paleos_liquidus')

    @pytest.mark.physics_invariant
    def test_paleos_liquidus_continuous_at_crossover(self):
        """Crossover at 2.5517 GPa: Belonoshko and Fei branches must meet."""
        from zalmoxis.melting_curves import paleos_liquidus

        T_below = float(paleos_liquidus(2.55e9))
        T_above = float(paleos_liquidus(2.56e9))
        # Both branches at the crossover should give ~1972 K (within 5 K).
        assert abs(T_above - T_below) < 5.0
        # Positivity and scale guard: both branches must produce
        # positive Kelvin temperatures in the documented ~1970 K
        # neighbourhood at the crossover. A regression that emitted
        # zero or negative on one side (e.g. branch dispatch error)
        # would fail this even when the difference happens to be small.
        assert T_below > 0.0
        assert T_above > 0.0
        assert 1500.0 < T_below < 2500.0

    @pytest.mark.physics_invariant
    def test_paleos_liquidus_monotonic(self):
        """Liquidus must increase with pressure across the magma-ocean range."""
        from zalmoxis.melting_curves import paleos_liquidus

        Ps = [1e9, 10e9, 50e9, 100e9, 135e9, 200e9, 400e9, 600e9]
        Ts = [float(paleos_liquidus(P)) for P in Ps]
        for i in range(1, len(Ts)):
            assert Ts[i] > Ts[i - 1], (
                f'Liquidus not monotonic at P={Ps[i]:.1e}: '
                f'T(P[i-1])={Ts[i - 1]:.0f} >= T(P[i])={Ts[i]:.0f}'
            )
        # Positivity guard across the full sampled range and minimum
        # scale separation between endpoints. The 1 GPa Belonoshko
        # value is ~1942 K and the 600 GPa Fei value is ~8417 K, so
        # the span must be > 5000 K. A regression that flattened the
        # fit (e.g. clipped exponent to zero) would still pass the
        # monotonicity check above as long as each step is tiny.
        for T in Ts:
            assert T > 0.0
        assert Ts[-1] - Ts[0] > 5000.0
