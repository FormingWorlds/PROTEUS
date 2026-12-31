"""Tests for the giant-impact accretion config section.

This file targets _accretion.py (Accretion, Morrigan, AccretionDummy
parameters) and the ``[accretion]`` block of the reference configuration.
It exercises the module-selection contract, the conditional validators
that only bind when their backend is selected, the embryo-mass and
selector guards, and the impactor delivery budgets.

See testing standards in docs/How-to/testing.md and
docs/Explanations/test_framework.md for required structure, speed, and
physics validity.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_accretion_defaults_leave_the_module_disabled():
    """An unconfigured accretion section is inert and delivers nothing.

    The default must be off, because every existing config predates this
    section and must keep running unchanged. The discriminating check is
    that module resolves to the None singleton rather than the string
    'none': the main-loop dispatch tests identity against None, so a
    surviving 'none' string would silently select a non-existent backend.
    """
    from proteus.config._accretion import Accretion

    a = Accretion()

    assert a.module is None
    assert a.module != 'none'
    assert a.delivers_volatiles is False

    # Every impactor budget starts empty, so a bare accretion section
    # cannot move the volatile inventory even once impacts are enabled.
    for element in ('H', 'C', 'N', 'S', 'O'):
        assert getattr(a, f'impactor_{element}_ppmw') == pytest.approx(0.0)

    # Sub-configs exist even when unused, so downstream attribute access
    # never needs a None check before reading a backend parameter.
    assert a.timeline.timeline_path is None
    assert a.morrigan.selector == 'match_config'

    # The analytical backend's own defaults are a runnable timeline, so a
    # user who selects it without tuning anything still gets impacts.
    assert a.dummy.num_impacts >= 1
    assert a.dummy.mass_accreted > 0.0


@pytest.mark.unit
def test_module_validator_admits_only_registered_backends():
    """Module selection accepts the three backends and rejects anything else.

    'kimura' and 'formation_model' are the names this model was known by
    before, so they are the realistic typo cases and must fail loudly
    rather than fall through to a silent no-op.
    """
    from proteus.config._accretion import Accretion, AccretionTimeline

    assert Accretion(module='morrigan').module == 'morrigan'
    assert Accretion(module='dummy').module == 'dummy'
    assert (
        Accretion(module='timeline', timeline=AccretionTimeline(timeline_path='x.csv')).module
        == 'timeline'
    )
    assert Accretion(module='none').module is None

    for bad in ('kimura', 'formation_model', 'Morrigan', ''):
        with pytest.raises(ValueError):
            Accretion(module=bad)


@pytest.mark.unit
def test_timeline_backend_requires_a_timeline_path():
    """The file-replay backend cannot run without a timeline to replay.

    Selecting it with no path is a configuration error, not a quiet no-op,
    because the user asked for impacts and would otherwise get a run with
    none. The edge case in the other direction matters just as much: the
    same missing path must be accepted while the module is off, or every
    existing config would start failing validation.
    """
    from proteus.config._accretion import Accretion, AccretionTimeline

    with pytest.raises(ValueError, match='timeline_path'):
        Accretion(module='timeline')

    supplied = Accretion(
        module='timeline', timeline=AccretionTimeline(timeline_path='/tmp/t.csv')
    )
    assert supplied.timeline.timeline_path == '/tmp/t.csv'

    # The analytical backend derives its own timeline, so it must NOT be
    # caught by the same requirement.
    assert Accretion(module='dummy').timeline.timeline_path is None

    # Inert while the backend is unselected, including the explicit
    # 'none' sentinel that the reference TOML ships.
    assert Accretion(module='none').timeline.timeline_path is None
    assert Accretion().timeline.timeline_path is None


@pytest.mark.unit
def test_embryo_mass_list_must_match_the_embryo_count():
    """A per-embryo mass list is only meaningful at the declared length.

    A short or long list would silently truncate or pad the system, which
    changes the dynamics without any diagnostic. Lengths are checked
    against num_planets, an empty list is the documented "all equal"
    case, and non-positive masses are rejected because an embryo of zero
    or negative mass has no physical radius.
    """
    from proteus.config._accretion import Accretion, Morrigan

    # Empty list is the equal-mass case and stays legal.
    assert Accretion(module='morrigan', morrigan=Morrigan(num_planets=4)).morrigan.masses == []

    # Exact-length list is accepted and preserved in order.
    exact = Morrigan(num_planets=3, masses=[0.4, 1.2, 0.8])
    assert Accretion(module='morrigan', morrigan=exact).morrigan.masses == [0.4, 1.2, 0.8]

    # Too short and too long both fail, so the guard is not one-sided.
    for bad_masses in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0]):
        with pytest.raises(ValueError, match='num_planets'):
            Accretion(module='morrigan', morrigan=Morrigan(num_planets=3, masses=bad_masses))

    # Zero and negative embryo masses are unphysical.
    for bad_mass in (0.0, -1.0):
        with pytest.raises(ValueError, match='must be > 0'):
            Accretion(
                module='morrigan', morrigan=Morrigan(num_planets=2, masses=[1.0, bad_mass])
            )

    # The whole check is inert while the backend is unselected.
    off = Accretion(module='none', morrigan=Morrigan(num_planets=3, masses=[1.0]))
    assert off.morrigan.masses == [1.0]


@pytest.mark.unit
def test_targeted_selectors_require_a_selector_value():
    """Selectors that aim at a target need that target supplied.

    'semimajoraxis' and 'id' are meaningless without a value, so they must
    raise. 'mass' and 'match_config' derive their target from the run
    itself and must not, which is the discriminating half: a validator
    that demanded a value unconditionally would break the default
    configuration.
    """
    from proteus.config._accretion import Accretion, Morrigan

    for targeted in ('semimajoraxis', 'id'):
        with pytest.raises(ValueError, match='selector_value'):
            Accretion(module='morrigan', morrigan=Morrigan(selector=targeted))

    import numpy as np

    for targeted, value in (
        ('semimajoraxis', 1.0),
        ('semimajoraxis', np.float64(1.0)),
        ('semimajoraxis', '1.0'),
        ('id', 3),
        ('id', np.int64(3)),
        ('id', '3'),
        ('id', 0),
        ('id', 0.0),
    ):
        cfg = Accretion(
            module='morrigan', morrigan=Morrigan(selector=targeted, selector_value=value)
        )
        if targeted == 'id':
            assert cfg.morrigan.selector_value == int(float(value))
            if isinstance(value, float) or (isinstance(value, str) and '.' in value):
                assert isinstance(cfg.morrigan.selector_value, float)
            else:
                assert isinstance(cfg.morrigan.selector_value, int)
        else:
            assert cfg.morrigan.selector_value == float(value)
            assert isinstance(cfg.morrigan.selector_value, float)

    # Field converter parses numeric strings to numbers directly on Morrigan
    m_id = Morrigan(selector='id', selector_value='3')
    assert m_id.selector_value == 3
    assert isinstance(m_id.selector_value, int)

    m_id_np = Morrigan(selector='id', selector_value=np.int64(3))
    assert m_id_np.selector_value == 3
    assert isinstance(m_id_np.selector_value, int)

    m_sma = Morrigan(selector='semimajoraxis', selector_value='1.5')
    assert m_sma.selector_value == pytest.approx(1.5, rel=1e-15)
    assert isinstance(m_sma.selector_value, float)

    # In-place assignment after construction runs converter
    m_id.selector_value = '7'
    assert m_id.selector_value == 7
    assert isinstance(m_id.selector_value, int)

    for bad_id in (
        -1,
        np.int64(-1),
        1.9,
        float('nan'),
        'earth',
        10**400,
        True,
        False,
        np.True_,
    ):
        with pytest.raises(ValueError, match='selector_value'):
            Accretion(
                module='morrigan', morrigan=Morrigan(selector='id', selector_value=bad_id)
            )

    for bad_sma in (
        0.0,
        -0.5,
        1e300,
        float('nan'),
        float('inf'),
        'earth',
        10**400,
        True,
        False,
        np.True_,
    ):
        with pytest.raises(ValueError, match='selector_value'):
            Accretion(
                module='morrigan',
                morrigan=Morrigan(selector='semimajoraxis', selector_value=bad_sma),
            )

    for untargeted in ('mass', 'match_config'):
        cfg = Accretion(module='morrigan', morrigan=Morrigan(selector=untargeted))
        assert cfg.morrigan.selector == untargeted
        assert cfg.morrigan.selector_value is None

    with pytest.raises(ValueError):
        Morrigan(selector='instellation')


@pytest.mark.unit
def test_impactor_composition_drives_the_delivery_flag():
    """The delivery flag follows the content mode, then the ppmw budgets.

    The flag decides whether the impact handler touches the element
    inventory at all. Dry impactors never deliver, whatever the ppmw fields
    say; the planet-matching mode always can; the ppmw mode responds to
    each element independently, since a flag wired to only one element
    would look correct in any test that set hydrogen.
    """
    from proteus.config._accretion import Accretion

    # The default is a dry impactor with delivery off.
    assert Accretion().impactor_volatiles == 'dry'
    assert Accretion().delivers_volatiles is False

    # Nonzero ppmw budgets under modes other than 'ppmw' are contradictory
    # and rejected at configuration load rather than silently ignored.
    with pytest.raises(ValueError, match='ppmw'):
        Accretion(impactor_H_ppmw=250.0)
    with pytest.raises(ValueError, match='ppmw'):
        Accretion(impactor_volatiles='match_planet', impactor_S_ppmw=10.0)

    # Planet-matching impactors always carry the planet's composition.
    assert Accretion(impactor_volatiles='match_planet').delivers_volatiles is True

    for element in ('H', 'C', 'N', 'S', 'O'):
        cfg = Accretion(impactor_volatiles='ppmw', **{f'impactor_{element}_ppmw': 250.0})
        assert cfg.delivers_volatiles is True, f'{element} budget ignored'
        assert getattr(cfg, f'impactor_{element}_ppmw') == pytest.approx(250.0)

    # In ppmw mode a zero budget is the documented dry-impactor case and
    # must not switch delivery on; an unregistered mode is rejected.
    assert Accretion(impactor_volatiles='ppmw').delivers_volatiles is False
    with pytest.raises(ValueError):
        Accretion(impactor_volatiles='wet')

    # Negative budgets would remove volatiles at an impact, which is the
    # escape module's job, not delivery's.
    with pytest.raises(ValueError):
        Accretion(impactor_C_ppmw=-1.0)


@pytest.mark.unit
def test_atmloss_config_bounds_and_module_selection_bind_at_load():
    """The impact atmosphere-loss options are validated at construction.

    The loss fraction only means anything on [0, 1]: partitioning a negative
    or beyond-total loss over the atmosphere is undefined, so both must be
    rejected when the config is built, not discovered mid-run at the first
    impact. The module selector accepts only the registered choices and the
    'none' string resolves to the None singleton, which is what the runtime
    dispatch tests identity against.
    """
    from proteus.config._accretion import Accretion

    # Defaults: loss disabled, fraction zero.
    a = Accretion()
    assert a.atmloss_module is None
    assert a.atmloss_module != 'none'
    assert a.atmloss_frac == pytest.approx(0.0)

    # The registered module and the full open interval load cleanly.
    assert Accretion(atmloss_module='constant', atmloss_frac=0.35).atmloss_frac == (
        pytest.approx(0.35)
    )
    # Both boundary values are legal: no loss, and complete stripping.
    assert Accretion(atmloss_frac=0.0).atmloss_frac == pytest.approx(0.0)
    assert Accretion(atmloss_frac=1.0).atmloss_frac == pytest.approx(1.0)

    # Out-of-bounds fractions are rejected at load.
    with pytest.raises(ValueError):
        Accretion(atmloss_frac=1.5)
    with pytest.raises(ValueError):
        Accretion(atmloss_frac=-0.1)

    # Both registered loss modules load; the zephyrus module needs no
    # fraction because the law computes one per impact.
    assert Accretion(atmloss_module='zephyrus').atmloss_module == 'zephyrus'
    # Unregistered loss modules are rejected at load; the paper's author
    # name is the realistic typo for the law's module.
    with pytest.raises(ValueError):
        Accretion(atmloss_module='kegerreis')

    # The default law matches the schema default; both registered laws load
    # cleanly, while unregistered laws are rejected at load.
    assert Accretion().atmloss_law == 'roche2026'
    assert Accretion(atmloss_law='kegerreis2020').atmloss_law == 'kegerreis2020'
    with pytest.raises(ValueError):
        Accretion(atmloss_law='kegerreis')
    with pytest.raises(ValueError):
        Accretion(atmloss_law='roche2025')
    with pytest.raises(ValueError):
        Accretion(atmloss_law='')


@pytest.mark.unit
def test_reference_config_declares_the_accretion_section():
    """The shipped reference config parses and agrees with the schema.

    A key present in the TOML but absent from the schema is a silent
    orphan: the user sets it, nothing happens, nothing warns. This checks
    the section is orphan-free and that the documented values in the file
    match the attrs defaults, so the two layers cannot drift apart.
    """
    import tomllib

    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object
    from proteus.config._accretion import Accretion, Morrigan
    from proteus.config.orphans import find_key_problems

    all_options = PROTEUS_ROOT / 'input' / 'all_options.toml'
    with open(all_options, 'rb') as f:
        raw = tomllib.load(f)

    assert 'accretion' in raw
    orphans, mistyped = find_key_problems(raw)
    accretion_orphans = [k for k in orphans if k.startswith('accretion')]
    accretion_mistyped = [k for k in mistyped if k.startswith('accretion')]
    assert accretion_orphans == [], (
        f'{accretion_orphans} are set in the reference config but absent from the '
        'schema, so a user copying the file gets settings that do nothing'
    )
    assert accretion_mistyped == [], (
        f'{accretion_mistyped} are shaped in the file the way the schema does not '
        'expect, so the value the run uses is not the one the file states'
    )

    # The reference file ships the section disabled.
    cfg = read_config_object(all_options)
    assert cfg.accretion.module is None
    assert cfg.accretion.delivers_volatiles is False

    # Documented values match the schema defaults, in both directions:
    # editing one layer without the other now fails here.
    defaults = Accretion()
    for element in ('H', 'C', 'N', 'S', 'O'):
        key = f'impactor_{element}_ppmw'
        assert raw['accretion'][key] == pytest.approx(getattr(defaults, key))

    morrigan_defaults = Morrigan()
    for key in ('seed', 'num_planets', 'selector'):
        assert raw['accretion']['morrigan'][key] == getattr(morrigan_defaults, key)
    for key in ('inner_edge', 'spacing', 'density', 'impact_angle', 'evolution_time'):
        assert raw['accretion']['morrigan'][key] == pytest.approx(
            getattr(morrigan_defaults, key)
        )


def _compat_instance(
    accretion_module,
    interior_module,
    temperature_mode='liquidus_super',
    vapourise=False,
    struct_module='dummy',
):
    """Duck-typed config instance the compatibility validators read."""
    from types import SimpleNamespace

    return SimpleNamespace(
        accretion=SimpleNamespace(module=accretion_module),
        interior_energetics=SimpleNamespace(module=interior_module),
        interior_struct=SimpleNamespace(module=struct_module),
        outgas=SimpleNamespace(vapourise=vapourise),
        planet=SimpleNamespace(temperature_mode=temperature_mode),
    )


@pytest.mark.unit
def test_accretion_on_spider_is_refused_at_config_load():
    """An accretion run on the SPIDER interior is rejected before it starts.

    A giant impact re-melts the mantle and SPIDER has no validated re-melt
    path, so the combination must fail at configuration load rather than many
    hours into a run at the first impact. The supported interiors are accepted,
    and a run without accretion is never blocked on this ground.
    """
    from proteus.config._config import check_accretion_interior_compatibility

    # The unsupported combination is refused, and the message names the fix.
    with pytest.raises(ValueError, match='SPIDER has no supported re-melt path'):
        check_accretion_interior_compatibility(
            _compat_instance('morrigan', 'spider'), None, None
        )
    with pytest.raises(ValueError, match='spider'):
        check_accretion_interior_compatibility(_compat_instance('dummy', 'spider'), None, None)

    # The supported interiors pass, and so does any run without accretion.
    for interior in ('aragog', 'dummy'):
        check_accretion_interior_compatibility(
            _compat_instance('morrigan', interior), None, None
        )
    # No accretion: SPIDER is fine, the check does not fire.
    check_accretion_interior_compatibility(_compat_instance(None, 'spider'), None, None)


@pytest.mark.unit
def test_accretion_with_spider_interior_struct_is_refused_at_config_load():
    """Accretion combined with interior_struct.module == 'spider' is rejected at config load."""
    from proteus.config._config import check_accretion_interior_compatibility

    for module in ('morrigan', 'dummy', 'timeline'):
        with pytest.raises(
            ValueError,
            match="interior_struct.module = 'spider': SPIDER structure solve does not support",
        ) as exc_info:
            check_accretion_interior_compatibility(
                _compat_instance(module, 'aragog', struct_module='spider'), None, None
            )
        msg = str(exc_info.value)
        assert (
            f"accretion.module = '{module}' cannot run with interior_struct.module = 'spider'"
            in msg
        )
        assert (
            'SPIDER structure solve does not support non-thermal solves during giant impacts.'
            in msg
        )

    # When accretion is disabled, interior_struct spider is admitted.
    check_accretion_interior_compatibility(
        _compat_instance(None, 'aragog', struct_module='spider'), None, None
    )


@pytest.mark.unit
def test_accretion_on_the_boundary_interior_is_refused_at_config_load():
    """An accretion run on the boundary interior is rejected before it starts.

    That interior does not pass its state to the time-stepper, so the step is
    never shortened to land on a scheduled impact and every impact would be
    applied late by however far the controller happened to step. The refusal
    names the offending interior so the message is actionable, and it does not
    reach for the reason the SPIDER refusal gives, which is a different defect.
    """
    from proteus.config._config import check_accretion_interior_compatibility

    for module in ('morrigan', 'dummy', 'timeline'):
        with pytest.raises(ValueError, match='land on a scheduled impact'):
            check_accretion_interior_compatibility(
                _compat_instance(module, 'boundary'), None, None
            )

    # Discrimination: the two refusals give different reasons, so a check that
    # collapsed them into one message would pass the assertion above and fail here.
    with pytest.raises(ValueError, match='boundary'):
        check_accretion_interior_compatibility(
            _compat_instance('morrigan', 'boundary'), None, None
        )
    with pytest.raises(ValueError) as spider_err:
        check_accretion_interior_compatibility(
            _compat_instance('morrigan', 'spider'), None, None
        )
    assert 'land on a scheduled impact' not in str(spider_err.value)

    # The boundary interior is only refused when accretion is actually on.
    check_accretion_interior_compatibility(_compat_instance(None, 'boundary'), None, None)


@pytest.mark.unit
def test_accretion_with_rock_vapour_is_refused_at_config_load():
    """An accretion run that also vapourises rock is rejected before it starts.

    Rock vapour puts rock-forming mass into the atmosphere that the
    whole-planet mass deliberately does not track, while an impact sizes the
    atmosphere it strips and the volatiles it delivers from budgets that are
    tracked. The two accountings are not reconciled, so the pairing must fail
    at configuration load rather than produce a mass budget neither model owns.
    Each feature on its own is unaffected.
    """
    from proteus.config._config import check_accretion_vapourise_compatibility

    # The unreconciled pairing is refused, whichever accretion module drives it.
    for module in ('morrigan', 'dummy', 'timeline'):
        with pytest.raises(ValueError, match='outgas.vapourise'):
            check_accretion_vapourise_compatibility(
                _compat_instance(module, 'aragog', vapourise=True), None, None
            )

    # Either feature alone passes, and so does a run using neither.
    check_accretion_vapourise_compatibility(
        _compat_instance('morrigan', 'aragog', vapourise=False), None, None
    )
    check_accretion_vapourise_compatibility(
        _compat_instance(None, 'aragog', vapourise=True), None, None
    )
    check_accretion_vapourise_compatibility(
        _compat_instance(None, 'aragog', vapourise=False), None, None
    )


def test_embryo_spacing_is_bounded_on_both_sides():
    """Embryo spacing is refused at zero and above the sanity ceiling.

    Spacing is measured in mutual Hill radii, so it must be strictly
    positive, and a value large enough to be an order-of-magnitude
    mistake is refused at configuration load rather than after the
    dynamical run has started.

    The ceiling is a typo guard, not the physical limit. The layout
    condition's pole sits where ``spacing * ((M1+M2)/(3 M*))**(1/3)``
    reaches 2, so it moves with the embryo masses and with the cube root
    of the stellar mass; for a compact system around a low-mass host it
    drops below this ceiling. The test pins that scaling rather than
    asserting the ceiling is universally conservative, because it is not.
    """
    from proteus.config._accretion import Morrigan

    # The documented working range and the inclusive ceiling are accepted.
    for value in (0.5, 10.0, 30.0, 50.0):
        assert Morrigan(spacing=value).spacing == pytest.approx(value)

    # Just past the ceiling, and an order-of-magnitude typo, are refused.
    for value in (50.000001, 1e3):
        with pytest.raises(ValueError):
            Morrigan(spacing=value)

    # Non-positive spacing has no geometric meaning and is refused.
    for value in (0.0, -10.0):
        with pytest.raises(ValueError):
            Morrigan(spacing=value)

    # The pole the dynamical model enforces, for reference. Around a
    # solar-mass star the ceiling does sit below it, and the pole moves
    # outward as the embryos get lighter.
    m_earth, m_sun = 5.972e24, 1.988e30

    def pole(mass_earth, stellar_mass_sun):
        """Spacing at which the layout condition's denominator vanishes."""
        return 2.0 / ((2 * mass_earth * m_earth) / (3 * stellar_mass_sun * m_sun)) ** (1 / 3)

    assert pole(10.0, 1.0) == pytest.approx(73.6, rel=1e-2)
    assert pole(10.0, 1.0) > 50.0
    assert pole(10.0, 1.0) < pole(1.0, 1.0)

    # The pole scales with stellar mass M_star^(1/3); for low-mass hosts
    # (0.1 M_sun), the singularity occurs below 50 where the dynamical
    # model rejects the layout directly.
    assert pole(10.0, 0.1) == pytest.approx(34.2, rel=1e-2)
    assert pole(10.0, 0.1) < 50.0
    # The scaling itself: an eighth of the stellar mass halves the pole.
    assert pole(10.0, 0.125) == pytest.approx(0.5 * pole(10.0, 1.0), rel=1e-9)


@pytest.mark.unit
def test_a_timeline_path_aimed_at_the_analytical_module_is_refused():
    """A path under the analytical module names a file it will never read.

    The file-driven module was renamed, so a configuration written before that
    names the analytical module and hands it a timeline path. Loading it would
    silently run a generated timeline at default settings instead of replaying
    the user's file: the run would succeed and model a different history than
    the one asked for, which is worse than failing. It fails instead, naming
    where the path belongs now.
    """
    from proteus.config._accretion import Accretion, AccretionDummy

    with pytest.raises(ValueError, match='accretion.timeline.timeline_path'):
        Accretion(module='dummy', dummy=AccretionDummy(timeline_path='impacts.csv'))

    # It is refused whatever the module is set to, since the path is meaningless
    # under this block in every case.
    with pytest.raises(ValueError, match='timeline_path'):
        Accretion(module='none', dummy=AccretionDummy(timeline_path='impacts.csv'))

    # The analytical module without a path is the ordinary case and loads.
    assert Accretion(module='dummy').dummy.timeline_path is None


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_impactor_volatile_budgets_cannot_exceed_the_impactor_mass():
    """A volatile budget above the impactor's own mass is refused at load.

    The budgets are fractions of the impactor mass and the rock the impact adds
    to the interior anchor is the remainder, so a total at or above 1e6 ppmw
    makes that remainder zero or negative and the collision removes rock from
    the planet. Whole-planet mass stays self-consistent across that, because
    the anchor and the volatile budgets are both updated, so no runtime
    conservation check can see it and the refusal has to happen here.
    """
    from proteus.config._accretion import Accretion

    # Boundary: just under the impactor mass is physically extreme but valid,
    # and must still load, so the guard cannot be a blanket ceiling on ppmw.
    ok = Accretion(impactor_volatiles='ppmw', impactor_H_ppmw=999_999.0)
    assert ok.delivers_volatiles is True
    assert ok.impactor_H_ppmw == pytest.approx(999_999.0)

    # Exactly the impactor mass leaves no rock at all.
    with pytest.raises(ValueError, match='no rock'):
        Accretion(impactor_volatiles='ppmw', impactor_H_ppmw=1.0e6)

    # Validation enforces the sum of all volatile budgets, catching combinations
    # exceeding 1e6 ppmw where individual element budgets are valid in isolation.
    for element in ('H', 'C', 'N', 'S', 'O'):
        alone = Accretion(impactor_volatiles='ppmw', **{f'impactor_{element}_ppmw': 3.0e5})
        assert getattr(alone, f'impactor_{element}_ppmw') == pytest.approx(3.0e5)
    with pytest.raises(ValueError, match='no rock'):
        Accretion(
            impactor_volatiles='ppmw',
            impactor_H_ppmw=3.0e5,
            impactor_C_ppmw=3.0e5,
            impactor_N_ppmw=3.0e5,
            impactor_S_ppmw=3.0e5,
            impactor_O_ppmw=3.0e5,
        )

    # The bound applies only where the budgets are read. Under a mode that
    # ignores them the existing mode check owns the refusal, and its message
    # names the mode rather than the rock, so the two guards stay distinct.
    with pytest.raises(ValueError, match='ppmw budgets are read only'):
        Accretion(impactor_volatiles='match_planet', impactor_H_ppmw=3.0e5)


@pytest.mark.unit
def test_morrigan_eccentricity_init_bounds():
    """Initial eccentricity must be in [0, 1)."""
    from proteus.config._accretion import Accretion, Morrigan

    # Physical bound orbits in [0, 1) are accepted.
    for valid_e in (0.0, 0.01, 0.5, 0.99):
        cfg = Accretion(module='morrigan', morrigan=Morrigan(eccentricity_init=valid_e))
        assert cfg.morrigan.eccentricity_init == pytest.approx(valid_e)

    # Parabolic (1.0), hyperbolic (>1.0), and negative eccentricities are rejected.
    for invalid_e in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match='eccentricity_init'):
            Accretion(module='morrigan', morrigan=Morrigan(eccentricity_init=invalid_e))


@pytest.mark.unit
def test_morrigan_impact_angle_bounds():
    """Impact angle must be in [0, 90] degrees per Morrigan convention."""
    from proteus.config._accretion import Accretion, Morrigan

    # Angles in [0, 90] degrees are accepted.
    for valid_angle in (0.0, 30.0, 45.0, 90.0):
        cfg = Accretion(module='morrigan', morrigan=Morrigan(impact_angle=valid_angle))
        assert cfg.morrigan.impact_angle == pytest.approx(valid_angle)

    # Angles outside [0, 90] degrees are rejected.
    for invalid_angle in (-5.0, 90.1, 120.0):
        with pytest.raises(ValueError, match='impact_angle'):
            Accretion(module='morrigan', morrigan=Morrigan(impact_angle=invalid_angle))


@pytest.mark.unit
def test_morrigan_declarative_bounds_and_selector_value_behaviour():
    """Morrigan config validates eccentricity_init and impact_angle bounds on both edges."""
    from proteus.config._accretion import Accretion, Morrigan

    # Both edges of both bounds accepted: [0, 1) and [0, 90]
    cfg_edges = Accretion(
        module='morrigan',
        morrigan=Morrigan(eccentricity_init=0.0, impact_angle=90.0, selector_value=1.5),
    )
    assert cfg_edges.morrigan.eccentricity_init == pytest.approx(0.0)
    assert cfg_edges.morrigan.impact_angle == pytest.approx(90.0)
    assert cfg_edges.morrigan.selector_value == pytest.approx(1.5)

    cfg_edges_lower = Accretion(
        module='morrigan',
        morrigan=Morrigan(impact_angle=0.0),
    )
    assert cfg_edges_lower.morrigan.impact_angle == pytest.approx(0.0)

    cfg_none = Accretion(module='morrigan', morrigan=Morrigan(selector_value=None))
    assert cfg_none.morrigan.selector_value is None

    # Invalid boundary values rejected on both sides
    for bad_e in (-0.01, 1.0):
        with pytest.raises(ValueError, match='eccentricity_init'):
            Accretion(module='morrigan', morrigan=Morrigan(eccentricity_init=bad_e))

    for bad_angle in (-0.01, -1.0, 90.01):
        with pytest.raises(ValueError, match='impact_angle'):
            Accretion(module='morrigan', morrigan=Morrigan(impact_angle=bad_angle))


@pytest.mark.unit
def test_morrigan_rendered_config_reference_contains_constraint_text():
    """Rendered accretion config reference page contains the Morrigan constraint row."""
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    page = repo_root / 'docs' / 'Reference' / 'config' / 'accretion.md'
    assert page.exists()
    content = page.read_text()
    expected = (
        'For Morrigan, supply one mass per embryo in `masses` or leave the list empty to use '
        '`mass_equal` for all embryos. The loader rejects zero and negative entries. '
        'A selector by semi-major axis or planet id also needs a valid selector value.'
    )
    assert expected in content


@pytest.mark.unit
@pytest.mark.parametrize('toml_name', ['all_options.toml', 'cmb_regression_singleimpact.toml'])
def test_shipped_configs_load_selector_value_none_as_unset(toml_name):
    """The TOML sentinel "none" for selector_value means unset.

    Both shipped files write selector_value = "none". It must load as the
    None singleton, not the string 'none': a surviving string would make a
    targeted selector fail on a value the user never meant to set.
    """
    import tomllib

    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    path = PROTEUS_ROOT / 'input' / toml_name
    with open(path, 'rb') as f:
        raw = tomllib.load(f)
    assert raw['accretion']['morrigan']['selector_value'] == 'none'
    if raw['outgas']['module'] == 'atmodeller':
        pytest.importorskip('atmodeller')  # loading the file imports the outgas module

    cfg = read_config_object(path)
    assert cfg.accretion.morrigan.selector_value is None
    assert cfg.accretion.morrigan.selector in ('match_config', 'mass')


@pytest.mark.unit
def test_selector_value_none_sentinel_is_case_insensitive_and_refused_when_targeted():
    """Every spelling of the sentinel means unset, and a targeted selector
    then refuses with the 'must be set' message, not a type complaint."""
    from proteus.config._accretion import Accretion, Morrigan

    for spelling in ('none', 'None', 'NONE', ' none '):
        assert Morrigan(selector_value=spelling).selector_value is None
        for targeted in ('semimajoraxis', 'id'):
            with pytest.raises(ValueError, match='must be set'):
                Accretion(
                    module='morrigan',
                    morrigan=Morrigan(selector=targeted, selector_value=spelling),
                )
    # A non-numeric string that is not the sentinel stays a string and is refused.
    assert Morrigan(selector_value='earth').selector_value == 'earth'
    with pytest.raises(ValueError, match='non-negative integer'):
        Accretion(module='morrigan', morrigan=Morrigan(selector='id', selector_value='earth'))


@pytest.mark.unit
@pytest.mark.parametrize(
    ('raw', 'expected', 'kind'),
    [
        (3, 3, int),
        ('np_int64', 3, int),
        (2**53 + 1, 2**53 + 1, int),  # exact above float precision
        (2.5, 2.5, float),
        ('np_float64', 2.5, float),
        ('7', 7, int),
        (' 7 ', 7, int),
        (str(2**53 + 1), 2**53 + 1, int),
        ('3.0', 3.0, float),
        ('1e3', 1000.0, float),
        ('earth', 'earth', str),
        ('inf', 'inf', str),  # not finite: kept for the validator to refuse
        ('nan', 'nan', str),
        ('none', None, type(None)),
        (' NONE ', None, type(None)),
        (None, None, type(None)),
        (True, True, bool),
    ],
)
def test_selector_value_converter_contract(raw, expected, kind):
    """Integers stay exact, other reals become float, numeric strings parse the
    same way, any other string is kept, and 'none' in any case means unset."""
    import numpy as np

    from proteus.config._accretion import Morrigan

    raw = {'np_int64': np.int64(3), 'np_float64': np.float64(2.5)}.get(raw, raw)
    value = Morrigan(selector_value=raw).selector_value
    assert type(value) is kind
    if kind is float:
        assert value == pytest.approx(expected, rel=0)
    else:
        assert value == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ('accretion', 'core_bc', 'stratified', 'refused'),
    [
        ('morrigan', 'core_module', True, True),
        ('timeline', 'core_module', True, True),
        (None, 'core_module', True, False),
        ('morrigan', 'core_module', False, False),
        ('morrigan', 'energy_balance', True, False),
    ],
)
def test_accretion_with_a_stratified_core_is_refused_at_config_load(
    accretion, core_bc, stratified, refused
):
    """An impact books the core lift from the full-core heat content, which a stratified
    core_module core does not evolve, so accretion with core stratification is refused;
    either alone, or stratification on another core boundary, passes."""
    from types import SimpleNamespace

    from proteus.config._config import check_accretion_core_stratification_compatibility

    instance = SimpleNamespace(
        accretion=SimpleNamespace(module=accretion),
        interior_energetics=SimpleNamespace(
            module='aragog',
            aragog=SimpleNamespace(
                core_bc=core_bc, core_module=SimpleNamespace(stratification=stratified)
            ),
        ),
    )
    if refused:
        with pytest.raises(ValueError, match='stratification = true'):
            check_accretion_core_stratification_compatibility(instance, None, None)
    else:
        assert check_accretion_core_stratification_compatibility(instance, None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize('stratification', [True, False])
def test_a_stratified_core_with_accretion_is_refused_when_the_config_is_built(stratification):
    """Building a configuration with accretion and a stratified core_module core runs the
    guard and fails; the same configuration without stratification builds."""
    import attrs
    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'all_options.toml')
    aragog = cfg.interior_energetics.aragog
    core = attrs.evolve(aragog.core_module, stratification=stratification)
    interior = attrs.evolve(
        cfg.interior_energetics,
        module='aragog',
        aragog=attrs.evolve(aragog, core_bc='core_module', core_module=core),
    )
    accretion = attrs.evolve(cfg.accretion, module='dummy')
    if stratification:
        with pytest.raises(ValueError, match='stratification = true'):
            attrs.evolve(cfg, interior_energetics=interior, accretion=accretion)
    else:
        built = attrs.evolve(cfg, interior_energetics=interior, accretion=accretion)
        assert built.interior_energetics.aragog.core_bc == 'core_module'
        assert built.accretion.module == 'dummy'
