"""Presolve must respect clipped realizations and shared survival."""

from collections import Counter
from itertools import product
from random import Random

import pytest

from mc_dagprop import ms
from mc_dagprop.frontend import EquivalenceDomainError


def graph(bounds: list[tuple[int, int]], edges: list[tuple[int, int, int, int]]) -> ms.PropagationContext:
    events = [ms.Event(str(i), ms.EventTimestamp(lo, hi, lo)) for i, (lo, hi) in enumerate(bounds)]
    activities = {}
    incoming: dict[int, list[tuple[int, int]]] = {}
    for idx, (u, v, d, k) in enumerate(edges):
        activities[u, v] = ms.Activity(idx, d, k)
        incoming.setdefault(v, []).append((u, idx))
    return ms.PropagationContext(events, activities, incoming.items())


def registry() -> ms.DelayFamilyRegistry:
    law = ms.DelayFamilyRegistry()
    law.add_empirical(1, [0, 10, 20], [1, 1, 1])
    return law


def masses(result: ms.SimulatedEvent) -> dict[int, int]:
    return {t: w for t, w in zip(result.pmf.values, result.pmf.counts(), strict=True) if w}


def test_redundancy_resolved_before_diamond_policy_and_does_not_change_mc() -> None:
    ctx = graph([(0, 100)] * 4, [(0, 1, 0, 1), (1, 2, 10, 0), (1, 3, 20, 0), (2, 3, 10, 0)])
    reg = registry()
    mc = ms.MonteCarloPropagator.from_context(ctx, reg, step_ms=1)
    before = mc.run_many(range(20))
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    assert model.presolve_report == ms.PresolveReport((2,), ())
    model.validate_equivalence_domain()
    assert masses(model.run()[3]) == dict.fromkeys([20, 30, 40], ms.UNIT // 3)
    assert ctx.precedence_list[-1] == (3, ((1, 2), (2, 3)))
    assert before == ms.MonteCarloPropagator.from_context(ctx, reg, step_ms=1).run_many(range(20))
    with pytest.raises(ms.StochasticDiamondError):
        ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1, reduce_transitive=False)


@pytest.mark.parametrize(("lo", "hi"), [(0, 10), (10, 20), (10, 10), (1, 9), (0, 20)])
def test_remove_shared_mass_exactly_once_and_keep_intermediate_and_final_losses(lo: int, hi: int) -> None:
    # Enumerate all 3x5 equally likely draws, respecting removal at each node.
    ctx = graph([(0, 100), (lo, hi), (5, 25), (13, 24)], [(0, 1, 0, 1), (1, 2, 4, 2), (1, 3, 8, 0), (2, 3, 4, 0)])
    reg = registry()
    reg.add_empirical(2, [0, 1, 2, 3, 4], [1] * 5)
    model = ms.AnalyticPropagator.from_context(
        ctx, reg, step_ms=1, overflow_rule=ms.OverflowRule.REMOVE, underflow_rule=ms.UnderflowRule.REMOVE
    )
    assert model.presolve_report.removed_activities == (2,)
    counts = [Counter() for _ in range(4)]
    for first, extra in product([0, 10, 20], range(5)):
        b = first + 4 + extra
        c = max(b + 4, first + 8)
        for i, t in enumerate([0, first, b, c]):
            ts = ctx.events[i].timestamp
            if t < ts.earliest:
                counts[i]["under"] += 1
                break
            if t > ts.latest:
                counts[i]["over"] += 1
                break
            counts[i][t] += 1
    remaining = ms.UNIT
    for actual, expected in zip(model.run(), counts, strict=True):
        assert actual.underflow == expected.pop("under", 0) * (ms.UNIT // 15)
        assert actual.overflow == expected.pop("over", 0) * (ms.UNIT // 15)
        assert masses(actual) == {t: w * (ms.UNIT // 15) for t, w in expected.items()}
        remaining -= actual.underflow + actual.overflow
        assert remaining == actual.pmf.total_mass


def test_binding_upper_cap_breaks_path_dominance() -> None:
    ctx = graph([(0, 100), (0, 3), (0, 100)], [(0, 1, 10, 0), (1, 2, 1, 0), (0, 2, 8, 0)])
    capped = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
    assert capped.presolve_report.removed_activities == (1,)  # Cap makes the indirect input dominated.
    assert masses(capped.run()[-1]) == {8: ms.UNIT}
    removed = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REMOVE)
    assert removed.presolve_report.removed_activities == (2,)
    assert removed.run()[-1].pmf.total_mass == 0
    conditioned = ms.AnalyticPropagator.from_context(
        ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REDISTRIBUTE
    )
    assert conditioned.presolve_report.removed_activities == (1,)
    assert masses(conditioned.run()[-1]) == {8: ms.UNIT}
    assert masses(conditioned.run()[-1]) == {8: ms.UNIT}


def test_stochastic_shortcut_is_retained_and_minimum_is_positive_support() -> None:
    ctx = graph([(0, 100)] * 3, [(0, 1, 1, 2), (1, 2, 4, 0), (0, 2, 8, 1)])
    reg = registry()
    reg.add_empirical(2, [0, 5, 6], [0, 1, 2])
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    assert not model.presolve_report.removed_activities
    assert 28 in masses(model.run()[2])
    ctx = graph([(0, 100)] * 3, [(0, 1, 1, 2), (1, 2, 4, 0), (0, 2, 10, 0)])
    assert ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1).presolve_report.removed_activities == (2,)


def test_multiple_diamonds_warn_once_and_report_original_indices() -> None:
    ctx = graph(
        [(0, 100)] * 6,
        [(5, 1, 1, 1), (1, 2, 1, 0), (1, 0, 1, 0), (0, 3, 1, 0), (2, 3, 1, 0), (2, 4, 2, 0), (0, 4, 1, 0)],
    )
    with pytest.warns(ms.StochasticDiamondWarning, match="2 merge") as seen:
        model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, allow_stochastic_diamonds=True)
    assert len(seen) == 1
    assert {d.target for d in model.presolve_report.diamonds} == {3, 4}
    with pytest.raises(TypeError):
        ms.AnalyticPropagator.from_context(
            ctx, registry(), step_ms=1, allow_stochastic_diamonds=1
        )  # pyright: ignore[reportArgumentType]


def test_all_removed_arcs_have_a_final_witness_on_random_dags() -> None:
    rng = Random(732)
    for _ in range(60):
        nodes = list(range(10))
        rng.shuffle(nodes)
        edges = [
            (s, t, rng.randrange(20), 0) for i, s in enumerate(nodes) for t in nodes[i + 1 :] if rng.random() < 0.45
        ]
        rng.shuffle(edges)
        ctx = graph([(0, 1000)] * 10, edges)
        model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, use_support_bounds=False)
        removed = set(model.presolve_report.removed_activities)
        for edge, (src, dst, lag, _) in enumerate(edges):
            longest = {src: 0}
            for v in nodes:
                for idx, (a, b, d, _) in enumerate(edges):
                    if idx != edge and idx not in removed and a == v and a in longest:
                        longest[b] = max(longest.get(b, 0), longest[a] + d)
            assert (edge in removed) == (longest.get(dst, -1) >= lag)


def test_nonbinding_redistribution_and_tied_witness_do_not_block_reduction() -> None:
    ctx = graph([(0, 100)] * 3, [(2, 0, 10, 0), (2, 1, 4, 0), (1, 0, 6, 0)])
    model = ms.AnalyticPropagator.from_context(
        ctx,
        registry(),
        step_ms=1,
        overflow_rule=ms.OverflowRule.REDISTRIBUTE,
        underflow_rule=ms.UnderflowRule.REDISTRIBUTE,
    )
    assert model.presolve_report.removed_activities == (0,)
    assert masses(model.run()[0]) == {10: ms.UNIT}


def test_structural_zero_mass_support_does_not_trigger_a_diamond() -> None:
    ctx = graph([(0, 100)] * 5, [(0, 1, 1, 2), (1, 2, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (3, 4, 0, 0)])
    reg = registry()
    reg.add_empirical(2, [0, 5, 6], [0, 1, 0])
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    assert model.presolve_report.diamonds == ()
    assert masses(model.run()[-1]) == {6: ms.UNIT}


def test_removed_deterministic_copy_does_not_hide_a_residual_diamond() -> None:
    ctx = graph([(0, 100)] * 5, [(0, 1, 1, 1), (1, 2, 2, 1), (1, 3, 3, 1), (1, 4, 1, 0), (2, 4, 4, 0), (3, 4, 5, 0)])
    with pytest.raises(ms.StochasticDiamondError) as exc:
        ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
    assert exc.value.report.removed_activities == (3,)
    assert exc.value.report.diamonds == (ms.StochasticDiamond(4, 0, (2, 3)),)


def test_release_and_cap_absorb_shared_time_but_validation_still_checks_original_bounds() -> None:
    for window, result in [((20, 40), {20: ms.UNIT}), ((0, 0), dict.fromkeys([0, 10, 20], ms.UNIT // 3))]:
        ctx = graph(
            [(0, 40), (0, 40), window, (0, 40), (0, 40)],
            [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (3, 4, 0, 0)],
        )
        model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
        assert model.presolve_report.absorbed_events == (2,)
        assert masses(model.run()[-1]) == result
        with pytest.raises(ms.StochasticDiamondError):
            ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, use_support_bounds=False)
        with pytest.raises(EquivalenceDomainError, match="binding bounds"):
            model.validate_equivalence_domain()


def test_absorption_clears_time_before_a_non_dominated_merge() -> None:
    ctx = graph(
        [(0, 50), (0, 50), (20, 50), (0, 50), (0, 50)],
        [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 10, 0), (2, 4, 0, 0), (3, 4, 0, 0)],
    )
    model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
    assert model.presolve_report.absorbed_events == (2,)
    assert model.presolve_report.removed_activities == ()
    assert masses(model.run()[-1]) == {20: 2 * (ms.UNIT // 3), 30: ms.UNIT // 3}


@pytest.mark.parametrize("window", [(10, 20), (0, 10), (1, 9)])
def test_dominated_branch_still_controls_survival(window: tuple[int, int]) -> None:
    ctx = graph([(0, 100), window, (0, 100), (0, 100)], [(0, 1, 0, 1), (0, 2, 30, 0), (1, 3, 0, 0), (2, 3, 0, 0)])
    model = ms.AnalyticPropagator.from_context(
        ctx, registry(), step_ms=1, underflow_rule=ms.UnderflowRule.REMOVE, overflow_rule=ms.OverflowRule.REMOVE
    )
    assert model.presolve_report.dominated_activities == (2,)
    assert not model.presolve_report.removed_activities
    first, final = model.run()[1::2]
    assert first.pmf.total_mass == (0 if window == (1, 9) else 2 * (ms.UNIT // 3))
    assert final.pmf.total_mass == first.pmf.total_mass
    assert final.underflow == final.overflow == 0


def test_dead_deterministic_branch_is_not_full_mass() -> None:
    ctx = graph([(0, 100), (0, 1), (0, 100), (0, 100)], [(0, 1, 2, 0), (0, 2, 30, 0), (1, 3, 0, 0), (2, 3, 0, 0)])
    model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REMOVE)
    assert model.run()[-1].pmf.total_mass == 0


def test_shared_removal_survives_time_reset_and_dominance() -> None:
    ctx = graph(
        [(0, 100), (0, 10), (20, 100), (30, 100), (0, 100)],
        [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (3, 4, 0, 0)],
    )
    with pytest.raises(ms.StochasticDiamondError) as exc:
        ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REMOVE)
    report = exc.value.report
    assert report.diamonds == (ms.StochasticDiamond(4, 0, (2, 3)),)
    assert report.absorbed_events == (2, 3)
    assert report.dominated_activities == (3,)
    assert report.removed_activities == ()


def test_dominated_survival_can_depend_on_the_winning_time() -> None:
    # The left arm survives only when X <= 10. The right arm arrives at X + 30.
    # Multiplication would give positive mass at 50 even though that draw died.
    ctx = graph(
        [(0, 100), (0, 100), (0, 10), (0, 100), (0, 100)],
        [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 30, 0), (2, 4, 0, 0), (3, 4, 0, 0)],
    )
    with pytest.raises(ms.StochasticDiamondError) as exc:
        _ = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REMOVE)
    assert exc.value.report.dominated_activities == (3,)
    assert exc.value.report.removed_activities == ()
    assert exc.value.report.diamonds == (ms.StochasticDiamond(4, 0, (2, 3)),)


def test_constant_output_with_variable_removal_keeps_dependency() -> None:
    ctx = graph(
        [(0, 100), (0, 100), (0, 100), (0, 100), (10, 10)],
        [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (3, 4, 0, 0)],
    )
    with pytest.raises(ms.StochasticDiamondError):
        ms.AnalyticPropagator.from_context(
            ctx, registry(), step_ms=1, underflow_rule=ms.UnderflowRule.REMOVE, overflow_rule=ms.OverflowRule.REMOVE
        )
    model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
    assert masses(model.run()[-1]) == {10: ms.UNIT}


def test_zero_endpoints_and_equality_in_support_dominance() -> None:
    ctx = graph([(0, 100)] * 4, [(0, 1, 0, 0), (0, 2, 20, 0), (1, 3, 0, 1), (2, 3, 0, 0)])
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 10, 20, 21], [0, 1, 1, 0])
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    assert model.presolve_report.removed_activities == model.presolve_report.dominated_activities == (2,)
    assert masses(model.run()[-1]) == {20: ms.UNIT}
    with pytest.raises(TypeError):
        ms.AnalyticPropagator.from_context(
            ctx, reg, step_ms=1, use_support_bounds=1
        )  # pyright: ignore[reportArgumentType]


def test_redistribution_does_not_use_the_release_as_a_dominance_witness() -> None:
    ctx = graph([(0, 100)] * 3 + [(15, 100)], [(0, 1, 0, 1), (0, 2, 10, 0), (1, 3, 0, 0), (2, 3, 0, 0)])
    model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, underflow_rule=ms.UnderflowRule.REDISTRIBUTE)
    assert not model.presolve_report.removed_activities
    assert masses(model.run()[-1]) == {20: ms.UNIT}


@pytest.mark.parametrize("under", [ms.UnderflowRule.TRUNCATE, ms.UnderflowRule.REMOVE])
@pytest.mark.parametrize("over", [ms.OverflowRule.TRUNCATE, ms.OverflowRule.REMOVE])
def test_strict_support_certificates_against_joint_enumeration(under: ms.UnderflowRule, over: ms.OverflowRule) -> None:
    # UNIT is divisible by 15, so every joint realization has an exact integer count.
    rng = Random(3251)
    reg = registry()
    reg.add_empirical(2, [0, 2, 4, 6, 8], [1] * 5)
    accepted = 0
    for case in range(120):
        bounds = [(0, 100)]
        for _ in range(6):
            a, b = rng.randrange(31), rng.randrange(40)
            bounds.append((min(a, b), max(a, b)))
        edges = [(0, 1, 0, 1), (1, 2, 0, 0), (1, 3, 1, 0), (2, 4, 0, 2), (3, 5, 2, 0), (4, 6, 0, 0), (5, 6, 0, 0)]
        if case % 3 == 1:
            # Keep the common prefix and the losing branch alive. Only the
            # other arm and the target can lose mass.
            bounds[1] = bounds[3] = bounds[5] = (0, 100)
            edges[3] = (2, 4, 25, 2)
        elif case % 3 == 2:
            edges[2] = (0, 3, 1, 0)  # Independent survival control.
        if rng.randrange(2):
            edges.append((1, 6, rng.randrange(12), 0))
        ctx = graph(bounds, edges)
        try:
            model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1, underflow_rule=under, overflow_rule=over)
        except ms.StochasticDiamondError:
            continue
        accepted += 1
        expected: list[Counter[int | str]] = [Counter() for _ in bounds]
        for x, y in product([0, 10, 20], range(0, 10, 2)):
            times: dict[int, int] = {0: 0}
            expected[0][0] += 1
            for t in range(1, len(bounds)):
                preds = [(s, d, k) for s, v, d, k in edges if v == t]
                if any(s not in times for s, _, _ in preds):
                    continue
                raw = max(times[s] + d + (0, x, y)[k] for s, d, k in preds)
                lo, hi = bounds[t]
                if raw < lo and under is ms.UnderflowRule.REMOVE:
                    expected[t]["low"] += 1
                elif raw > hi and over is ms.OverflowRule.REMOVE:
                    expected[t]["high"] += 1
                else:
                    times[t] = min(hi, max(lo, raw))
                    expected[t][times[t]] += 1
        for result, counts in zip(model.run(), expected, strict=True):
            assert result.underflow == counts.pop("low", 0) * (ms.UNIT // 15)
            assert result.overflow == counts.pop("high", 0) * (ms.UNIT // 15)
            assert masses(result) == {t: w * (ms.UNIT // 15) for t, w in counts.items()}
    assert accepted > 10


def test_release_absorbs_an_arm_only_with_lower_truncation() -> None:
    ctx = graph([(0, 50)] * 3 + [(15, 50)], [(0, 1, 10, 0), (0, 2, 0, 1), (1, 3, 0, 0), (2, 3, 0, 0)])
    model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
    assert model.presolve_report.removed_activities == (2,)
    assert masses(model.run()[-1]) == {15: 2 * (ms.UNIT // 3), 20: ms.UNIT // 3}
    removal = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, underflow_rule=ms.UnderflowRule.REMOVE)
    assert not removal.presolve_report.removed_activities
    assert removal.run()[-1].underflow == 2 * (ms.UNIT // 3)


@pytest.mark.parametrize("reduce_transitive", [False, True])
@pytest.mark.parametrize("use_support_bounds", [False, True])
def test_transitive_witness_cannot_hide_zero_endpoint_overflow(
    reduce_transitive: bool, use_support_bounds: bool
) -> None:
    limit = (1 << 63) - 1
    # Both paths have a guaranteed lag of 5. The direct law also stores
    # a zero at lag 12, beyond the signed time range after shifting.
    ctx = graph([(limit - 10, limit)] * 3, [(0, 1, 5, 0), (1, 2, 0, 0), (0, 2, 5, 1)])
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 7], [1, 0])
    model = ms.AnalyticPropagator.from_context(
        ctx,
        reg,
        step_ms=1,
        overflow_rule=ms.OverflowRule.REMOVE,
        reduce_transitive=reduce_transitive,
        use_support_bounds=use_support_bounds,
    )
    assert 2 not in model.presolve_report.removed_activities
    with pytest.raises(OverflowError):
        model.run()
    with pytest.raises(OverflowError):
        model._run_reference()


@pytest.mark.parametrize(("weighted", "support"), [(True, False), (False, True), (True, True)])
def test_preserve_ancestors_of_checked_additions_only(weighted: bool, support: bool) -> None:
    limit = (1 << 63) - 1
    # The zero at time 12 is safe locally. It reaches the final checked
    # addition through a shift. An independent redundant edge remains safe.
    ctx = graph(
        [(0, 20)] * 4 + [(limit - 20, limit)] + [(0, 20)] * 2,
        [
            (0, 1, 5, 0),
            (1, 2, 0, 0),
            (0, 2, 5, 1),
            (2, 3, 1, 0),
            (3, 4, limit - 6, 0),
            (0, 5, 5, 0),
            (5, 6, 0, 0),
            (0, 6, 4, 0),
        ],
    )
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 7], [1, 0])
    model = ms.AnalyticPropagator.from_context(
        ctx,
        reg,
        step_ms=1,
        overflow_rule=ms.OverflowRule.REMOVE,
        reduce_transitive=weighted,
        use_support_bounds=support,
    )
    assert model.presolve_report.removed_activities == (7,)
    with pytest.raises(OverflowError):
        model.run_selected([6])
    with pytest.raises(OverflowError):
        model._run_reference()


def test_ties_keep_a_witness_and_do_not_hide_checked_overflow() -> None:
    limit = (1 << 63) - 1
    ctx = graph([(limit, limit)] * 3, [(0, 2, 0, 0), (1, 2, 0, 1)])
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 1], [1, 0])
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    assert model.presolve_report.dominated_activities == (1,)
    assert not model.presolve_report.removed_activities
    with pytest.raises(OverflowError):
        _ = model.run()
    tied = graph([(0, 10)] * 4, [(0, 3, 10, 0), (1, 3, 10, 0), (2, 3, 10, 0)])
    model = ms.AnalyticPropagator.from_context(tied, reg, step_ms=1)
    assert model.presolve_report.removed_activities == (1, 2)
    assert masses(model.run()[-1]) == {10: ms.UNIT}
