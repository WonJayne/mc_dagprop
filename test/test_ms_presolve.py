"""Presolve must respect clipped realizations and shared survival."""

from collections import Counter
from itertools import product
from random import Random

import pytest

from mc_dagprop import ms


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
    assert not capped.presolve_report.removed_activities
    assert masses(capped.run()[-1]) == {8: ms.UNIT}
    removed = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REMOVE)
    assert removed.presolve_report.removed_activities == (2,)
    assert removed.run()[-1].pmf.total_mass == 0
    conditioned = ms.AnalyticPropagator.from_context(
        ctx, registry(), step_ms=1, overflow_rule=ms.OverflowRule.REDISTRIBUTE
    )
    assert not conditioned.presolve_report.removed_activities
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
        ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1, allow_stochastic_diamonds=1)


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
        model = ms.AnalyticPropagator.from_context(ctx, registry(), step_ms=1)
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
