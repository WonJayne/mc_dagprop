"""Compare serial native execution to the original ordered traversal."""

from itertools import product
from random import Random

import pytest

from mc_dagprop import ms


def check(got: ms.SimulatedEvent, expected: ms.SimulatedEvent) -> None:
    assert (got.underflow, got.overflow) == (expected.underflow, expected.overflow)
    assert got.pmf.total_mass == expected.pmf.total_mass
    assert tuple(got.pmf.values) == tuple(expected.pmf.values)
    assert got.pmf.counts() == expected.pmf.counts()
    assert not got.pmf.stored_weights.flags.writeable


@pytest.mark.parametrize(("low", "high"), tuple(product(ms.UnderflowRule, ms.OverflowRule)))
def test_all_clipping_rules(low: ms.UnderflowRule, high: ms.OverflowRule) -> None:
    rng = Random(84728)
    for iteration in range(80):
        step = rng.choice([1, 7, 1000])
        registry = ms.DelayFamilyRegistry()
        registry.add_pmf(1, ms.DiscretePMF.dense(0, [0, 1, ms.UNIT // 3, 0, ms.UNIT * 2 // 3 - 1, 0], step))
        registry.add_empirical(2, [k * step for k in (0, 2, 10, 33)], [1, 3, 0, 2])
        registry.add_empirical(3, [0, step * 4, step * 7], [0, 1, 2])
        edges: dict[tuple[int, int], ms.Activity] = {}
        incoming: list[tuple[int, list[tuple[int, int]]]] = []
        events: list[ms.Event] = []
        for i in range(9):
            start = rng.randrange(-12, 18) * step
            horizon = rng.randrange(40) * step
            if iteration % 4 == 0 and i == 0:
                # Force preservation of structural endpoints without an actual overflow.
                start = 0
                horizon = ((1 << 63) - 1) // step * step
            events.append(ms.Event(str(i), ms.EventTimestamp.window(start, horizon)))
            sources = {3: [0], 4: [1], 5: [2], 6: [4, 5, 3], 7: [6], 8: [7]}.get(i, [])
            if sources:
                incoming.append((i, []))
                for source in sources:
                    edge = len(edges)
                    edges[source, i] = ms.Activity(edge, rng.randrange(4) * step, rng.randrange(4))
                    incoming[-1][1].append((source, edge))
        model = ms.AnalyticPropagator.from_context(
            ms.PropagationContext(events, edges, incoming),
            registry,
            step_ms=step,
            underflow_rule=low,
            overflow_rule=high,
            reduce_transitive=False,
            use_support_bounds=False,
        )
        reference = model._run_reference()
        for got, expected in zip(model.run(), reference, strict=True):
            check(got, expected)
        for index, result in zip([8, 3, 6], model.run_selected([8, 3, 6]), strict=True):
            check(result, reference[index])


def test_selection_and_callback_lifetime() -> None:
    events = [ms.Event(str(i), ms.EventTimestamp.window(i)) for i in range(3)]
    context = ms.PropagationContext(events, {(2, 0): ms.Activity(0, 3, 0)}, [(0, [(2, 0)])])
    model = ms.AnalyticPropagator.from_context(context, ms.DelayFamilyRegistry(), step_ms=1)
    seen: list[int] = []

    def metric(index: int, event: ms.SimulatedEvent) -> int:
        seen.append(index)
        return event.pmf.values[0]

    assert model.evaluate([0, 2, 0], metric) == (5, 2, 5)
    assert seen == [2, 0]
    assert model.run_selected([]) == ()
    for index in [-1, 3]:
        with pytest.raises(IndexError):
            model.run_selected([index])
    with pytest.raises(TypeError):
        model.run_selected([True])

    def stop(index: int, event: ms.SimulatedEvent) -> None:
        raise RuntimeError("stop evaluation")

    with pytest.raises(RuntimeError, match="stop evaluation"):
        model.evaluate([0], stop)
    saved = model.run_selected([0])[0]
    check(model.run()[0], saved)
    del model
    assert saved.pmf.counts() == [ms.UNIT]


def test_unselected_overflow_is_checked() -> None:
    end = (1 << 63) - 1
    events = [ms.Event(str(i), ms.EventTimestamp.window(end, 0)) for i in range(2)]
    ctx = ms.PropagationContext(events, {(0, 1): ms.Activity(0, 1, 0)}, [(1, [(0, 0)])])
    model = ms.AnalyticPropagator.from_context(ctx, ms.DelayFamilyRegistry(), step_ms=1)
    with pytest.raises(OverflowError):
        model.run_selected([])


def test_shifted_law_crosses_tiles_after_partial_remove() -> None:
    registry = ms.DelayFamilyRegistry()
    # A dense parent loses counts before a long, gapped law. The result
    # crosses several accumulation tiles and the large-selection threshold.
    n = 5000
    parent = ms.DiscretePMF.empirical(range(n), [i % 31 + 1 for i in range(n)], 1)
    registry.add_pmf(1, parent)
    registry.add_empirical(2, range(0, 2000, 27), [1] * len(range(0, 2000, 27)))
    registry.add_empirical(3, range(70), range(1, 71))
    events = [
        ms.Event("source", ms.EventTimestamp.window(-500)),
        ms.Event("partial", ms.EventTimestamp.window(0, 4300)),
        ms.Event("gapped", ms.EventTimestamp.window(0)),
        ms.Event("dense", ms.EventTimestamp.window(0)),
    ]
    graph = ms.PropagationContext(
        events,
        {(i, i + 1): ms.Activity(i, 0, i + 1) for i in range(3)},
        [(i + 1, [(i, i)]) for i in range(3)],
    )
    model = ms.AnalyticPropagator.from_context(
        graph,
        registry,
        step_ms=1,
        underflow_rule=ms.UnderflowRule.REMOVE,
        overflow_rule=ms.OverflowRule.REMOVE,
    )
    results = model.run()
    for got, expected in zip(results, model._run_reference(), strict=True):
        check(got, expected)
    assert results[1].underflow > 0 and results[1].overflow > 0
    assert 0 < results[1].pmf.total_mass == results[2].pmf.total_mass == results[3].pmf.total_mass < ms.UNIT

    # Check a large nontrivial output independently by exact Python arithmetic.
    source = results[2].pmf.counts()
    law = registry.increment_pmf(graph.activities[2, 3], 1).counts()
    raw = [0] * (len(source) + len(law) - 1)
    for shift, weight in enumerate(law):
        for i, value in enumerate(source):
            raw[i + shift] += weight * value
    expected_counts = [value // ms.UNIT for value in raw]
    order = sorted(range(len(raw)), key=lambda i: -(raw[i] % ms.UNIT))
    for tick in order[: results[2].pmf.total_mass - sum(expected_counts)]:
        expected_counts[tick] += 1
    assert results[3].pmf.counts() == expected_counts
