import math
from collections import Counter
from itertools import product

import numpy as np
import pytest

from mc_dagprop import _legacy as legacy
from mc_dagprop import ms
from mc_dagprop.ms import UNIT, DiscretePMF, OverflowRule, UnderflowRule


def event(name: str, lower: int = 0, upper: int = 100_000) -> ms.Event:
    return ms.Event(name, ms.EventTimestamp(lower, upper, lower))


def chain(base: int, start: int = 0, upper: int = 100_000) -> ms.PropagationContext:
    return ms.PropagationContext(
        [event("a", start, start), event("b", start, start + upper), event("c", start, start + upper)],
        {(0, 1): ms.Activity(0, base, 1), (1, 2): ms.Activity(1, base, 1)},
        [(2, [(1, 1)]), (1, [(0, 0)])],
    )


@pytest.mark.parametrize("step", [1, 10, 250, 1000, 6000])
def test_time_and_sampled_laws(step: int) -> None:
    start = (2**53 // step + 1) * step
    context = chain(step, start, ms.HOUR_MS)
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, step], [2, 1])
    analytic = ms.AnalyticPropagator.from_context(context, registry, step_ms=step)
    analytic.validate_equivalence_domain()
    pmf = analytic.run()[2].pmf
    assert tuple(pmf.values) == (start + 2 * step, start + 3 * step, start + 4 * step)
    assert pmf.counts() == DiscretePMF.empirical([0, 1, 2], [4, 4, 1], 1).counts()
    assert pmf.weights.dtype == np.uint64
    with pytest.raises(ValueError):
        pmf.weights.setflags(write=True)
    simulator = ms.MonteCarloPropagator.from_context(context, registry, step_ms=step)
    seeds = [0, UNIT, 1, 1]
    assert simulator.run_many(seeds) == tuple(simulator.run(s) for s in seeds)
    results = simulator.run_many(range(500))
    assert {r.realized[2] for r in results} == set(pmf.values)
    for result in results:
        assert start + sum(result.durations) == result.realized[2]
    with pytest.raises(ValueError):
        simulator.run(-1)


def test_conversion_and_validation() -> None:
    context = legacy.PropagationContext(
        [legacy.Event("a", legacy.EventTimestamp(-0.001, 1.001, 0)), legacy.Event("b", legacy.EventTimestamp(0, 2, 1))],
        {(0, 1): legacy.Activity(0, 0.125, 2)},
        [(1, [(0, 0)])],
    )
    converted = ms.PropagationContext.from_seconds(context)
    assert converted.events[0].timestamp == ms.EventTimestamp(-1, 1001, 0)
    assert converted.activities[(0, 1)].minimal_duration == 125
    with pytest.raises(ValueError):
        ms.from_seconds(0.0001)
    with pytest.raises(TypeError):
        ms.AnalyticPropagator.from_context(context, ms.DelayFamilyRegistry())
    with pytest.raises(ValueError):
        ms.AnalyticPropagator.from_context(converted, ms.DelayFamilyRegistry(), step_ms=1000)
    with pytest.raises(ValueError):
        ms.PropagationContext([event("a"), event("a")], {}, [])
    with pytest.raises(TypeError):
        ms.EventTimestamp(0.5, 1, 1)
    with pytest.raises(ValueError):
        ms.Activity(1, -1, 1)
    with pytest.raises(ValueError):
        ms.EventTimestamp(0, 1, 2)
    with pytest.raises(OverflowError):
        DiscretePMF.delta(2**63 - 1, 1).shift(1)
    with pytest.raises(OverflowError):
        DiscretePMF.delta(-(2**63), 1).convolve(DiscretePMF.delta(-1, 1))
    with pytest.raises(ValueError):
        DiscretePMF.delta(0, 0)
    with pytest.raises(ValueError):
        DiscretePMF([0], [UNIT + 1])
    with pytest.raises(ValueError):
        DiscretePMF([0], [-1])
    with pytest.raises(ValueError):
        DiscretePMF.empirical([0], [0])
    with pytest.raises(ValueError):
        DiscretePMF.delta(0, 1000).maximum(DiscretePMF.delta(0, 1))
    with pytest.raises(ValueError):
        DiscretePMF.delta(0, 1000).convolve(DiscretePMF.delta(0, 1))


def test_checked_propagation_overflow() -> None:
    context = chain(100, 2**63 - 2, 1)
    for engine in [ms.AnalyticPropagator, ms.MonteCarloPropagator]:
        model = engine.from_context(context, ms.DelayFamilyRegistry(), step_ms=1)
        with pytest.raises(OverflowError):
            model.run() if engine is ms.AnalyticPropagator else model.run(0)


def test_one_quantum_and_exact_empirical_input() -> None:
    pmf = DiscretePMF.empirical([1000000000, 0, 0], [1, UNIT - 2, 1], 1)
    assert pmf.counts() == [UNIT - 1, 1]
    assert pmf.maximum(pmf).counts() == [UNIT - 2, 2]
    assert pmf.convolve(pmf).counts() == [UNIT - 2, 2, 0]
    assert pmf.conditional_convolve_sum_le(pmf, 0).counts() == [UNIT]
    assert DiscretePMF.empirical([2, 1], [1, 1], 1).counts() == [UNIT // 2 + 1, UNIT // 2]
    assert DiscretePMF([0], [UNIT - 1]).convolve(DiscretePMF.delta(0)).total_mass == UNIT - 1
    assert DiscretePMF([0], [1]).maximum(DiscretePMF([0], [1])).total_mass == 0


@pytest.mark.parametrize(("low", "high"), tuple(product(UnderflowRule, OverflowRule)))
def test_clipping(low: UnderflowRule, high: OverflowRule) -> None:
    pmf = DiscretePMF([-5, 2, 5, 15], [1, 3, 6, 7], 1)
    result = pmf.clip(0, 10, low, high)
    assert result.underflow == (1 if low is UnderflowRule.REMOVE else 0)
    assert result.overflow == (7 if high is OverflowRule.REMOVE else 0)
    assert result.pmf.total_mass + result.underflow + result.overflow == 17
    assert all(0 <= t <= 10 for t in result.pmf.values)
    empty = DiscretePMF([-1, 11], [3, 4], 1).clip(5, 5, low, high)
    assert tuple(empty.pmf.values) == (5,)
    assert empty.pmf.total_mass + empty.underflow + empty.overflow == 7


def test_zero_mass_chain_and_redistribution() -> None:
    distribution = DiscretePMF([0, 1, 2], [1, 1, 3], 1)
    assert distribution.clip(1, 2, UnderflowRule.REDISTRIBUTE).pmf.counts() == [1, 4]
    model = ms.AnalyticPropagator.from_context(
        chain(10, upper=3), ms.DelayFamilyRegistry(), step_ms=1, overflow_rule=OverflowRule.REMOVE
    )
    with pytest.raises(legacy.EquivalenceDomainError):
        model.validate_equivalence_domain()
    _, b, c = model.run()
    assert b.overflow == UNIT
    assert b.pmf.total_mass == c.pmf.total_mass == c.overflow == 0


def test_exhaustive_merge() -> None:
    context = ms.PropagationContext(
        [event("a"), event("b"), event("c")],
        {(0, 2): ms.Activity(0, 10, 1), (1, 2): ms.Activity(1, 12, 2)},
        [(2, [(0, 0), (1, 1)])],
    )
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, 3, 5], [1, 1, 1])
    registry.add_empirical(2, [0, 1, 2, 3, 4], [1] * 5)
    model = ms.AnalyticPropagator.from_context(context, registry, step_ms=1)
    model.validate_equivalence_domain()
    expected = Counter(max(x, y) for x, y in product([10, 13, 15], range(12, 17)))
    pmf = model.run()[-1].pmf
    assert {t: w for t, w in zip(pmf.values, pmf.counts(), strict=True) if w} == {
        k: v * (UNIT // 15) for k, v in expected.items()
    }


@pytest.mark.parametrize("family", ["exponential", "gamma", "constant"])
def test_projection_preserves_mean(family: str) -> None:
    registry = ms.DelayFamilyRegistry()
    if family == "exponential":
        registry.add_exponential(1, 0.05, 1.0)
    elif family == "gamma":
        registry.add_gamma(1, 1.0, 0.05, 1.0)
    else:
        registry.add_constant(1, 0.05)
    law = registry.increment_pmf(ms.Activity(0, 2000, 1), 1000, quantization="linear")
    mean = sum((t - 2000) * w for t, w in zip(law.values, law.counts(), strict=True)) / UNIT
    assert mean == pytest.approx(100 if family == "constant" else 100 - 2000 / math.expm1(20), abs=1e-8)
    floor = registry.increment_pmf(ms.Activity(0, 2000, 1), 1000)
    assert floor.counts()[0] > UNIT * 0.999
    assert registry.increment_pmf(ms.Activity(0, 0, 1)).total_mass == UNIT
    with pytest.raises(ValueError):
        registry.add_constant(1, 0.1)


def test_one_hour_inclusive_and_no_implicit_cap() -> None:
    assert ms.HOUR_MS == 3_600_000
    assert ms.EventTimestamp.window(-10).latest == 3_599_990
    assert ms.EventTimestamp.window(0, 2 * ms.HOUR_MS).latest == 7_200_000
    context = chain(0, upper=ms.HOUR_MS)
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, ms.HOUR_MS - 1, ms.HOUR_MS], [1, 1, 1])
    analytic = ms.AnalyticPropagator.from_context(context, registry, step_ms=1, overflow_rule=OverflowRule.REMOVE)
    _, first, second = analytic.run()
    assert first.pmf.step_ms == 1
    assert tuple(first.pmf.values) == (0, 3_599_999, 3_600_000)
    assert first.overflow == 0
    assert second.overflow + second.pmf.total_mass == UNIT
    assert abs(second.overflow * 9 - 4 * UNIT) < 27
    assert (
        max(
            r.realized[2]
            for r in ms.MonteCarloPropagator.from_context(context, registry, step_ms=1).run_many(range(100))
        )
        == 7_200_000
    )
