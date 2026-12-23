"""Compare native operations with independently enumerated joint outcomes."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, pairwise, repeat
from random import Random

import pytest

from mc_dagprop import ms
from mc_dagprop.ms import EquivalenceDomainError


def test_wide_native_products_against_exact_joint_enumeration() -> None:
    rng = Random(77218)
    for _ in range(150):

        def histogram() -> ms.DiscretePMF:
            length = rng.randrange(1, 14)
            origin = rng.randrange(-6, 7)
            mass = rng.choice([0, 1, ms.UNIT - 1, ms.UNIT, rng.randrange(ms.UNIT)])
            cuts = sorted([0, mass] + [rng.randrange(mass + 1) for _ in range(length - 1)])
            return ms.DiscretePMF.dense(origin, [b - a for a, b in pairwise(cuts)], 1)

        x, y = histogram(), histogram()
        for result, merge in [(x.convolve(y), False), (x.maximum(y), True)]:
            raw = defaultdict(int)
            for i, a in zip(x.values, x.counts(), strict=True):
                for j, b in zip(y.values, y.counts(), strict=True):
                    raw[max(i, j) if merge else i + j] += a * b
            target = round_ratio(sum(raw.values()), ms.UNIT)
            expected = {k: n // ms.UNIT for k, n in raw.items()}
            ordered = sorted(raw, key=lambda t: (-(raw[t] % ms.UNIT), t))
            for k in ordered[: target - sum(expected.values())]:
                expected[k] += 1
            assert result.total_mass == target == sum(result.counts())
            assert all(expected.get(k, 0) == w for k, w in zip(result.values, result.counts(), strict=True))
            assert set(raw) <= set(result.values)


def round_ratio(n: int, d: int) -> int:
    q, r = divmod(n, d)
    return q + int(2 * r > d)


def test_full_hour_dense_distribution_and_shared_shifts() -> None:
    width = ms.HOUR_MS + 1
    count, remainder = divmod(ms.UNIT, width)
    law = ms.DiscretePMF.dense(0, chain(repeat(count + 1, remainder), repeat(count, width - remainder)), 1)
    registry = ms.DelayFamilyRegistry()
    registry.add_pmf(1, law)
    context = ms.PropagationContext(
        [ms.Event("a", ms.EventTimestamp.window(0)), ms.Event("b", ms.EventTimestamp.window(50))],
        {(0, 1): ms.Activity(0, 50, 1)},
        [(1, [(0, 0)])],
    )
    model = ms.AnalyticPropagator.from_context(context, registry, step_ms=1)
    result = model.run()[1].pmf
    assert isinstance(result.values, range)
    assert result.values[0] == 50 and result.values[-1] == ms.HOUR_MS + 50
    assert result.weights is law.weights
    assert result.weights.nbytes == 28_800_008
    assert result.total_mass == ms.UNIT
    clipped = result.clip(51, ms.HOUR_MS + 49, ms.UnderflowRule.REMOVE, ms.OverflowRule.REMOVE)
    assert clipped.underflow == int(law.weights[0])
    assert clipped.overflow == int(law.weights[-1])
    assert clipped.underflow + clipped.overflow + clipped.pmf.total_mass == ms.UNIT


def test_native_sampling_repeated_laws_sparse_and_dense() -> None:
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, 200], [1, 3])
    registry.add_pmf(2, ms.DiscretePMF.dense(0, [0, ms.UNIT], 1))
    ctx = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(4)],
        {(0, 1): ms.Activity(0, 1, 1), (0, 2): ms.Activity(1, 1, 1), (1, 3): ms.Activity(2, 1, 2)},
        [(1, [(0, 0)]), (2, [(0, 1)]), (3, [(1, 2)])],
    )
    mc = ms.MonteCarloPropagator.from_context(ctx, registry, step_ms=1)
    seeds = list(range(3000))
    samples = mc.run_many(seeds)
    assert {r.durations[2] for r in samples} == {2}
    assert sum(r.durations[0] == 201 for r in samples) / len(samples) == pytest.approx(0.75, abs=0.04)
    assert any(r.durations[0] != r.durations[1] for r in samples)
    with ThreadPoolExecutor(4) as pool:
        assert tuple(pool.map(mc.run, seeds[:100])) == samples[:100]
    with pytest.raises(ValueError):
        registry.add_pmf(3, ms.DiscretePMF([0], [1]))
    with pytest.raises(ValueError):
        registry.increment_pmf(ms.Activity(0, 1000, 2))
    with pytest.raises(ValueError):
        ms.DiscretePMF.dense(0, [-1])


def test_causes_follow_last_equal_predecessor_and_release() -> None:
    context = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(t)) for i, t in enumerate([0, 0, 10, 21])],
        {(0, 2): ms.Activity(0, 10, 0), (1, 2): ms.Activity(1, 10, 0), (2, 3): ms.Activity(2, 10, 0)},
        [(2, [(0, 0), (1, 1)]), (3, [(2, 2)])],
    )
    mc = ms.MonteCarloPropagator.from_context(context, ms.DelayFamilyRegistry(), step_ms=1)
    assert mc.node_count() == 4
    assert mc.activity_count() == 3
    assert mc.run(0).cause_event == (-1, -1, 1, -1)


def test_explicit_shared_ancestry_check() -> None:
    context = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(5)],
        {edge: ms.Activity(i, 1, int(i == 0)) for i, edge in enumerate([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)])},
        [(1, [(0, 0)]), (2, [(1, 1)]), (3, [(1, 2)]), (4, [(2, 3), (3, 4)])],
    )
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, 1], [1, 1])
    with pytest.raises(ms.StochasticDiamondError) as exc:
        ms.AnalyticPropagator.from_context(context, registry, step_ms=1)
    assert exc.value.report.diamonds == (ms.StochasticDiamond(4, 0, (2, 3)),)
    with pytest.warns(ms.StochasticDiamondWarning, match="event 4"):
        model = ms.AnalyticPropagator.from_context(context, registry, step_ms=1, allow_stochastic_diamonds=True)
    with pytest.raises(EquivalenceDomainError, match="shared stochastic ancestry"):
        model.validate_equivalence_domain()
