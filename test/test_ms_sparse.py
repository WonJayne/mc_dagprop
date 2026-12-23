"""Compare sparse products and analytical compaction to exact joint counts."""

from collections import defaultdict
from itertools import pairwise, product
from random import Random

import numpy as np
import pytest

from mc_dagprop import ms
from mc_dagprop.monte_carlo._core import _ms_sparse_product


def positive(pmf: ms.DiscretePMF) -> dict[int, int]:
    return {t: w for t, w in zip(pmf.values, pmf.counts(), strict=True) if w}


def test_sparse_products_match_independent_integer_enumeration() -> None:
    rng = Random(24907)

    def law(dense: bool) -> ms.DiscretePMF:
        n = rng.randrange(1, 15)
        total = rng.choice([0, 1, ms.UNIT, ms.UNIT - 1, rng.randrange(ms.UNIT)])
        breaks = sorted([0, total] + [rng.randrange(total + 1) for _ in range(n - 1)])
        times = range(-3, n - 3) if dense else sorted(rng.sample(range(-32, 40), n))
        return ms.DiscretePMF(times, [b - a for a, b in pairwise(breaks)], 1)

    for iteration in range(250):
        x, y = law(iteration % 3 == 0), law(iteration % 3 == 1)
        for maximum in (False, True):
            products: dict[int, int] = defaultdict(int)
            for a, p in zip(x.values, x.counts(), strict=True):
                for b, q in zip(y.values, y.counts(), strict=True):
                    products[max(a, b) if maximum else a + b] += p * q
            target = (sum(products.values()) + ms.UNIT // 2) // ms.UNIT
            expected = {t: v // ms.UNIT for t, v in products.items()}
            order = sorted(products, key=lambda t: (-(products[t] % ms.UNIT), t))
            for t in order[: target - sum(expected.values())]:
                expected[t] += 1
            direct = x.maximum(y) if maximum else x.convolve(y)
            assert set(direct.values) == (set(x.values) | set(y.values) if maximum else set(products))
            for a, b in [(x, y), (y, x)]:
                compact = a._maximum(b, True) if maximum else a._convolve(b, True)
                assert compact.total_mass == direct.total_mass == target
                assert positive(compact) == positive(direct) == {t: w for t, w in expected.items() if w}


def packed() -> ms.DiscretePMF:
    sparse = ms.DiscretePMF.empirical([0, 100, 200], [1, 1, 1], 1)
    return sparse._convolve(sparse, True)


@pytest.mark.parametrize(("under", "over"), tuple(product(ms.UnderflowRule, ms.OverflowRule)))
def test_packed_clipping_in_gaps_and_on_atoms(under: ms.UnderflowRule, over: ms.OverflowRule) -> None:
    pmf = packed()
    times = pmf.values
    assert isinstance(times, memoryview) and times.readonly
    times.release()
    assert tuple(pmf.values) == (0, 100, 200, 300, 400)
    assert tuple(pmf.shift(-500).values) == (-500, -400, -300, -200, -100)
    for lo, hi in [(50, 350), (200, 200), (120, 150), (-20, 0), (400, 450)]:
        result = pmf.clip(lo, hi, under, over)
        # Reconstruct the same distribution on a dense grid including all missing ticks.
        counts = [positive(pmf).get(t, 0) for t in range(401)]
        reference = ms.DiscretePMF.dense(0, counts, 1).clip(lo, hi, under, over)
        assert positive(result.pmf) == positive(reference.pmf)
        assert (result.underflow, result.overflow) == (reference.underflow, reference.overflow)
        assert result.pmf.total_mass + result.underflow + result.overflow == ms.UNIT
        assert not result.pmf.weights.flags.writeable


def test_compaction_keeps_one_quantum_and_preserves_checked_extremes() -> None:
    p = ms.DiscretePMF([0, 10**9], [ms.UNIT - 1, 1], 1)
    compact = p._convolve(p, True)
    assert positive(compact) == {0: ms.UNIT - 2, 10**9: 2}
    assert len(compact.values) == 2
    assert tuple(p.convolve(p).values) == (0, 10**9, 2 * 10**9)
    lo, hi = -(1 << 63), (1 << 63) - 1
    wide = ms.DiscretePMF([lo, hi], [1, ms.UNIT - 1], 1)
    assert tuple(wide._convolve(ms.DiscretePMF([0], [ms.UNIT - 1], 1), True).values) == (lo, hi)
    for extra in (-1, 1):
        with pytest.raises(OverflowError):
            _ = wide.convolve(ms.DiscretePMF([extra], [1], 1))


def test_sparse_zero_endpoint_cannot_hide_later_overflow() -> None:
    hi = (1 << 63) - 1
    events = [ms.Event(str(i), ms.EventTimestamp(hi - 40, hi, hi - 40)) for i in range(4)]
    ctx = ms.PropagationContext(
        events,
        {(0, 1): ms.Activity(0, 0, 1), (1, 2): ms.Activity(1, 0, 1), (2, 3): ms.Activity(2, 1, 0)},
        [(1, [(0, 0)]), (2, [(1, 1)]), (3, [(2, 2)])],
    )
    reg = ms.DelayFamilyRegistry()
    reg.add_empirical(1, [0, 20], [ms.UNIT - 1, 1])
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    with pytest.raises(OverflowError):
        _ = model.run()


def test_packed_results_can_be_reused_in_both_engines() -> None:
    pmf = packed()
    reg = ms.DelayFamilyRegistry()
    reg.add_pmf(1, pmf)
    ctx = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(2)],
        {(0, 1): ms.Activity(0, 10, 1)},
        [(1, [(0, 0)])],
    )
    model = ms.AnalyticPropagator.from_context(ctx, reg, step_ms=1)
    model.validate_equivalence_domain()
    assert positive(model.run()[1].pmf) == positive(pmf.shift(10))
    sampler = ms.MonteCarloPropagator.from_context(ctx, reg, step_ms=1)
    assert all(row.realized[1] in pmf.shift(10).values for row in sampler.run_many(range(30)))


def test_native_sparse_rejects_malformed_arrays() -> None:
    times = np.array([1, 3], dtype=np.int64)
    counts = np.array([1, ms.UNIT - 1], dtype=np.uint64)
    for bad in [times[:1], times[::-1], times.reshape(1, 2), np.array([1, 1], dtype=np.int64)]:
        with pytest.raises(ValueError):
            _ = _ms_sparse_product(bad, counts, times, counts, False, True)
    with pytest.raises(OverflowError):
        _ = _ms_sparse_product(times, counts, times, np.array([ms.UNIT, 1], dtype=np.uint64), True, False)
