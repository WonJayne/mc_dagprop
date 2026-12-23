"""Regression tests for restricting dense products to occupied ticks."""

from collections import defaultdict
from itertools import pairwise
from random import Random

import numpy as np
import pytest

from mc_dagprop import ms
from mc_dagprop.monte_carlo._core import _ms_product


def enumerate_counts(left: ms.DiscretePMF, right: ms.DiscretePMF, maximum: bool) -> dict[int, int]:
    """Reference product over the full logical support, including zeros."""
    numerators: dict[int, int] = defaultdict(int)
    if maximum:
        numerators.update(dict.fromkeys(left.values, 0))
        numerators.update(dict.fromkeys(right.values, 0))
    for x, a in zip(left.values, left.counts(), strict=True):
        for y, b in zip(right.values, right.counts(), strict=True):
            numerators[max(x, y) if maximum else x + y] += a * b
    target = (sum(numerators.values()) + ms.UNIT // 2) // ms.UNIT
    counts = {t: value // ms.UNIT for t, value in numerators.items()}
    ranking = sorted(counts, key=lambda t: (-(numerators[t] % ms.UNIT), t))
    for t in ranking[: target - sum(counts.values())]:
        counts[t] += 1
    return counts


def test_dense_products_preserve_entire_grid_and_exact_counts() -> None:
    rng = Random(24680)
    step = 7

    def padded(start: int) -> ms.DiscretePMF:
        total = rng.choice([0, 1, ms.UNIT, ms.UNIT - 1, rng.randrange(ms.UNIT)])
        breaks = sorted([0, total] + [rng.randrange(total + 1) for _ in range(rng.randrange(6))])
        weights = [0] * rng.randrange(8)
        for a, b in pairwise(breaks):
            weights.extend([0, b - a])
        weights.extend([0] * rng.randrange(8))
        return ms.DiscretePMF.dense(start * step, weights, step)

    for _ in range(300):
        left = padded(-8)
        right = padded(-8 + rng.randrange(len(left.values) + 1))
        for maximum in (False, True):
            expected = enumerate_counts(left, right, maximum)
            for a, b in [(left, right), (right, left)]:
                result = a.maximum(b) if maximum else a.convolve(b)
                assert isinstance(result.values, range)
                assert dict(zip(result.values, result.counts(), strict=True)) == expected
                assert result.total_mass == sum(expected.values())
                assert not result.weights.flags.writeable


def test_remove_on_both_arms_preserves_prefix_and_local_losses() -> None:
    # Both surviving windows have zero endpoints. The occupied intervals
    # are disjoint, so all left mass precedes the first possible maximum.
    unit = ms.UNIT // 15
    x = ms.DiscretePMF.dense(-2, [unit, 0, 8 * unit, 0, 0, 0, 6 * unit], 1)
    y = ms.DiscretePMF.dense(0, [3 * unit, 0, 0, 6 * unit, 0, 3 * unit, 0, 3 * unit], 1)
    rules = (ms.UnderflowRule.REMOVE, ms.OverflowRule.REMOVE)
    left = x.clip(-1, 3, *rules)
    right = y.clip(1, 6, *rules)
    assert (left.underflow, left.overflow) == (unit, 6 * unit)
    assert (right.underflow, right.overflow) == (3 * unit, 3 * unit)
    for product in [left.pmf.maximum(right.pmf), left.pmf.convolve(right.pmf)]:
        # Round the product total once. The later atom wins the extra count.
        assert product.total_mass == (8 * unit * 9 + 15 // 2) // 15
        kept = product.clip(3, 3, *rules)
        assert kept.pmf.counts() == [8 * unit * 6 // 15]
        assert kept.underflow == 0
        assert kept.overflow == product.total_mass - kept.pmf.total_mass
        empty = product.clip(4, 4, *rules)
        assert empty.pmf.total_mass == 0
        assert (empty.underflow, empty.overflow) == (kept.pmf.total_mass, kept.overflow)
        assert empty.pmf.maximum(right.pmf).total_mass == empty.pmf.convolve(right.pmf).total_mass == 0


def test_tied_remainders_keep_earliest_tick_and_single_quantum() -> None:
    tiny = ms.DiscretePMF.dense(-4, [0, 0, 1, 0, 0], 1)
    thirds = ms.DiscretePMF.dense(-1, [0, *([ms.UNIT // 3] * 3), 0], 1)
    assert tiny.convolve(thirds).counts() == [0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert tiny.maximum(thirds).counts() == [0, 0, 0, 0, 1, 0, 0, 0]


def test_zero_endpoints_still_participate_in_signed_time_checks() -> None:
    edge = ms.DiscretePMF.dense((1 << 63) - 3, [1, 0, 0], 1)
    with pytest.raises(OverflowError):
        _ = edge.convolve(ms.DiscretePMF.dense(0, [1, 0], 1))


def test_empty_operand_does_not_bypass_validation() -> None:
    zero = np.zeros(4, dtype=np.uint64)
    excessive = np.array([0, ms.UNIT, 1, 0], dtype=np.uint64)
    with pytest.raises(OverflowError):
        _ = _ms_product(zero, excessive, False, 0)
    with pytest.raises(ValueError):
        _ = _ms_product(zero, zero, True, 5)
