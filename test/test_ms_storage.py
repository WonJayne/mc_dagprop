"""Logical grids and compact physical storage for dense histograms."""

from itertools import chain, product, repeat

import numpy as np
import pytest

from mc_dagprop import ms


def test_zero_padding_is_implicit_and_not_cached_after_expansion() -> None:
    width = 100_000
    p = ms.DiscretePMF.dense(-width, chain(repeat(0, width), [1, 0, ms.UNIT - 1], repeat(0, width)), 1)
    assert p.values == range(-width, width + 3)
    assert p.stored_values == range(0, 3)
    assert p.stored_weights.tolist() == [1, 0, ms.UNIT - 1]
    assert p.stored_weights.nbytes == 3 * np.dtype(np.uint64).itemsize
    assert p.stored_weights.base == p.stored_weights.tobytes()
    expanded = p.weights
    assert len(expanded) == len(p.values)
    assert expanded[width : width + 3].tolist() == p.stored_weights.tolist()
    assert np.count_nonzero(expanded) == 2
    for weights in (expanded, p.stored_weights):
        with pytest.raises(ValueError):
            weights.flags.writeable = True
    assert p.weights is not expanded
    shifted = p.shift(-9)
    assert shifted.stored_weights is p.stored_weights
    assert shifted.stored_values == range(-9, -6)
    clipped = shifted.clip(-10, -1, ms.UnderflowRule.REMOVE, ms.OverflowRule.REMOVE)
    assert clipped.pmf.stored_weights is p.stored_weights
    assert clipped.pmf.values == range(-10, 0)
    assert clipped.pmf.counts() == [0, 1, 0, ms.UNIT - 1, 0, 0, 0, 0, 0, 0]
    assert clipped.underflow == clipped.overflow == 0


def test_rounding_trims_only_exact_exterior_zeros() -> None:
    p = ms.DiscretePMF.dense(-2, [0, 1, ms.UNIT - 2, 1, 0], 1)
    result = p.convolve(p)
    assert result.values == range(-4, 5)
    assert result.stored_values == range(-1, 2)
    assert result.stored_weights.tolist() == [2, ms.UNIT - 4, 2]
    assert result.counts() == [0, 0, 0, 2, ms.UNIT - 4, 2, 0, 0, 0]
    removed = result.clip(0, 0, ms.UnderflowRule.REMOVE, ms.OverflowRule.REMOVE)
    assert (removed.underflow, removed.overflow) == (2, 2)
    assert removed.pmf.counts() == [ms.UNIT - 4]


@pytest.mark.parametrize(("under", "over"), tuple(product(ms.UnderflowRule, ms.OverflowRule)))
def test_dense_clipping_matches_explicit_sparse_grid(under: ms.UnderflowRule, over: ms.OverflowRule) -> None:
    # The sparse version includes every logical tick on a finer grid.
    counts = [0, 0, 4, 0, 0, 7, 1, 0, 0]
    dense = ms.DiscretePMF.dense(-8, counts, 2)
    sparse = ms.DiscretePMF(dense.values, counts, 1)
    for lo, hi in [(-6, 6), (-8, -6), (-2, 0), (2, 2), (6, 8), (10, 14), (-20, -12), (0, 8)]:
        got = dense.clip(lo, hi, under, over)
        expected = sparse.clip(lo, hi, under, over)
        assert (got.underflow, got.overflow) == (expected.underflow, expected.overflow)
        assert tuple(got.pmf.values) == tuple(expected.pmf.values)
        assert got.pmf.counts() == expected.pmf.counts()
        assert got.pmf.total_mass + got.underflow + got.overflow == dense.total_mass


def test_disjoint_blocks_preserve_the_surviving_prefix_and_zero_anchor() -> None:
    left = ms.DiscretePMF.dense(-6, [0] * 10 + [1, 0], 1)
    right = ms.DiscretePMF.dense(-1, [0, ms.UNIT - 1, 0], 1)
    for a, b in ((left, right), (right, left)):
        maximum = a.maximum(b)
        assert maximum.values == range(-6, 6)
        assert maximum.stored_values == range(4, 5)
        assert maximum.stored_weights.tolist() == [1]
        empty = maximum.clip(0, 1, ms.UnderflowRule.REMOVE, ms.OverflowRule.REMOVE)
        assert empty.overflow == 1 and empty.pmf.values == range(1, 2)
        assert empty.pmf.stored_weights.size == 0
        assert empty.pmf.counts() == [0]
        assert empty.pmf.convolve(left).counts() == [0] * 12


def test_stored_sampler_law_respects_logical_shift_and_support() -> None:
    p = ms.DiscretePMF.dense(3, [0, 0, ms.UNIT // 3, 0, ms.UNIT * 2 // 3, 0], 1)
    registry = ms.DelayFamilyRegistry()
    registry.add_pmf(1, p)
    ctx = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(0)) for i in range(2)],
        {(0, 1): ms.Activity(0, 7, 1)},
        [(1, [(0, 0)])],
    )
    result = ms.AnalyticPropagator.from_context(ctx, registry, step_ms=1).run()[1].pmf
    assert result.stored_values == range(12, 15)
    assert result.values == range(10, 16)
    assert result.stored_weights is p.stored_weights
    mc = ms.MonteCarloPropagator.from_context(ctx, registry, step_ms=1)
    assert {row.durations[0] for row in mc.run_many(range(100))} == {12, 14}
