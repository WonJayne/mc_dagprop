"""Exact statistics over the physical portion of a millisecond histogram."""

from fractions import Fraction

import pytest

from mc_dagprop import ms


@pytest.mark.parametrize(
    "law",
    [
        ms.DiscretePMF.dense(-20, [0, 0, 1, 0, ms.UNIT - 2, 1, 0], 5),
        ms.DiscretePMF([-(1 << 63), 7, (1 << 63) - 1], [1, 0, ms.UNIT - 1], 1),
        ms.DiscretePMF([1, 11, 17], [0, 1, 19], 1),
        ms.DiscretePMF([1, 11, 17], [0, 0, 0], 1),
        ms.DiscretePMF.dense(0, [0, 0, 0], 1),
    ],
)
def test_statistics(law: ms.DiscretePMF) -> None:
    pairs = list(zip(law.values, law.counts(), strict=True))
    total = sum(n for _, n in pairs)
    mean = Fraction(sum(t * n for t, n in pairs), total) if total else None
    assert law.conditional_mean_ms() == mean
    for t, _ in pairs:
        assert law.mass_before(t) == sum(n for x, n in pairs if x < t)
        assert law.mass_before(t, inclusive=True) == sum(n for x, n in pairs if x <= t)
    for q in [Fraction(1, ms.UNIT), Fraction(19, 20), Fraction(ms.UNIT - 1, ms.UNIT), Fraction(1)]:
        expected = next((t for t, _ in pairs if total and sum(n for x, n in pairs if x <= t) >= q * total), None)
        assert law.conditional_quantile_ms(q) == expected
    with pytest.raises(ValueError):
        law.conditional_quantile_ms(Fraction(0))
