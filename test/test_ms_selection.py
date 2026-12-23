"""Force partitioned integer rounding, cutoff ties and skewed remainders."""

from random import Random

import pytest

from mc_dagprop import ms


@pytest.mark.parametrize("length", [4094, 4095, 8188])
@pytest.mark.parametrize("tied", [True, False])
def test_large_exact_selection(length: int, tied: bool) -> None:
    rng = Random(301)
    counts = [1 if tied else rng.randrange(1, 10**10) for _ in range(length)]
    law = [ms.UNIT // 7, ms.UNIT // 4]
    left = ms.DiscretePMF.dense(-11, counts, 1)
    right = ms.DiscretePMF.dense(0, law, 1)
    products = [x * law[0] + y * law[1] for x, y in zip([*counts, 0], [0, *counts], strict=True)]
    target = (sum(products) + ms.UNIT // 2) // ms.UNIT
    expected = [n // ms.UNIT for n in products]
    order = sorted(range(len(products)), key=lambda i: -(products[i] % ms.UNIT))
    for i in order[: target - sum(expected)]:
        expected[i] += 1
    assert left.convolve(right).counts() == expected
    assert right.convolve(left).counts() == expected
