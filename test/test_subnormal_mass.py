import math

import numpy as np
import pytest

from mc_dagprop._legacy import DiscretePMF


@pytest.mark.parametrize("operation", ["maximum", "convolve"])
@pytest.mark.parametrize("quantums", [1, 17, 1000])
def test_total_survives_when_individual_products_are_subnormal(operation: str, quantums: int) -> None:
    quantum = math.ulp(0.0)
    mass = math.sqrt(quantums * quantum)
    pmf = DiscretePMF(np.arange(32, dtype=float), np.full(32, mass / 32), step=1, allow_subprobability=True)
    result = pmf.maximum(pmf) if operation == "maximum" else pmf.convolve(pmf)
    assert result.total_mass == mass * mass
    assert np.all(result.probabilities >= 0)
    assert result.allow_subprobability
