"""Guard the unit boundary when migrating old callers."""

from fractions import Fraction

import pytest

import mc_dagprop
from mc_dagprop import ms


def test_retired_seconds_calls_cannot_silently_change_units() -> None:
    assert mc_dagprop.__all__ == ["__version__", "ms"]
    for name in ("Activity", "EventTimestamp", "AnalyticPropagator", "MonteCarloPropagator", "Simulator"):
        with pytest.raises(AttributeError):
            getattr(mc_dagprop, name)
    with pytest.raises(TypeError):
        ms.EventTimestamp.window(60.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ms.Activity(0, True, 1)


def test_millisecond_contract_distinguishes_timestamps_and_means() -> None:
    events = [ms.Event(name, ms.EventTimestamp.window(0)) for name in ("source", "arrival")]
    context = ms.PropagationContext(events, {(0, 1): ms.Activity(0, ms.from_seconds(60), 1)}, [(1, [(0, 0)])])
    registry = ms.DelayFamilyRegistry()
    registry.add_empirical(1, [0, 1], [1, 2])
    arrival = ms.AnalyticPropagator.from_context(context, registry, step_ms=1).run()[1].pmf
    sample = ms.MonteCarloPropagator.from_context(context, registry, step_ms=1).run(123)
    assert tuple(arrival.values) == (60_000, 60_001)
    assert all(type(t) is int for t in (*arrival.values, *sample.realized, *sample.durations))
    assert arrival.conditional_mean_ms() == Fraction(180_002, 3)
