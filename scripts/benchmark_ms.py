"""Run from an installed checkout with python scripts/benchmark_ms.py."""

import hashlib
import struct
from statistics import median
from time import perf_counter

from mc_dagprop import ms


def benchmark(step: int, events: int = 40, repeats: int = 3, *, empirical: bool = False) -> None:
    """Time construction and propagation separately on a reproducible chain."""
    context = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(i * 60_000)) for i in range(events)],
        {(i, i + 1): ms.Activity(i, 60_000, 1) for i in range(events - 1)},
        [(i + 1, [(i, i)]) for i in range(events - 1)],
    )
    registry = ms.DelayFamilyRegistry()
    if empirical:
        registry.add_empirical(1, [0, 15_000, 30_000, 60_000, 120_000], [60, 18, 12, 7, 3])
    else:
        registry.add_exponential(1, scale=0.1, max_scale=0.5)
    start = perf_counter()
    model = ms.AnalyticPropagator.from_context(context, registry, step_ms=step, overflow_rule=ms.OverflowRule.REMOVE)
    build = perf_counter() - start
    if repeats < 1:
        raise ValueError("expected at least one repeat")
    logical = stored = 0
    durations: list[float] = []
    reference = ""
    model.run()  # Warm up before recording full-retention runs.
    for _ in range(repeats):
        start = perf_counter()
        result = model.run()
        durations.append(perf_counter() - start)
        digest = hashlib.sha256()
        surviving = ms.UNIT
        logical = stored = 0
        for event in result:
            digest.update(struct.pack("<QQQ", event.pmf.total_mass, event.underflow, event.overflow))
            digest.update(event.pmf._times())
            digest.update(event.pmf.weights)
            surviving -= event.overflow
            assert event.pmf.total_mass == surviving
            logical += len(event.pmf.values)
            stored += len(event.pmf.stored_weights)
        del result
        if len(durations) == 1:
            reference = digest.hexdigest()
        assert digest.hexdigest() == reference
    profile = "empirical" if empirical else "exponential"
    print(
        f"{profile} | {step} ms | {events} events | {stored} stored / {logical} logical bins | build {build:.6f} s | "
        f"median run {median(durations):.9f} s | {reference}",
        flush=True,
    )


if __name__ == "__main__":
    benchmark(1000, repeats=11)
    benchmark(250, repeats=11)
    benchmark(100, repeats=11)
    benchmark(1, events=2, repeats=11)
    for width in (1000, 250, 100, 1):
        benchmark(width, events=200, repeats=11, empirical=True)
