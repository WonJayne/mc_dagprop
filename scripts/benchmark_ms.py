"""Run from an installed checkout with python scripts/benchmark_ms.py."""

from statistics import median
from time import perf_counter

from mc_dagprop import ms


def benchmark(step: int, events: int = 40, repeats: int = 3) -> None:
    context = ms.PropagationContext(
        [ms.Event(str(i), ms.EventTimestamp.window(i * 60_000)) for i in range(events)],
        {(i, i + 1): ms.Activity(i, 60_000, 1) for i in range(events - 1)},
        [(i + 1, [(i, i)]) for i in range(events - 1)],
    )
    registry = ms.DelayFamilyRegistry()
    registry.add_exponential(1, scale=0.1, max_scale=0.5)
    start = perf_counter()
    model = ms.AnalyticPropagator.from_context(context, registry, step_ms=step, overflow_rule=ms.OverflowRule.REMOVE)
    build = perf_counter() - start
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        result = model.run()
        durations.append(perf_counter() - start)
        assert all(event.pmf.total_mass + event.overflow == ms.UNIT for event in result)
    print(f"{step} ms | {events} events | build {build:.6f} s | median run {median(durations):.6f} s", flush=True)


if __name__ == "__main__":
    benchmark(1000)
    benchmark(250)
    benchmark(1, events=2)
