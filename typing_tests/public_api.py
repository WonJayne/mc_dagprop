"""Public consumer contract for integer propagation and exact summaries."""

from fractions import Fraction

from mc_dagprop import ms

events = [ms.Event(name, ms.EventTimestamp.window(0)) for name in ("source", "arrival")]
context = ms.PropagationContext(events, {(0, 1): ms.Activity(0, 10_000, 1)}, [(1, [(0, 0)])])
registry = ms.DelayFamilyRegistry()
registry.add_empirical(1, [0, 1], [1, 2])
analytic = ms.AnalyticPropagator.from_context(context, registry, step_ms=1)
simulator = ms.MonteCarloPropagator.from_context(context, registry, step_ms=1)
sample: ms.SimResult = simulator.run(123)
batch: tuple[ms.SimResult, ...] = simulator.run_many([123, 456])
times: tuple[int, ...] = sample.realized
results: tuple[ms.SimulatedEvent, ...] = analytic.run()
selected: tuple[ms.SimulatedEvent, ...] = analytic.run_selected([1])
means: tuple[Fraction | None, ...] = analytic.evaluate([1], lambda _, event: event.pmf.conditional_mean_ms())
p95: int | None = selected[0].pmf.conditional_quantile_ms(Fraction(19, 20))
