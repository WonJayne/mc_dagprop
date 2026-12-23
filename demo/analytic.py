"""Evaluate conditional arrival times on the shared example."""

from fractions import Fraction

from demo._shared import example
from mc_dagprop import ms


def main() -> None:
    context, registry = example()
    model = ms.AnalyticPropagator.from_context(context, registry, step_ms=100, overflow_rule=ms.OverflowRule.REMOVE)
    for event, result in zip(context.events, model.run(), strict=True):
        p95 = result.pmf.conditional_quantile_ms(Fraction(19, 20))
        print(f"{event.event_id} P95 {p95} ms, surviving counts {result.pmf.total_mass}/{ms.UNIT}")


if __name__ == "__main__":
    main()
