"""Sample the same discretized activity laws as the analytical example."""

from demo._shared import example
from mc_dagprop import ms


def main() -> None:
    context, registry = example()
    model = ms.MonteCarloPropagator.from_context(context, registry, step_ms=100)
    scenarios = model.run_many(range(1000))
    for i, event in enumerate(context.events):
        arrivals = sorted(sample.realized[i] for sample in scenarios)
        print(f"{event.event_id} empirical P95 {arrivals[(95 * len(arrivals) - 1) // 100]} ms")


if __name__ == "__main__":
    main()
