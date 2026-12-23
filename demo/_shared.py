"""One three-branch model for both millisecond backends."""

from mc_dagprop import ms


def example() -> tuple[ms.PropagationContext, ms.DelayFamilyRegistry]:
    """Build three independent branches feeding a common arrival."""
    events = [
        ms.Event(f"E{i}", ms.EventTimestamp.window(release))
        for i, release in enumerate((0, 2000, 4000, 0, 0, 0, 0, 0, 0, 0))
    ]
    edges = [(0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8), (6, 9), (7, 9), (8, 9)]
    registry = ms.DelayFamilyRegistry()
    activities: dict[tuple[int, int], ms.Activity] = {}
    incoming: dict[int, list[tuple[int, int]]] = {}
    for i, (source, target) in enumerate(edges):
        family = i % 3
        activities[source, target] = ms.Activity(i, 60_000, family)
        incoming.setdefault(target, []).append((source, i))
    for family, scale in enumerate((0.05, 0.1, 0.15)):
        registry.add_exponential(family, scale=scale, max_scale=0.5)
    return ms.PropagationContext(events, activities, incoming.items()), registry
