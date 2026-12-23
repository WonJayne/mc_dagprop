"""Reduction certificates and structural independence checks for millisecond DAGs."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.frontend import EquivalenceDomainError

from ._model import Predecessors, PropagationContext
from ._pmf import MAX_TIME, DiscretePMF


class StochasticDiamondWarning(UserWarning):
    """A marginal maximum will combine branches with shared random inputs."""


@dataclass(frozen=True, slots=True)
class StochasticDiamond:
    """One witness per affected merge. Indices refer to the original graph."""

    target: int
    shared_activity: int
    predecessors: tuple[int, int]


@dataclass(frozen=True, slots=True)
class PresolveReport:
    removed_activities: tuple[int, ...]
    diamonds: tuple[StochasticDiamond, ...]


class StochasticDiamondError(EquivalenceDomainError):
    """The requested analytic model contains dependent incoming branches."""

    report: PresolveReport

    def __init__(self, report: PresolveReport) -> None:
        self.report = report
        super().__init__(diamond_message(report))


def diamond_message(report: PresolveReport) -> str:
    first = report.diamonds[0]
    return (
        f"{len(report.diamonds)} merge(s) with shared stochastic ancestry after presolve. "
        f"At event {first.target}, predecessors {first.predecessors} share activity {first.shared_activity}. "
        "Analytic propagation treats these branches as independent and can approximate both times and survival."
    )


def _support(law: DiscretePMF) -> tuple[int, int]:
    """Only positive counts can determine minimum lags or random ancestry."""
    if law.weights[0] and law.weights[-1]:
        return law.values[0], law.values[-1]
    positive = law.weights != 0
    first = int(positive.argmax())
    last = len(law.values) - 1 - int(positive[::-1].argmax())
    return law.values[first], law.values[last]


def _reduce_merge(
    preds: Predecessors,
    order: tuple[int, ...],
    rank: dict[int, int],
    limits: list[tuple[int, int]],
    through: list[Predecessors],
    upper: list[int],
) -> Predecessors:
    """Walk backwards only as far as the earliest candidate source.

    A later source is finalized before any earlier source can use it as
    a witness. through[v] gives certified lags into already reduced v,
    including the effect of v's bounds. The target is still unclipped.
    """
    direct = dict(preds)
    earliest = min(rank[s] for s in direct)
    queue = [-rank[s] for s in direct]
    heapify(queue)
    best: dict[int, int] = {}
    removed: set[int] = set()
    while queue:
        u = order[-heappop(queue)]
        lag = best.get(u)
        if u in direct:
            edge = direct[u]
            low, high = limits[edge]
            # Never hide checked time overflow. A witness carries survival
            # from u already: counting a direct copy would square its mass.
            if low == high and lag is not None and lag >= high and upper[u] + high <= MAX_TIME:
                removed.add(edge)
            else:
                lag = low if lag is None else max(low, lag)
        assert lag is not None
        for source, weight in through[u]:
            if rank[source] < earliest:
                continue
            if source not in best and source not in direct:
                heappush(queue, -rank[source])
            candidate = lag + weight
            if source not in best or candidate > best[source]:
                best[source] = candidate
    return tuple((s, e) for s, e in preds if e not in removed)


def presolve(
    context: PropagationContext,
    incoming: tuple[Predecessors, ...],
    increments: tuple[DiscretePMF, ...],
    underflow: UnderflowRule,
    overflow: OverflowRule,
    reduce_transitive: bool,
) -> tuple[tuple[Predecessors, ...], PresolveReport]:
    rank = {node: i for i, node in enumerate(context.order)}
    ranges = {law: _support(law) for law in dict.fromkeys(increments)}
    limits = [ranges[law] for law in increments]
    kept = list(incoming)
    upper = [e.timestamp.earliest for e in context.events]
    through: list[Predecessors] = [() for _ in incoming]
    # Track uses on the original graph. Release ancestry bitsets after
    # the last consumer, including edges that will be removed.
    uses = [0] * len(incoming)
    for group in incoming:
        for source, _ in group:
            uses[source] += 1
    ancestry = [0] * len(incoming)
    diamonds: list[StochasticDiamond] = []
    removed: list[int] = []
    for node in context.order:
        preds = incoming[node]
        if not preds:
            continue
        bounds = context.events[node].timestamp
        if reduce_transitive and len(preds) > 1:
            kept[node] = _reduce_merge(preds, context.order, rank, limits, through, upper)
            retained_ids = {edge for _, edge in kept[node]}
            removed.extend(e for _, e in preds if e not in retained_ids)

        # REMOVE kills entire realizations and preserves inequalities on
        # survivors. TRUNCATE below raises time, but an upper cap can cut
        # the certified lag. Reweighting is not a pathwise transformation.
        maximum = max(upper[s] + limits[e][1] for s, e in preds)
        upper[node] = min(bounds.latest, max(bounds.earliest, maximum))
        reweights = (overflow is OverflowRule.REDISTRIBUTE and maximum > bounds.latest) or (
            underflow is UnderflowRule.REDISTRIBUTE
            and max(context.events[s].timestamp.earliest + limits[e][0] for s, e in preds) < bounds.earliest
        )
        if reduce_transitive and not reweights:
            through[node] = tuple(
                (s, min(limits[e][0], bounds.latest - upper[s]) if overflow is OverflowRule.TRUNCATE else limits[e][0])
                for s, e in kept[node]
            )

        seen = 0
        reported = False
        for source, edge in kept[node]:
            shared = seen & ancestry[source]
            if shared and not reported:
                bit = shared & -shared
                previous = next(s for s, _ in kept[node] if ancestry[s] & bit)
                diamonds.append(StochasticDiamond(node, bit.bit_length() - 1, (previous, source)))
                reported = True
            seen |= ancestry[source]
            if limits[edge][0] != limits[edge][1]:
                seen |= 1 << edge
        if uses[node]:
            ancestry[node] = seen
        for source, _ in preds:
            uses[source] -= 1
            if not uses[source]:
                ancestry[source] = 0
    return tuple(kept), PresolveReport(tuple(sorted(removed)), tuple(diamonds))
