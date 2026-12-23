"""Reduction certificates and structural independence checks for millisecond DAGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush

import numpy as np

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.frontend import EquivalenceDomainError

from ._model import Predecessors, PropagationContext
from ._pmf import MAX_TIME, DiscretePMF

type SupportLimits = tuple[tuple[int, int], ...]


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
    """Original indices. Dominated inputs can remain necessary for survival."""

    removed_activities: tuple[int, ...]
    diamonds: tuple[StochasticDiamond, ...]
    dominated_activities: tuple[int, ...] = ()
    absorbed_events: tuple[int, ...] = ()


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
    values, weights = law.stored_values, law.stored_weights
    if weights[0] and weights[-1]:
        return values[0], values[-1]
    positive = np.not_equal(weights, 0)
    first = int(positive.argmax())
    last = len(values) - 1 - int(positive[::-1].argmax())
    return values[first], values[last]


def _overflow_risks(
    context: PropagationContext, incoming: tuple[Predecessors, ...], increments: tuple[DiscretePMF, ...]
) -> frozenset[int]:
    """Keep the original inputs of every potentially overflowing addition.

    A redundant branch can extend the logical grid with zero-count ticks.
    Those ticks can trigger checked overflow several activities later.
    """
    sensitive: set[int] = set()
    protected: set[int] = set()
    for node in reversed(context.order):
        for source, edge in incoming[node]:
            if node in sensitive or context.events[source].timestamp.latest + increments[edge].values[-1] > MAX_TIME:
                protected.add(edge)
                sensitive.add(source)
    return frozenset(protected)


def _reduce_merge(
    preds: Predecessors,
    order: tuple[int, ...],
    rank: dict[int, int],
    limits: SupportLimits,
    through: list[Predecessors],
    overflow_risks: frozenset[int],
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
            if low == high and lag is not None and lag >= high and edge not in overflow_risks:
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


@dataclass(frozen=True, slots=True)
class _State:
    """Interval on survivors and activity bitsets for time and survival."""

    low: int
    high: int
    timing: int = 0
    survival: int = 0
    full: bool = True  # Even deterministic removal can kill all mass.


@dataclass(slots=True)
class _SupportAnalysis:
    """Forward pass over weighted predecessors, in topological order."""

    context: PropagationContext
    overflow_risks: frozenset[int]
    limits: SupportLimits
    underflow: UnderflowRule
    overflow: OverflowRule
    use_bounds: bool
    states: list[_State]
    diamonds: list[StochasticDiamond] = field(default_factory=list)
    dominated: list[int] = field(default_factory=list)
    absorbed: list[int] = field(default_factory=list)

    def analyze(self, node: int, preds: Predecessors) -> Predecessors:
        bounds = self.context.events[node].timestamp
        # Keep a witness for the raw maximum, even on equal constants.
        witness = max(preds, key=lambda p: self.states[p[0]].low + self.limits[p[1]][0])
        minimum = self.states[witness[0]].low + self.limits[witness[1]][0]
        maximum = max(self.states[s].high + self.limits[e][1] for s, e in preds)
        low = min(bounds.latest, max(bounds.earliest, minimum))
        high = min(bounds.latest, max(bounds.earliest, maximum))
        loss = (minimum < bounds.earliest and self.underflow is UnderflowRule.REMOVE) or (
            maximum > bounds.latest and self.overflow is OverflowRule.REMOVE
        )
        # A constant clipped timestamp can still have variable local losses.
        # Retain raw time dependencies for those losses until after the merge.
        fixed = self.use_bounds and low == high
        if fixed and minimum != maximum:
            self.absorbed.append(node)
        floor = max(minimum, bounds.earliest) if self.underflow is UnderflowRule.TRUNCATE else minimum
        if floor > minimum:
            # The release guarantees the floor itself. Retain an arm that
            # can exceed it if one exists, regardless of predecessor order.
            witness = max(preds, key=lambda p: self.states[p[0]].high + self.limits[p[1]][1])
        masks: dict[int, int] = {}
        timing = survival = 0
        full = not loss
        kept: list[tuple[int, int]] = []
        reported = False
        for source, edge in preds:
            state = self.states[source]
            lo, hi = self.limits[edge]
            inactive = self.use_bounds and (source, edge) != witness and state.high + hi <= floor
            if inactive:
                self.dominated.append(edge)
                # A dominated time does not imply a redundant survival condition.
                if state.full and edge not in self.overflow_risks:
                    continue
            kept.append((source, edge))
            full = full and state.full
            branch = state.timing | (1 << edge if lo != hi else 0)
            if inactive or (fixed and not loss):
                branch = 0
            mask = branch | state.survival
            shared = (timing | survival) & mask
            if shared and not reported:
                bit = shared & -shared
                previous = next(s for s, inputs in masks.items() if inputs & bit)
                self.diamonds.append(StochasticDiamond(node, bit.bit_length() - 1, (previous, source)))
                reported = True
            masks[source] = mask
            timing |= branch
            survival |= state.survival
        if loss:
            survival |= timing
        self.states[node] = _State(low, high, 0 if fixed else timing, survival, full)
        return tuple(kept)


def presolve(
    context: PropagationContext,
    incoming: tuple[Predecessors, ...],
    increments: tuple[DiscretePMF, ...],
    underflow: UnderflowRule,
    overflow: OverflowRule,
    reduce_transitive: bool,
    use_support_bounds: bool,
) -> tuple[tuple[Predecessors, ...], PresolveReport, SupportLimits]:
    """Compile positive support once for reduction, independence and equivalence checks."""
    rank = {node: i for i, node in enumerate(context.order)}
    ranges = {law: _support(law) for law in dict.fromkeys(increments)}
    limits = tuple(ranges[law] for law in increments)
    overflow_risks = _overflow_risks(context, incoming, increments)
    kept = list(incoming)
    upper = [e.timestamp.earliest for e in context.events]
    through: list[Predecessors] = [() for _ in incoming]
    # Track uses on the original graph. Release ancestry bitsets after
    # the last consumer, including edges that will be removed.
    uses = [0] * len(incoming)
    for group in incoming:
        for source, _ in group:
            uses[source] += 1
    analysis = _SupportAnalysis(
        context, overflow_risks, limits, underflow, overflow, use_support_bounds, [_State(t, t) for t in upper]
    )
    removed: list[int] = []
    for node in context.order:
        preds = incoming[node]
        if not preds:
            continue
        bounds = context.events[node].timestamp
        if reduce_transitive and len(preds) > 1:
            kept[node] = _reduce_merge(preds, context.order, rank, limits, through, overflow_risks)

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

        kept[node] = analysis.analyze(node, kept[node])
        if len(kept[node]) != len(preds):
            retained_ids = {edge for _, edge in kept[node]}
            removed.extend(e for _, e in preds if e not in retained_ids)
        for source, _ in preds:
            uses[source] -= 1
            if not uses[source]:
                analysis.states[source] = _State(0, 0)
    report = PresolveReport(
        tuple(sorted(removed)),
        tuple(analysis.diamonds),
        tuple(sorted(analysis.dominated)),
        tuple(sorted(analysis.absorbed)),
    )
    return tuple(kept), report, limits
