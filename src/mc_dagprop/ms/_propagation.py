"""DAG traversal for exact millisecond timestamps and fixed-point masses."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Self

import numpy as np

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.analytic.distributions import ContinuousQuantization
from mc_dagprop.frontend import EquivalenceDomainError
from mc_dagprop.monte_carlo._core import (
    _MillisecondAnalyticPlan,  # pyright: ignore[reportPrivateUsage]
    _MillisecondSampler,  # pyright: ignore[reportPrivateUsage]
)

from ._model import DelayFamilyRegistry, Predecessors, PropagationContext, validate_quantization
from ._pmf import MAX_TIME, UNIT, DiscretePMF, SimulatedEvent, grid, integer, require_instance, time_ms, validate_rules
from ._presolve import (
    PresolveReport,
    StochasticDiamondError,
    StochasticDiamondWarning,
    SupportLimits,
    diamond_message,
    presolve,
)


@dataclass(frozen=True, slots=True, init=False)
class _Plan:
    context: PropagationContext
    step_ms: int
    increments: tuple[DiscretePMF, ...]
    incoming: tuple[Predecessors, ...]

    def __init__(
        self,
        context: PropagationContext,
        registry: DelayFamilyRegistry,
        step_ms: int,
        quantization: ContinuousQuantization,
    ) -> None:
        require_instance(context, PropagationContext, "expected millisecond inputs")
        require_instance(registry, DelayFamilyRegistry, "expected millisecond inputs")
        validate_quantization(quantization)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "step_ms", grid(step_ms))
        for event in context.events:
            t = event.timestamp
            for value in (t.earliest, t.latest, t.actual):
                _ = time_ms(value, step_ms)
        incoming = dict(context.precedence_list)
        object.__setattr__(self, "incoming", tuple(incoming.get(i, ()) for i in range(len(context.events))))
        activities = sorted(context.activities.values(), key=lambda a: a.idx)
        cache: dict[tuple[int, int], DiscretePMF] = {}
        increments: list[DiscretePMF] = []
        for activity in activities:
            key = activity.activity_type, activity.minimal_duration
            if key not in cache:
                cache[key] = registry.increment_pmf(activity, step_ms, quantization=quantization)
            increments.append(cache[key])
        object.__setattr__(self, "increments", tuple(increments))


@dataclass(frozen=True, slots=True)
class AnalyticPropagator:
    """Serial analytical execution on the certified graph, with immutable integer results."""

    _plan: _Plan
    underflow_rule: UnderflowRule
    overflow_rule: OverflowRule
    presolve_report: PresolveReport
    _incoming: tuple[Predecessors, ...]
    _limits: SupportLimits
    _compact: bool
    _native: _MillisecondAnalyticPlan

    @classmethod
    def from_context(
        cls,
        context: PropagationContext,
        registry: DelayFamilyRegistry,
        *,
        step_ms: int = 1000,
        quantization: ContinuousQuantization = "floor",
        underflow_rule: UnderflowRule = UnderflowRule.TRUNCATE,
        overflow_rule: OverflowRule = OverflowRule.TRUNCATE,
        reduce_transitive: bool = True,
        use_support_bounds: bool = True,
        allow_stochastic_diamonds: bool = False,
    ) -> Self:
        """Reduce weighted paths and prove timing dominance before testing independence.

        Reject shared stochastic ancestry by default. Opting in warns once
        at construction. The report and all event IDs use the original DAG.
        """
        validate_rules(underflow_rule, overflow_rule)
        for flag in (reduce_transitive, use_support_bounds, allow_stochastic_diamonds):
            require_instance(flag, bool, "reduction and diamond policies must be booleans")
        plan = _Plan(context, registry, step_ms, quantization)
        incoming, report, limits = presolve(
            context,
            plan.incoming,
            plan.increments,
            underflow_rule,
            overflow_rule,
            reduce_transitive,
            use_support_bounds,
        )
        if report.diamonds:
            if not allow_stochastic_diamonds:
                raise StochasticDiamondError(report)
            warnings.warn(diamond_message(report), StochasticDiamondWarning, stacklevel=2)
        # Dropping structural zero endpoints must never mask checked
        # overflow downstream. Increments are nonnegative by construction.
        compact = all(
            plan.context.events[s].timestamp.latest + plan.increments[e].values[-1] <= MAX_TIME
            for preds in incoming
            for s, e in preds
        )
        indices = {law: i for i, law in enumerate(dict.fromkeys(plan.increments))}
        inputs = [
            (
                law.values[0],
                law.values[-1],
                law._start,  # pyright: ignore[reportPrivateUsage]
                () if isinstance(law.values, range) else tuple(law.values),
                law.stored_weights,
            )
            for law in indices
        ]
        native = _MillisecondAnalyticPlan(
            step_ms,
            [event.timestamp.earliest for event in context.events],
            [event.timestamp.latest for event in context.events],
            context.order,
            incoming,
            [indices[law] for law in plan.increments],
            inputs,
            int(underflow_rule),
            int(overflow_rule),
            compact,
        )
        return cls(plan, underflow_rule, overflow_rule, report, incoming, limits, compact, native)

    def run(self) -> tuple[SimulatedEvent, ...]:
        """Return every clipped marginal and its local losses in original event index order."""
        return self.run_selected(range(len(self._plan.context.events)))

    def run_selected(self, event_ids: Iterable[int]) -> tuple[SimulatedEvent, ...]:
        """Return only the requested event indices, in request order including duplicates."""
        return self.evaluate(event_ids, lambda _index, event: event)

    def evaluate[T](self, event_ids: Iterable[int], metric: Callable[[int, SimulatedEvent], T]) -> tuple[T, ...]:
        """Apply metric(index, event) once per selected index in topological order.

        Return values in request order. The full graph executes even for an empty
        request. Only returned or explicitly retained results outlive traversal.
        """
        _validate_metric(metric)
        indices = tuple(integer(i) for i in event_ids)
        if any(not 0 <= i < len(self._plan.context.events) for i in indices):
            raise IndexError("event index outside graph")
        step = self._plan.step_ms
        results: dict[int, T] = {}

        def collect(
            index: int,
            first: int,
            last: int,
            times: bytes,
            packed: bool,
            offset: int,
            input_edge: int | None,
            block: bytes,
            mass: int,
            below: int,
            above: int,
        ) -> None:
            support: range | tuple[int, ...] | bytes
            if times:
                support = times if packed else tuple(memoryview(times).cast("q"))
            else:
                support = range(first, last + step, step)
            weights = (
                self._plan.increments[input_edge].stored_weights
                if input_edge is not None
                else np.frombuffer(block, dtype=np.uint64)
            )
            pmf = DiscretePMF._canonical(support, weights, step, mass, offset)  # pyright: ignore[reportPrivateUsage]
            results[index] = metric(index, SimulatedEvent(pmf, below, above))

        self._native.visit(indices, collect)
        return tuple(results[i] for i in indices)

    def _run_reference(self) -> tuple[SimulatedEvent, ...]:
        """Reference traversal for differential checks against the public PMF operations."""
        plan = self._plan
        compact = self._compact
        results: dict[int, SimulatedEvent] = {}
        for i in plan.context.order:
            timestamp = plan.context.events[i].timestamp
            merged: DiscretePMF | None = None
            for source, edge in self._incoming[i]:
                parent = results[source].pmf
                law = plan.increments[edge]
                branch = parent._convolve(law, compact)  # pyright: ignore[reportPrivateUsage]
                if merged is None:
                    merged = branch
                else:
                    merged = merged._maximum(branch, compact)  # pyright: ignore[reportPrivateUsage]
            if merged is None:
                merged = DiscretePMF.delta(timestamp.earliest, plan.step_ms)
            results[i] = merged.clip(timestamp.earliest, timestamp.latest, self.underflow_rule, self.overflow_rule)
        return tuple(results[i] for i in range(len(results)))

    def validate_equivalence_domain(self) -> None:
        """Check independence and nonbinding bounds on the represented support, even below one product quantum."""
        if self.presolve_report.diamonds:
            raise StochasticDiamondError(self.presolve_report)
        ranges: dict[int, tuple[int, int]] = {}
        for i in self._plan.context.order:
            bounds: list[tuple[int, int]] = []
            for src, edge in self._plan.incoming[i]:
                first, last = self._limits[edge]
                low, high = ranges[src]
                bounds.append((time_ms(low + first), time_ms(high + last)))
            ts = self._plan.context.events[i].timestamp
            earliest = max((a for a, _ in bounds), default=ts.earliest)
            latest = max((b for _, b in bounds), default=ts.earliest)
            if earliest < ts.earliest or latest > ts.latest:
                raise EquivalenceDomainError("binding bounds")
            ranges[i] = earliest, latest


@dataclass(frozen=True, slots=True)
class SimResult:
    realized: tuple[int, ...]
    durations: tuple[int, ...]
    cause_event: tuple[int, ...]


def _validate_metric(metric: object) -> None:
    if not callable(metric):
        raise TypeError("expected a callable metric")


def _seed(seed: int) -> int:
    if not 0 <= integer(seed) <= UNIT:
        raise ValueError("seed outside uint64")
    return seed


@dataclass(frozen=True, slots=True)
class MonteCarloPropagator:
    _sampler: _MillisecondSampler
    _nodes: int
    _edges: int

    def node_count(self) -> int:
        return self._nodes

    def activity_count(self) -> int:
        return self._edges

    @classmethod
    def from_context(
        cls,
        context: PropagationContext,
        registry: DelayFamilyRegistry,
        *,
        step_ms: int = 1000,
        quantization: ContinuousQuantization = "floor",
    ) -> Self:
        plan = _Plan(context, registry, step_ms, quantization)
        indices = {law: i for i, law in enumerate(dict.fromkeys(plan.increments))}
        inputs = [
            (
                law.stored_values[0],
                step_ms,
                () if isinstance(law.stored_values, range) else law.stored_values,
                law.stored_weights,
            )
            for law in indices
        ]
        return cls(
            _MillisecondSampler(
                [event.timestamp.earliest for event in context.events],
                context.order,
                plan.incoming,
                [indices[law] for law in plan.increments],
                inputs,
            ),
            len(context.events),
            len(plan.increments),
        )

    def run(self, seed: int) -> SimResult:
        realized, durations, causes = self._sampler.run(_seed(seed))
        return SimResult(tuple(realized), tuple(durations), tuple(causes))

    def run_many(self, seeds: Iterable[int]) -> tuple[SimResult, ...]:
        samples = self._sampler.run_many([_seed(seed) for seed in seeds])
        return tuple(SimResult(tuple(r), tuple(d), tuple(c)) for r, d, c in samples)
