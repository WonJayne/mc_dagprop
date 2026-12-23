"""DAG traversal for exact millisecond timestamps and fixed-point masses."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.analytic.distributions import ContinuousQuantization
from mc_dagprop.frontend import EquivalenceDomainError
from mc_dagprop.monte_carlo._core import _MillisecondSampler

from ._model import DelayFamilyRegistry, Predecessors, PropagationContext
from ._pmf import MAX_TIME, UNIT, DiscretePMF, SimulatedEvent, grid, integer, time_ms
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
        if not isinstance(context, PropagationContext) or not isinstance(registry, DelayFamilyRegistry):
            raise TypeError("expected millisecond inputs")
        if quantization not in ("floor", "linear"):
            raise ValueError("unknown quantization")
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
    _plan: _Plan
    underflow_rule: UnderflowRule
    overflow_rule: OverflowRule
    presolve_report: PresolveReport
    _incoming: tuple[Predecessors, ...]
    _limits: SupportLimits
    _compact: bool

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
        if not isinstance(underflow_rule, UnderflowRule) or not isinstance(overflow_rule, OverflowRule):
            raise TypeError("invalid clipping rule")
        if not all(
            isinstance(flag, bool) for flag in (reduce_transitive, use_support_bounds, allow_stochastic_diamonds)
        ):
            raise TypeError("reduction and diamond policies must be booleans")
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
        return cls(plan, underflow_rule, overflow_rule, report, incoming, limits, compact)

    def run(self) -> tuple[SimulatedEvent, ...]:
        plan = self._plan
        compact = self._compact
        results: dict[int, SimulatedEvent] = {}
        for i in plan.context.order:
            timestamp = plan.context.events[i].timestamp
            merged: DiscretePMF | None = None
            for source, edge in self._incoming[i]:
                branch = results[source].pmf._convolve(plan.increments[edge], compact)
                merged = branch if merged is None else merged._maximum(branch, compact)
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
