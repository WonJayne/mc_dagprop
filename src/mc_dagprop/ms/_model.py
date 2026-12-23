"""Typed millisecond inputs and shared discrete disturbance construction."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from mc_dagprop._mass import from_binary
from mc_dagprop.analytic.distributions import ContinuousQuantization, exponential_pmf, gamma_pmf
from mc_dagprop.frontend import PropagationContext as SecondsContext
from mc_dagprop.frontend import validated_order

from ._pmf import MAX_TIME, UNIT, DiscretePMF, grid, integer, is_number, relative_counts, require_instance, time_ms

HOUR_MS = 60 * 60 * 1000


def from_seconds(seconds: int | float) -> int:
    """Read the decimal spelling exactly. Reject silent submillisecond rounding."""
    if not is_number(seconds):
        raise TypeError("expected seconds")
    value = Fraction(str(seconds)) * 1000
    if value.denominator != 1:
        raise ValueError("time is not a whole millisecond")
    return time_ms(int(value))


@dataclass(frozen=True, slots=True)
class EventTimestamp:
    earliest: int
    latest: int
    actual: int

    @classmethod
    def window(cls, earliest: int, horizon_ms: int = HOUR_MS) -> EventTimestamp:
        """Inclusive bounds measured from release, independent of bucket spacing."""
        return cls(earliest, time_ms(time_ms(earliest) + time_ms(horizon_ms)), earliest)

    def __post_init__(self) -> None:
        if not time_ms(self.earliest) <= time_ms(self.actual) <= time_ms(self.latest):
            raise ValueError("actual outside bounds")


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    timestamp: EventTimestamp

    def __post_init__(self) -> None:
        require_instance(self.timestamp, EventTimestamp, "expected millisecond timestamp")
        require_instance(self.event_id, str, "expected event id")


@dataclass(frozen=True, slots=True)
class Activity:
    idx: int
    minimal_duration: int
    activity_type: int

    def __post_init__(self) -> None:
        if time_ms(self.minimal_duration) < 0:
            raise ValueError("negative duration")
        for index in (self.idx, self.activity_type):
            if not 0 <= integer(index) < 2**31:
                raise ValueError("invalid activity index or type")


type Predecessors = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True, init=False)
class PropagationContext:
    events: tuple[Event, ...]
    activities: Mapping[tuple[int, int], Activity]
    precedence_list: tuple[tuple[int, Predecessors], ...]
    order: tuple[int, ...]

    def __init__(
        self,
        events: Iterable[Event],
        activities: Mapping[tuple[int, int], Activity],
        precedence_list: Iterable[tuple[int, Iterable[tuple[int, int]]]],
    ) -> None:
        object.__setattr__(self, "events", tuple(events))
        object.__setattr__(self, "activities", MappingProxyType(dict(activities)))
        # Freeze inner pairs too. JSON lists must compare equal to presolve witnesses.
        incoming = tuple((i, tuple((source, edge) for source, edge in ps)) for i, ps in precedence_list)
        object.__setattr__(self, "precedence_list", incoming)
        message = "use ms events and activities or PropagationContext.from_seconds"
        for event in self.events:
            require_instance(event, Event, message)
        for activity in self.activities.values():
            require_instance(activity, Activity, message)
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError("duplicate event id")
        order = validated_order(len(self.events), self.activities, self.precedence_list)
        object.__setattr__(self, "order", order)

    @classmethod
    def from_seconds(cls, context: SecondsContext) -> PropagationContext:
        require_instance(context, SecondsContext, "expected legacy seconds context")
        events = []
        for event in context.events:
            t = event.timestamp
            times = EventTimestamp(from_seconds(t.earliest), from_seconds(t.latest), from_seconds(t.actual))
            events.append(Event(event.event_id, times))
        activities = {
            edge: Activity(a.idx, from_seconds(a.minimal_duration), a.activity_type)
            for edge, a in context.activities.items()
        }
        return cls(events, activities, context.precedence_list)


type Factory = Callable[[int, int, ContinuousQuantization], DiscretePMF]


def validate_quantization(quantization: str) -> None:
    if quantization not in ("linear", "floor"):
        raise ValueError("unknown quantization")


def _parameter(value: object, *, positive: bool = True) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("expected numeric parameter")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("invalid delay parameter")


class DelayFamilyRegistry:
    """Compile each family into counts before either backend propagates."""

    def __init__(self) -> None:
        self._factories: dict[int, Factory] = {}

    def _add(self, activity_type: int, factory: Factory) -> None:
        if not 0 <= integer(activity_type) < 2**31 or activity_type in self._factories:
            raise ValueError(f"invalid or duplicate activity type {activity_type}")
        self._factories[activity_type] = factory

    def add_empirical(self, activity_type: int, values: Iterable[int], weights: Iterable[int | float]) -> None:
        support, masses = tuple(values), tuple(weights)
        if any(time_ms(t) < 0 for t in support):
            raise ValueError("negative empirical delay")
        law = DiscretePMF.empirical(support, masses, 1)
        self._add(activity_type, lambda _base, step, _q: DiscretePMF(law.values, law.counts(), step))

    def add_pmf(self, activity_type: int, law: DiscretePMF) -> None:
        """Register an immutable integer distribution of absolute extra delay."""
        require_instance(law, DiscretePMF, "expected a normalized nonnegative delay PMF")
        if law.total_mass != UNIT or law.values[0] < 0:
            raise ValueError("expected a normalized nonnegative delay PMF")

        def fixed(_base: int, step: int, _projection: ContinuousQuantization) -> DiscretePMF:
            if step != law.step_ms:
                raise ValueError("registered PMF grid does not match step_ms")
            return law

        self._add(activity_type, fixed)

    def add_constant(self, activity_type: int, factor: float) -> None:
        _parameter(factor, positive=False)
        ratio = Fraction(str(factor))

        def constant(base: int, step: int, projection: ContinuousQuantization) -> DiscretePMF:
            extra = base * ratio
            if extra > MAX_TIME:
                raise OverflowError("constant delay outside int64")
            index, remainder = divmod(extra, step)
            lower = index * step
            if not remainder or projection == "floor":
                return DiscretePMF.delta(lower, step)
            return DiscretePMF([lower, lower + step], relative_counts([step - remainder, remainder]), step)

        self._add(activity_type, constant)

    def add_exponential(self, activity_type: int, scale: float, max_scale: float) -> None:
        self._continuous(activity_type, scale, max_scale, None)

    def add_gamma(self, activity_type: int, shape: float, scale: float, max_scale: float = 10.0) -> None:
        _parameter(shape)
        self._continuous(activity_type, scale, max_scale, shape)

    def _continuous(self, activity_type: int, scale: float, max_scale: float, shape: float | None) -> None:
        _parameter(scale)
        _parameter(max_scale)

        def continuous(base: int, step: int, projection: ContinuousQuantization) -> DiscretePMF:
            if not base:
                return DiscretePMF.delta(0, step)
            # Work in units of one bin. Never convert an absolute timestamp to float.
            width = base * scale / step
            stop = base * max_scale / step
            if not math.isfinite(width) or stop > MAX_TIME // step + 1:
                raise OverflowError("continuous distribution exceeds time domain")
            law = (
                exponential_pmf(width, 1, 0, stop, quantization=projection)
                if shape is None
                else gamma_pmf(shape, width, 1, 0, stop, quantization=projection)
            )
            counts = from_binary(map(float, law.probabilities), UNIT)
            return DiscretePMF.dense(0, counts, step)

        self._add(activity_type, continuous)

    def increment_pmf(
        self, activity: Activity, step_ms: int = 1000, *, quantization: ContinuousQuantization = "floor"
    ) -> DiscretePMF:
        require_instance(activity, Activity, "expected millisecond activity")
        validate_quantization(quantization)
        base = time_ms(activity.minimal_duration, grid(step_ms))
        factory = self._factories.get(activity.activity_type)
        if factory is None:
            return DiscretePMF.delta(base, step_ms)
        return factory(base, step_ms, quantization).shift(base)
