"""Exact integer operations on a signed millisecond grid."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

import numpy as np
import numpy.typing as npt

from mc_dagprop._mass import allocate
from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.monte_carlo._core import (
    _ms_moment,  # pyright: ignore[reportPrivateUsage]
    _ms_product_block,  # pyright: ignore[reportPrivateUsage]
    _ms_sparse_product,  # pyright: ignore[reportPrivateUsage]
)

UNIT = (1 << 64) - 1
MAX_TIME = (1 << 63) - 1
type Weights = npt.NDArray[np.uint64]
type _Support = range | tuple[int, ...] | bytes


def require_instance(value: object, expected: type[object], message: str) -> None:
    """Check callers at runtime, including untyped clients and retired seconds objects."""
    if not isinstance(value, expected):
        raise TypeError(message)


def validate_rules(lower: object, upper: object) -> None:
    require_instance(lower, UnderflowRule, "invalid clipping rule")
    require_instance(upper, OverflowRule, "invalid clipping rule")


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_probability(value: object) -> bool:
    return isinstance(value, Fraction) and 0 < value <= 1


def integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("expected an integer")
    return int(value)


def time_ms(value: int, step_ms: int = 1) -> int:
    value = integer(value)
    if not -MAX_TIME - 1 <= value <= MAX_TIME:
        raise OverflowError("millisecond time outside signed 64-bit range")
    if value % step_ms:
        raise ValueError(f"{value} ms is off the {step_ms} ms grid")
    return value


def grid(step_ms: int) -> int:
    if time_ms(step_ms) <= 0:
        raise ValueError("step_ms must be positive")
    return step_ms


def relative_counts(masses: Iterable[int | float | Fraction]) -> list[int]:
    """Normalize once, preserving arbitrary-size empirical counts and exact float ratios."""
    parts: list[Fraction] = []
    for value in masses:
        if not isinstance(value, Fraction) and not is_number(value):
            raise TypeError("invalid weight")
        if value < 0:
            raise ValueError("negative weight")
        parts.append(Fraction(value))
    total = sum(parts, Fraction())
    if not total:
        raise ValueError("expected positive mass")
    scaled = [p * UNIT / total for p in parts]
    counts = [int(p) for p in scaled]
    order = sorted(range(len(parts)), key=lambda i: scaled[i] - counts[i], reverse=True)
    for i in order[: UNIT - sum(counts)]:
        counts[i] += 1
    return counts


@dataclass(frozen=True, slots=True, init=False, eq=False)
class DiscretePMF:
    """Immutable, sorted histogram. Counts may sum to less than UNIT after removal."""

    _values: _Support
    _weights: Weights
    _start: int
    step_ms: int
    total_mass: int

    def __init__(self, values: Iterable[int], weights: Iterable[int], step_ms: int = 1000) -> None:
        step = grid(step_ms)
        bins: dict[int, int] = {}
        for value, weight in zip(values, weights, strict=True):
            t = time_ms(value, step)
            if integer(weight) < 0:
                raise ValueError("negative mass")
            bins[t] = bins.get(t, 0) + weight
        total = sum(bins.values())
        if not bins or total > UNIT:
            raise ValueError("empty histogram or excessive mass")
        support = tuple(sorted(bins))
        counts = np.fromiter((bins[t] for t in support), dtype=np.uint64)
        compact = range(support[0], support[-1] + step, step)
        dense = support[-1] - support[0] == step * (len(support) - 1)
        self._initialize(compact if dense else support, counts, step, total, 0)

    @property
    def values(self) -> range | tuple[int, ...] | memoryview:
        """Sorted integer ticks. Each packed view can be released independently."""
        return memoryview(self._values).cast("q") if isinstance(self._values, bytes) else self._values

    @property
    def stored_values(self) -> range | tuple[int, ...] | memoryview:
        """Ticks aligned with stored_weights, excluding implicit dense padding."""
        if isinstance(self._values, range):
            return self._values[self._start : self._start + len(self._weights)]
        return self.values

    @property
    def stored_weights(self) -> Weights:
        """Read-only physical counts. A fully removed dense PMF stores no counts."""
        return self._weights

    @property
    def weights(self) -> Weights:
        """Read-only counts aligned with values. Expand implicit zeros only on request."""
        if len(self._weights) == len(self.values):
            return self._weights
        size = self._weights.itemsize
        trailing = len(self.values) - self._start - len(self._weights)
        padded = b"".join((bytes(self._start * size), self._weights, bytes(trailing * size)))
        return np.frombuffer(padded, dtype=np.uint64)

    def _initialize(self, support: _Support, weights: Weights, step: int, total: int, start: int) -> None:
        if isinstance(support, range):
            if not total:
                weights = np.frombuffer(b"", dtype=np.uint64)
                start = 0
            elif not weights[0] or not weights[-1]:
                occupied = np.not_equal(weights, 0)
                first = int(occupied.argmax())
                end = len(weights) - int(occupied[::-1].argmax())
                start += first
                # Copy the interval so a small slice never pins a large padded buffer.
                weights = np.frombuffer(weights[first:end].tobytes(), dtype=np.uint64)
        if weights.flags.writeable:
            weights = np.frombuffer(weights.tobytes(), dtype=np.uint64)
        object.__setattr__(self, "_values", support)
        object.__setattr__(self, "_weights", weights)
        object.__setattr__(self, "_start", start)
        object.__setattr__(self, "step_ms", step)
        object.__setattr__(self, "total_mass", total)

    @classmethod
    def _canonical(cls, support: _Support, weights: Weights, step: int, total: int, start: int = 0) -> DiscretePMF:
        """Construct from validated counts at a logical tick offset."""
        result = object.__new__(cls)
        result._initialize(support, weights, step, total, start)
        return result

    @classmethod
    def dense(cls, origin_ms: int, counts: Iterable[int], step_ms: int = 1000) -> DiscretePMF:
        """Store consecutive counts without materializing their timestamps."""
        origin = time_ms(origin_ms, grid(step_ms))
        total = 0

        def checked() -> Iterable[int]:
            nonlocal total
            for count in counts:
                if integer(count) < 0 or count > UNIT - total:
                    raise ValueError("invalid count or total")
                total += count
                yield count

        array = np.fromiter(iter(checked()), dtype=np.uint64)
        if not array.size:
            raise ValueError("empty histogram")
        end = time_ms(origin + (len(array) - 1) * step_ms)
        return cls._canonical(range(origin, end + step_ms, step_ms), array, step_ms, total)

    @classmethod
    def delta(cls, value: int, step_ms: int = 1000) -> DiscretePMF:
        return cls([value], [UNIT], step_ms)

    @classmethod
    def empirical(cls, values: Iterable[int], weights: Iterable[int | float], step_ms: int = 1000) -> DiscretePMF:
        bins: dict[int, Fraction] = {}
        for value, weight in zip(values, weights, strict=True):
            t = time_ms(value, grid(step_ms))
            if not is_number(weight) or weight < 0:
                raise ValueError("expected nonnegative empirical weight")
            bins[t] = bins.get(t, Fraction()) + Fraction(weight)
        support = sorted(bins)
        return cls(support, relative_counts(bins[t] for t in support), step_ms)

    def counts(self) -> list[int]:
        return cast(list[int], self.weights.tolist())

    def mass_before(self, timestamp_ms: int, *, inclusive: bool = False) -> int:
        """Return surviving integer counts before a time, optionally including ties."""
        search = bisect_right if inclusive else bisect_left
        end = search(self.stored_values, time_ms(timestamp_ms))
        return int(cast(np.uint64, self._weights[:end].sum(dtype=np.uint64)))

    def conditional_mean_ms(self) -> Fraction | None:
        """Exact mean timestamp in milliseconds given survival, or None for zero mass."""
        if not self.total_mass:
            return None
        ticks = self.stored_values
        sparse = None if isinstance(ticks, range) else self._times(stored=True)
        high, low = _ms_moment(self._weights, sparse)
        scale = self.step_ms if sparse is None else 1
        return ticks[0] + Fraction(((high << 64) + low) * scale, self.total_mass)

    def conditional_quantile_ms(self, probability: Fraction) -> int | None:
        """First surviving tick reaching an exact fraction in (0, 1], or None if empty."""
        if not _valid_probability(probability):
            raise ValueError("expected a Fraction in (0, 1]")
        if not self.total_mass:
            return None
        rank = -(-self.total_mass * probability.numerator // probability.denominator)
        cumulative = self._weights.cumsum(dtype=np.uint64)
        return self.stored_values[int(cumulative.searchsorted(np.uint64(rank)))]

    def shift(self, delta_ms: int) -> DiscretePMF:
        delta = time_ms(delta_ms, self.step_ms)
        origin = time_ms(self.values[0] + delta)
        end = time_ms(self.values[-1] + delta)
        support: _Support
        if isinstance(self._values, range):
            support = range(origin, end + self.step_ms, self.step_ms)
        elif isinstance(self._values, bytes):
            support = (self._times() + delta).tobytes()
        else:
            support = tuple(t + delta for t in self._values)
        return self._canonical(support, self._weights, self.step_ms, self.total_mass, self._start)

    def _dense_product(self, other: DiscretePMF, origin: int, maximum: bool, offset: int = 0) -> DiscretePMF:
        n, m = len(self.values), len(other.values)
        length = max(n, offset + m) if maximum else n + m - 1
        support = range(origin, origin + length * self.step_ms, self.step_ms)
        total = (self.total_mass * other.total_mass + UNIT // 2) // UNIT
        if not total:
            return self._canonical(support, np.frombuffer(b"", dtype=np.uint64), self.step_ms, 0)
        a, b = self._weights, other._weights
        if maximum:
            left, right = self._start, offset + other._start
            if left > right:
                a, b = b, a
            start, offset = min(left, right), abs(left - right)
        else:
            start = self._start + other._start
            if n > m:
                a, b = b, a
        skip, block = _ms_product_block(a, b, maximum, offset)
        return self._canonical(support, np.frombuffer(block, dtype=np.uint64), self.step_ms, total, start + skip)

    def _times(self, *, stored: bool = False) -> npt.NDArray[np.int64]:
        values = self.stored_values if stored else self.values
        if isinstance(values, range):
            # Generate offsets without materializing a list of Python integers.
            ticks = np.arange(len(values), dtype=np.int64)
            return ticks * self.step_ms + values.start
        return np.asarray(values, dtype=np.int64)

    def _sparse_product(self, other: DiscretePMF, maximum: bool, compact: bool) -> DiscretePMF:
        # Direct products and zero anchors require the original structural
        # support. Compact positive products can use the stored ticks.
        total = (self.total_mass * other.total_mass + UNIT // 2) // UNIT
        if compact and not maximum:
            _ = time_ms(self.values[0] + other.values[0])
            _ = time_ms(self.values[-1] + other.values[-1])
        if compact and not total:
            a, b = self.values[0], other.values[0]
            return DiscretePMF([max(a, b) if maximum else a + b], [0], self.step_ms)
        times, counts = _ms_sparse_product(
            self._times(stored=compact),
            self._weights if compact else self.weights,
            other._times(stored=compact),
            other._weights if compact else other.weights,
            maximum,
            compact,
        )
        first, last = int(cast(np.int64, times[0])), int(cast(np.int64, times[-1]))
        span = (last - first) // self.step_ms + 1
        support: _Support
        # One uint64 per dense tick versus one int64 and one uint64 per atom.
        if span == len(times) or (compact and span <= 2 * len(times) and last - first <= MAX_TIME):
            support = range(first, last + self.step_ms, self.step_ms)
            if span != len(times):
                dense = np.zeros(span, dtype=np.uint64)
                dense[(times - first) // self.step_ms] = counts
                counts = dense
        else:
            support = times.tobytes() if compact else tuple(cast(list[int], times.tolist()))
        return self._canonical(support, counts, self.step_ms, total)

    def convolve(self, other: DiscretePMF) -> DiscretePMF:
        """Add independent times, retaining structural zeros in the returned support."""
        return self._convolve(other, compact=False)

    def _convolve(self, other: DiscretePMF, compact: bool) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
        if len(self.values) == 1 and self.total_mass == UNIT:
            return other.shift(self.values[0])
        if len(other.values) == 1 and other.total_mass == UNIT:
            return self.shift(other.values[0])
        if isinstance(self.values, range) and isinstance(other.values, range):
            origin = time_ms(self.values[0] + other.values[0])
            _ = time_ms(self.values[-1] + other.values[-1])
            return self._dense_product(other, origin, False)
        if compact:
            # Convolving a dense parent with a short, gapped law is a sum
            # of shifted vectors. The dense kernel skips empty shifts. Only
            # pad the short law when it fits within the existing dense span.
            dense, sparse = (self, other) if isinstance(self.values, range) else (other, self)
            if isinstance(dense.values, range):
                start = sparse.values[0]
                width = (sparse.values[-1] - start) // self.step_ms + 1
                if width <= len(dense.values) and sparse.values[-1] - start <= MAX_TIME:
                    origin = time_ms(dense.values[0] + start)
                    _ = time_ms(dense.values[-1] + sparse.values[-1])
                    counts = np.zeros(width, dtype=np.uint64)
                    counts[(sparse._times() - start) // self.step_ms] = sparse.weights
                    counts.flags.writeable = False
                    padded = self._canonical(
                        range(start, start + width * self.step_ms, self.step_ms),
                        counts,
                        self.step_ms,
                        sparse.total_mass,
                    )
                    return padded._dense_product(dense, origin, False)
        return self._sparse_product(other, False, compact)

    def maximum(self, other: DiscretePMF) -> DiscretePMF:
        """Combine independent marginals, retaining the union of input supports."""
        return self._maximum(other, compact=False)

    def _maximum(self, other: DiscretePMF, compact: bool) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
        if isinstance(self.values, range) and isinstance(other.values, range):
            first, second = (self, other) if self.values[0] <= other.values[0] else (other, self)
            offset = (second.values[0] - first.values[0]) // self.step_ms
            if offset <= len(first.values):
                return first._dense_product(second, first.values[0], True, offset)
        return self._sparse_product(other, True, compact)

    def conditional_convolve_sum_le(self, other: DiscretePMF, threshold_ms: int) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
        threshold = time_ms(threshold_ms)
        bins: dict[int, int] = {}
        right = tuple(zip(other.values, other.counts(), strict=True))
        for x, a in zip(self.values, self.counts(), strict=True):
            for y, b in right:
                if time_ms(x + y) <= threshold:
                    bins[x + y] = bins.get(x + y, 0) + a * b
        return DiscretePMF.empirical(bins.keys(), bins.values(), self.step_ms)

    def clip(
        self,
        lower: int,
        upper: int,
        underflow_rule: UnderflowRule = UnderflowRule.TRUNCATE,
        overflow_rule: OverflowRule = OverflowRule.TRUNCATE,
    ) -> SimulatedEvent:
        if time_ms(lower, self.step_ms) > time_ms(upper, self.step_ms):
            raise ValueError("inverted bounds")
        validate_rules(underflow_rule, overflow_rule)
        if self.total_mass and lower <= self.values[0] and self.values[-1] <= upper:
            return SimulatedEvent(self)
        i, j = bisect_left(self.values, lower), bisect_right(self.values, upper)
        first = min(len(self._weights), max(0, i - self._start))
        end = min(len(self._weights), max(0, j - self._start))
        low = int(cast(np.uint64, self._weights[:first].sum(dtype=np.uint64)))
        high = int(cast(np.uint64, self._weights[end:].sum(dtype=np.uint64)))
        add_low = low if underflow_rule is UnderflowRule.TRUNCATE else 0
        add_high = high if overflow_rule is OverflowRule.TRUNCATE else 0
        below = low if underflow_rule is UnderflowRule.REMOVE else 0
        above = high if overflow_rule is OverflowRule.REMOVE else 0
        target = self.total_mass - below - above
        retained_mass = self.total_mass - low - high + add_low + add_high
        if isinstance(self._values, range) and i < j and retained_mass:
            window = self._values[i:j]
            if not low and not high:
                # Only implicit zeros were clipped. Share the immutable block.
                pmf = self._canonical(window, self._weights, self.step_ms, target, self._start - i)
                return SimulatedEvent(pmf)
            if first == end:
                # The entire block lies to one side of the logical window.
                start = 0 if add_low else len(window) - 1
                inside = np.array([retained_mass], dtype=np.uint64)
            else:
                start = self._start + first - i
                inside = self._weights[first:end].copy()
                inside[0] = int(cast(np.uint64, inside[0])) + add_low
                inside[-1] = int(cast(np.uint64, inside[-1])) + add_high
            if retained_mass != target:
                scaled = allocate([w * target for w in cast(list[int], inside.tolist())], retained_mass, target)
                inside = np.asarray(scaled, dtype=np.uint64)
            pmf = self._canonical(window, inside, self.step_ms, target, start)
            return SimulatedEvent(pmf, below, above)
        if (
            i < j
            and self.total_mass > low + high
            and underflow_rule is not UnderflowRule.REDISTRIBUTE
            and overflow_rule is not OverflowRule.REDISTRIBUTE
        ):
            # A sparse cutoff can fall in a gap. Only TRUNCATE creates a
            # new atom there, and only when there is actual mass to move.
            window = self.values[i:j]
            prepend = int(add_low > 0 and window[0] > lower)
            append = int(add_high > 0 and window[-1] < upper)
            support: _Support
            if isinstance(window, memoryview):
                support = window.tobytes()
                if prepend:
                    support = np.int64(lower).tobytes() + support
                if append:
                    support += np.int64(upper).tobytes()
            elif isinstance(window, tuple):
                support = ((lower,) if prepend else ()) + window + ((upper,) if append else ())
            else:
                support = window
            inside = np.zeros(len(window) + prepend + append, dtype=np.uint64)
            inside[prepend : prepend + j - i] = self._weights[i:j]
            inside[0] = int(cast(np.uint64, inside[0])) + add_low
            inside[-1] = int(cast(np.uint64, inside[-1])) + add_high
            pmf = self._canonical(support, inside, self.step_ms, target)
            return SimulatedEvent(pmf, below, above)
        kept: dict[int, int] = {}
        if retained_mass:
            for t, weight in zip(self.values[i:j], cast(list[int], self._weights[first:end].tolist()), strict=True):
                kept[t] = weight
        if low and underflow_rule is UnderflowRule.TRUNCATE:
            kept[lower] = kept.get(lower, 0) + low
        if high and overflow_rule is OverflowRule.TRUNCATE:
            kept[upper] = kept.get(upper, 0) + high
        base = sum(kept.values())
        if not base:
            kept = {}
            if low:
                kept[lower] = low - below
            if high:
                kept[upper] = kept.get(upper, 0) + high - above
            if not kept:
                kept[lower] = 0
        retained = sorted(kept)
        counts = [kept[t] for t in retained]
        if base and base != target:
            counts = allocate([n * target for n in counts], base, target)
        pmf = DiscretePMF(retained, counts, self.step_ms)
        if pmf.total_mass != target:
            raise ArithmeticError("clipping mass mismatch")
        return SimulatedEvent(pmf, below, above)


@dataclass(frozen=True, slots=True)
class SimulatedEvent:
    pmf: DiscretePMF
    underflow: int = 0
    overflow: int = 0
