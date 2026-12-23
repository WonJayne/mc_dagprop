"""Exact integer operations on a signed millisecond grid."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

import numpy as np
import numpy.typing as npt

from mc_dagprop.analytic import OverflowRule, UnderflowRule
from mc_dagprop.monte_carlo._core import _ms_product

UNIT = (1 << 64) - 1
MAX_TIME = (1 << 63) - 1
type Weights = npt.NDArray[np.uint64]


def integer(value: int) -> int:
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


def allocate(numerators: list[int], denominator: int, target: int) -> list[int]:
    """Largest remainders, breaking ties by increasing support time."""
    counts = [n // denominator for n in numerators]
    missing = target - sum(counts)
    if missing:
        order = sorted(range(len(counts)), key=lambda i: numerators[i] % denominator, reverse=True)
        for i in order[:missing]:
            counts[i] += 1
    if sum(counts) != target:
        raise ArithmeticError("inconsistent integer mass allocation")
    return counts


def relative_counts(masses: Iterable[int | float | Fraction]) -> list[int]:
    """Normalize once, preserving arbitrary-size empirical counts and exact float ratios."""
    parts: list[Fraction] = []
    for value in masses:
        if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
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

    values: range | tuple[int, ...]
    weights: Weights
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
        object.__setattr__(self, "values", compact if dense else support)
        object.__setattr__(self, "weights", np.frombuffer(counts.tobytes(), dtype=np.uint64))
        object.__setattr__(self, "step_ms", step)
        object.__setattr__(self, "total_mass", total)

    @classmethod
    def _canonical(cls, support: range | tuple[int, ...], weights: Weights, step: int, total: int) -> DiscretePMF:
        """Use only for internal operations on validated, immutable buffers."""
        result = object.__new__(cls)
        object.__setattr__(result, "values", support)
        object.__setattr__(result, "weights", weights)
        object.__setattr__(result, "step_ms", step)
        object.__setattr__(result, "total_mass", total)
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
        return cls._canonical(
            range(origin, end + step_ms, step_ms), np.frombuffer(array.tobytes(), dtype=np.uint64), step_ms, total
        )

    @classmethod
    def delta(cls, value: int, step_ms: int = 1000) -> DiscretePMF:
        return cls([value], [UNIT], step_ms)

    @classmethod
    def empirical(cls, values: Iterable[int], weights: Iterable[int | float], step_ms: int = 1000) -> DiscretePMF:
        bins: dict[int, Fraction] = {}
        for value, weight in zip(values, weights, strict=True):
            t = time_ms(value, grid(step_ms))
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
                raise ValueError("expected nonnegative empirical weight")
            bins[t] = bins.get(t, Fraction()) + Fraction(weight)
        support = sorted(bins)
        return cls(support, relative_counts(bins[t] for t in support), step_ms)

    def counts(self) -> list[int]:
        return cast(list[int], self.weights.tolist())

    def shift(self, delta_ms: int) -> DiscretePMF:
        delta = time_ms(delta_ms, self.step_ms)
        origin = time_ms(self.values[0] + delta)
        end = time_ms(self.values[-1] + delta)
        support = (
            range(origin, end + self.step_ms, self.step_ms)
            if isinstance(self.values, range)
            else tuple(t + delta for t in self.values)
        )
        return self._canonical(support, self.weights, self.step_ms, self.total_mass)

    def _dense_product(self, other: DiscretePMF, origin: int, maximum: bool, offset: int = 0) -> DiscretePMF:
        counts = _ms_product(self.weights, other.weights, maximum, offset)
        total = (self.total_mass * other.total_mass + UNIT // 2) // UNIT
        support = range(origin, origin + len(counts) * self.step_ms, self.step_ms)
        return self._canonical(support, np.frombuffer(counts.tobytes(), dtype=np.uint64), self.step_ms, total)

    def _product(self, other: DiscretePMF, bins: dict[int, int]) -> DiscretePMF:
        target = (self.total_mass * other.total_mass + UNIT // 2) // UNIT
        support = sorted(bins)
        return DiscretePMF(support, allocate([bins[t] for t in support], UNIT, target), self.step_ms)

    def convolve(self, other: DiscretePMF) -> DiscretePMF:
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
        bins: dict[int, int] = {}
        right = tuple(zip(other.values, other.counts(), strict=True))
        for x, a in zip(self.values, self.counts(), strict=True):
            for y, b in right:
                bins[x + y] = bins.get(x + y, 0) + a * b
        return self._product(other, bins)

    def maximum(self, other: DiscretePMF) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
        if isinstance(self.values, range) and isinstance(other.values, range):
            first, second = (self, other) if self.values[0] <= other.values[0] else (other, self)
            offset = (second.values[0] - first.values[0]) // self.step_ms
            if offset <= len(first.values):
                return first._dense_product(second, first.values[0], True, offset)
        x = dict(zip(self.values, self.counts(), strict=True))
        y = dict(zip(other.values, other.counts(), strict=True))
        left = right = 0
        bins: dict[int, int] = {}
        for t in sorted(x.keys() | y.keys()):
            a, b = x.get(t, 0), y.get(t, 0)
            right += b
            bins[t] = a * right + b * left
            left += a
        return self._product(other, bins)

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
        if not isinstance(underflow_rule, UnderflowRule) or not isinstance(overflow_rule, OverflowRule):
            raise TypeError("invalid clipping rule")
        if self.total_mass and lower <= self.values[0] and self.values[-1] <= upper:
            return SimulatedEvent(self)
        if isinstance(self.values, range):
            i, j = bisect_left(self.values, lower), bisect_right(self.values, upper)
            low = int(self.weights[:i].sum(dtype=np.uint64))
            high = int(self.weights[j:].sum(dtype=np.uint64))
            if (
                i < j
                and self.total_mass > low + high
                and underflow_rule is not UnderflowRule.REDISTRIBUTE
                and overflow_rule is not OverflowRule.REDISTRIBUTE
            ):
                inside = self.weights[i:j].copy()
                if underflow_rule is UnderflowRule.TRUNCATE:
                    inside[0] = int(inside[0]) + low
                    low = 0
                if overflow_rule is OverflowRule.TRUNCATE:
                    inside[-1] = int(inside[-1]) + high
                    high = 0
                pmf = self._canonical(
                    self.values[i:j],
                    np.frombuffer(inside.tobytes(), dtype=np.uint64),
                    self.step_ms,
                    self.total_mass - low - high,
                )
                return SimulatedEvent(pmf, low, high)
        kept: dict[int, int] = {}
        low = high = 0
        for t, weight in zip(self.values, self.counts(), strict=True):
            if t < lower:
                low += weight
            elif t > upper:
                high += weight
            else:
                kept[t] = weight
        if low and underflow_rule is UnderflowRule.TRUNCATE:
            kept[lower] = kept.get(lower, 0) + low
        if high and overflow_rule is OverflowRule.TRUNCATE:
            kept[upper] = kept.get(upper, 0) + high
        below = low if underflow_rule is UnderflowRule.REMOVE else 0
        above = high if overflow_rule is OverflowRule.REMOVE else 0
        target = self.total_mass - below - above
        base = sum(kept.values())
        if not base:
            kept = {}
            if low:
                kept[lower] = low - below
            if high:
                kept[upper] = kept.get(upper, 0) + high - above
            if not kept:
                kept[lower] = 0
        support = sorted(kept)
        counts = [kept[t] for t in support]
        if base and base != target:
            counts = allocate([n * target for n in counts], base, target)
        pmf = DiscretePMF(support, counts, self.step_ms)
        if pmf.total_mass != target:
            raise ArithmeticError("clipping mass mismatch")
        return SimulatedEvent(pmf, below, above)


@dataclass(frozen=True, slots=True)
class SimulatedEvent:
    pmf: DiscretePMF
    underflow: int = 0
    overflow: int = 0
