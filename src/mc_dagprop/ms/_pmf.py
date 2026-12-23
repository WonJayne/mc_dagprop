"""Exact integer operations on a signed millisecond grid."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

import numpy as np
import numpy.typing as npt

from mc_dagprop.analytic import OverflowRule, UnderflowRule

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

    values: tuple[int, ...]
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
        object.__setattr__(self, "values", support)
        object.__setattr__(self, "weights", np.frombuffer(counts.tobytes(), dtype=np.uint64))
        object.__setattr__(self, "step_ms", step)
        object.__setattr__(self, "total_mass", total)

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
        return DiscretePMF((t + delta for t in self.values), self.counts(), self.step_ms)

    def _product(self, other: DiscretePMF, bins: dict[int, int]) -> DiscretePMF:
        target = (self.total_mass * other.total_mass + UNIT // 2) // UNIT
        support = sorted(bins)
        return DiscretePMF(support, allocate([bins[t] for t in support], UNIT, target), self.step_ms)

    def convolve(self, other: DiscretePMF) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
        bins: dict[int, int] = {}
        right = tuple(zip(other.values, other.counts(), strict=True))
        for x, a in zip(self.values, self.counts(), strict=True):
            for y, b in right:
                bins[x + y] = bins.get(x + y, 0) + a * b
        return self._product(other, bins)

    def maximum(self, other: DiscretePMF) -> DiscretePMF:
        if self.step_ms != other.step_ms:
            raise ValueError("different grids")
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
